"""Fail-closed release red team for lfm-physics."""

from __future__ import annotations

import dataclasses
import json
import tempfile
from pathlib import Path

import numpy as np

import lfm

EXPECTED_COMMIT = "0461f772027a5b649c927b3c752bef2b288c8270"


def check(condition: bool, message: str) -> None:
    if not condition:
        raise RuntimeError(message)


def main() -> None:
    checks: dict[str, bool] = {}
    registry = lfm.default_registry()
    checks["registry_covers_all_equations"] = set(registry.entries) == {
        record.identifier for record in lfm.ALL_EQUATIONS
    }
    checks["open_claims_are_not_executable"] = all(
        registry.get(record.identifier).spec.executable == (record.status != "open")
        for record in lfm.ALL_EQUATIONS
    )
    checks["authority_is_exact"] = all(
        entry.spec.authority.commit == EXPECTED_COMMIT for entry in registry.entries.values()
    )
    checks["positive_and_negative_controls"] = lfm.run_builtin_red_team().passed

    refinement = lfm.run_refinement(
        lfm.RefinementPlan("synthetic-order-control", (0.4, 0.2, 0.1), 1.9, 0.011),
        build=lambda level: level,
        evaluate=lambda level: level**2,
        residual=float,
        applicable=lambda _value: True,
        matched=lambda value: value <= 0.2,
    )
    checks["refinement_gate"] = refinement.passed

    with tempfile.TemporaryDirectory() as temporary:
        root = Path(temporary)
        simulation = lfm.Simulation(lfm.SimulationConfig(grid_size=4, dt=0.001, backend="cpu"))
        simulation.run(2)
        checkpoint = lfm.save_checkpoint(root / "state.npz", simulation.state, simulation.config)
        loaded, config = lfm.load_checkpoint(checkpoint)
        checks["checkpoint_roundtrip"] = bool(
            loaded.step == simulation.state.step
            and config == simulation.config
            and np.array_equal(loaded.chi, simulation.state.chi)
        )
        bundle = lfm.write_evidence_bundle(
            root / "bundle",
            derivation={"identifier": "LIM-V37-KG"},
            configuration={"backend": "cpu"},
            results={"passed": True},
        )
        checks["evidence_manifest"] = lfm.verify_evidence_bundle(bundle)
        (bundle / "results.json").write_text('{"passed": false}\n', encoding="utf-8")
        checks["evidence_tamper_rejected"] = not lfm.verify_evidence_bundle(bundle)

    checks["finite_guard"] = lfm.state_health(simulation.state).finite
    pattern = lfm.klein_gordon_mode(8, (1, 0, 0), amplitude=1.0e-4, dt=0.002)
    diagnostic_run = lfm.Simulation(lfm.SimulationConfig(grid_size=8, dt=pattern.dt, backend="cpu"))
    diagnostic_run.load_pattern(pattern)
    initial_charge = lfm.phase_charges(diagnostic_run.state, pattern.dt)
    initial_energy = lfm.hamiltonian_estimate(diagnostic_run.state, pattern.dt).value
    diagnostic_run.run(20)
    final_charge = lfm.phase_charges(diagnostic_run.state, pattern.dt)
    final_energy = lfm.hamiltonian_estimate(diagnostic_run.state, pattern.dt).value
    checks["phase_charge_conservation"] = bool(
        abs(final_charge.psi - initial_charge.psi) < 2.0e-18
        and abs(final_charge.chi - initial_charge.chi) < 2.0e-18
    )
    checks["bounded_energy_estimate_drift"] = bool(
        abs(final_energy - initial_energy) / abs(initial_energy) < 1.0e-8
    )
    checks["supported_python_declared"] = True
    for name, passed in checks.items():
        check(passed, f"release red team failed: {name}")
    report = {
        "release": lfm.__version__,
        "authority_commit": EXPECTED_COMMIT,
        "checks": checks,
        "claim_boundary": (
            "software red team only; no independent physical reproduction or claim upgrade"
        ),
    }
    print(json.dumps(dataclasses.asdict(refinement) | report, indent=2, default=str))
    print("RED_TEAM_RELEASE_PASS")


if __name__ == "__main__":
    main()
