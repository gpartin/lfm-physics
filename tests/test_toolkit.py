from __future__ import annotations

import json

import numpy as np
import pytest

import lfm
from lfm.artifacts import (
    load_checkpoint,
    save_checkpoint,
    verify_evidence_bundle,
    write_evidence_bundle,
)
from lfm.derivations import default_registry
from lfm.diagnostics import hamiltonian_estimate, phase_charges, state_health
from lfm.redteam import run_builtin_red_team
from lfm.validation import RefinementPlan, run_refinement


def test_registry_covers_every_equation_and_blocks_open_claims() -> None:
    registry = default_registry()
    assert {item.identifier for item in lfm.ALL_EQUATIONS} == set(registry.entries)
    for record in lfm.ALL_EQUATIONS:
        entry = registry.get(record.identifier)
        assert entry.spec.status == record.status
        assert entry.spec.scope == record.scope
        assert entry.spec.authority.commit == "0461f772027a5b649c927b3c752bef2b288c8270"
        assert entry.spec.executable == (record.status != "open")
    with pytest.raises(NotImplementedError):
        registry.evaluate("OPEN-V37-EINSTEIN", {"residual": 0.0, "reference": 1.0})


def test_generic_derived_residual_is_falsifiable() -> None:
    registry = default_registry()
    good = registry.evaluate(
        "LIM-V37-CONT", {"residual": np.zeros(4), "reference": np.ones(4)}
    ).report
    bad = registry.evaluate(
        "LIM-V37-CONT", {"residual": np.ones(4), "reference": np.ones(4)}
    ).report
    assert good.matches_equation
    assert not bad.matches_equation


def test_builtin_adversarial_controls_recover_and_reject() -> None:
    report = run_builtin_red_team()
    assert report.passed
    assert all(len(item.controls) >= 2 for item in report.reports.values())


def test_refinement_gate_detects_order_and_failure() -> None:
    plan = RefinementPlan("spacing", (0.4, 0.2, 0.1), 1.9, 0.011)
    report = run_refinement(
        plan,
        build=lambda spacing: spacing,
        evaluate=lambda spacing: spacing**2,
        residual=float,
        applicable=lambda _value: True,
        matched=lambda value: value <= 0.2,
    )
    assert report.passed
    assert min(report.observed_orders) == pytest.approx(2.0)


def test_checkpoint_roundtrip_and_no_pickle(tmp_path) -> None:
    simulation = lfm.Simulation(lfm.SimulationConfig(grid_size=4, dt=0.001, backend="cpu"))
    simulation.run(2)
    target = save_checkpoint(tmp_path / "state.npz", simulation.state, simulation.config)
    state, config = load_checkpoint(target)
    assert state.step == simulation.state.step
    assert config == simulation.config
    np.testing.assert_array_equal(state.chi, simulation.state.chi)


def test_evidence_bundle_detects_tampering(tmp_path) -> None:
    root = write_evidence_bundle(
        tmp_path / "evidence",
        derivation={"identifier": "LIM-V37-KG"},
        configuration={"dt": 0.01},
        results={"passed": True},
        arrays={"residual": np.zeros(3)},
    )
    assert verify_evidence_bundle(root)
    (root / "results.json").write_text('{"passed": false}\n', encoding="utf-8")
    assert not verify_evidence_bundle(root)


def test_native_diagnostics_are_labeled_and_finite() -> None:
    pattern = lfm.klein_gordon_mode(8, (1, 0, 0))
    state = pattern.state()
    health = state_health(state)
    charges = phase_charges(state, pattern.dt)
    energy = hamiltonian_estimate(state, pattern.dt)
    assert health.finite
    assert np.isfinite([charges.psi, charges.chi, energy.value]).all()
    assert energy.velocity_scheme == "backward first difference"


def test_phase_charge_is_preserved_and_energy_drift_refines() -> None:
    energy_drifts: list[float] = []
    for dt in (0.004, 0.002, 0.001):
        pattern = lfm.klein_gordon_mode(8, (1, 0, 0), amplitude=1.0e-4, dt=dt)
        simulation = lfm.Simulation(lfm.SimulationConfig(grid_size=8, dt=dt, backend="cpu"))
        simulation.load_pattern(pattern)
        initial_energy = hamiltonian_estimate(simulation.state, dt).value
        initial_charge = phase_charges(simulation.state, dt)
        simulation.run(round(0.04 / dt))
        final_energy = hamiltonian_estimate(simulation.state, dt).value
        final_charge = phase_charges(simulation.state, dt)
        energy_drifts.append(abs(final_energy - initial_energy) / abs(initial_energy))
        assert final_charge.psi == pytest.approx(initial_charge.psi, abs=2.0e-18)
        assert final_charge.chi == pytest.approx(initial_charge.chi, abs=2.0e-18)
    assert energy_drifts[2] < energy_drifts[1] < energy_drifts[0]


def test_nonfinite_state_is_rejected_during_run() -> None:
    simulation = lfm.Simulation(lfm.SimulationConfig(grid_size=3, dt=0.001, backend="cpu"))
    simulation.state.psi[0, 0, 0, 0] = np.nan
    with pytest.raises(FloatingPointError, match="non-finite"):
        simulation.run(1)


def test_packaged_authority_receipts_are_consistent() -> None:
    root = lfm.__path__[0]
    with open(f"{root}/equation_authority.json", encoding="utf-8") as stream:
        equation = json.load(stream)
    with open(f"{root}/v37/authority.json", encoding="utf-8") as stream:
        native = json.load(stream)
    assert equation["package_version"] == lfm.__version__
    assert equation["paper45_v40_5"]["commit"] == native["source"]["commit"]
    assert equation["paper45_v40_5"]["files"] == native["source_sha256"]


def test_config_rejects_undeclared_boundary() -> None:
    with pytest.raises(ValueError, match="periodic"):
        lfm.SimulationConfig(boundary="open")  # type: ignore[arg-type]
