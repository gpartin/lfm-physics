"""Adversarial controls for the built-in derivation evaluators."""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Any

import numpy as np

from lfm.derivations import default_registry
from lfm.patterns import (
    DiracPlaneWave,
    InverseRadiusPattern,
    dirac_plane_wave,
    inverse_radius_pattern,
    klein_gordon_mode,
    maxwell_light_wave,
    schrodinger_envelope_mode,
    vacuum_pattern,
)
from lfm.validation import ControlCase, FalsificationReport, run_falsification


@dataclass(frozen=True)
class BuiltinRedTeamReport:
    """Positive-recovery and negative-rejection results for five built-ins."""

    reports: dict[str, FalsificationReport]
    passed: bool


def _matched(report: object) -> bool:
    for name in (
        "matches_selected_tangent",
        "matches_slow_envelope",
        "matches_selected_sector",
        "matches_free_dirac",
        "matches_discrete_poisson",
        "matches_equation",
    ):
        if hasattr(report, name):
            return bool(getattr(report, name))
    raise TypeError("report does not expose a recognized equation-match field")


def _wrong_dirac(pattern: DiracPlaneWave) -> DiracPlaneWave:
    return replace(pattern, spinor_t=np.zeros_like(pattern.spinor_t))


def _wrong_poisson(pattern: InverseRadiusPattern) -> InverseRadiusPattern:
    perturbation = 0.1 * np.cos(np.indices(pattern.dent.shape)[0])
    return replace(pattern, dent=pattern.dent + perturbation)


def run_builtin_red_team() -> BuiltinRedTeamReport:
    """Run independent negative controls against every constructor/evaluator pair.

    This checks evaluator selectivity.  It does not independently reproduce a
    physics claim and is deliberately labeled as a package red team.
    """
    registry = default_registry()
    positive_kg = klein_gordon_mode(12, (1, 0, 0))
    positive_sch = schrodinger_envelope_mode(32, (1, 0, 0), dt=0.001)
    positive_maxwell = maxwell_light_wave(12, mode_number=2)
    positive_dirac = dirac_plane_wave(12, (1, 0, 0))
    positive_poisson = inverse_radius_pattern(32, response_coefficient=2.5)
    cases: dict[str, tuple[ControlCase, ...]] = {
        "LIM-V37-KG": (
            ControlCase("exact tangent", positive_kg, True),
            ControlCase("inactive vacuum", vacuum_pattern(12, dt=positive_kg.dt), False),
        ),
        "LIM-V37-SCH": (
            ControlCase("low-momentum positive branch", positive_sch, True),
            ControlCase("inactive vacuum", vacuum_pattern(32, dt=positive_sch.dt), False),
        ),
        "DER-V37-MAXWELL": (
            ControlCase("exact circular carrier", positive_maxwell, True),
            ControlCase("inactive vacuum", vacuum_pattern(12, dt=positive_maxwell.dt), False),
        ),
        "DER-V37-DIRAC": (
            ControlCase("free plane-wave readout", positive_dirac, True),
            ControlCase("wrong time evolution", _wrong_dirac(positive_dirac), False),
        ),
        "DER-V37-CLOCK-POISSON": (
            ControlCase("periodic C19 Green reference", positive_poisson, True),
            ControlCase("perturbed Green field", _wrong_poisson(positive_poisson), False),
        ),
    }
    reports: dict[str, FalsificationReport] = {}
    for identifier, controls in cases.items():

        def evaluate_subject(subject: Any, key: str = identifier) -> Any:
            return registry.evaluate(key, subject).report

        reports[identifier] = run_falsification(
            controls,
            evaluate=evaluate_subject,
            matched=_matched,
        )
    return BuiltinRedTeamReport(reports, all(report.passed for report in reports.values()))
