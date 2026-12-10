"""Numerical health and conservation diagnostics for native LFM runs.

The centered scheme is reversible and symplectic, but it is not exactly
energy conserving.  Reports in this module therefore identify the diagnostic
and its numerical interpretation instead of calling every bounded quantity an
exact invariant.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import numpy as np

from lfm.v37 import V37State, hamiltonian

if TYPE_CHECKING:
    from collections.abc import Callable


def _cpu(value: Any) -> np.ndarray:
    module = type(value).__module__.split(".", 1)[0]
    if module == "cupy":  # pragma: no cover - optional GPU path
        import cupy as cp  # type: ignore[import-untyped]

        return cp.asnumpy(value)
    return np.asarray(value)


@dataclass(frozen=True)
class StateHealthReport:
    """Finite-value and magnitude audit for one committed native state."""

    finite: bool
    maximum_psi: float
    maximum_chi: float
    step: int


def state_health(state: V37State) -> StateHealthReport:
    arrays = tuple(_cpu(value) for value in (state.psi, state.psi_prev, state.chi, state.chi_prev))
    finite = all(bool(np.all(np.isfinite(value))) for value in arrays)
    return StateHealthReport(
        finite,
        float(max(np.max(np.abs(arrays[0])), np.max(np.abs(arrays[1])))),
        float(max(np.max(np.abs(arrays[2])), np.max(np.abs(arrays[3])))),
        state.step,
    )


@dataclass(frozen=True)
class PhaseChargeReport:
    """Discrete two-layer Noether-charge diagnostics for both complex fields."""

    psi: float
    chi: float


def phase_charges(state: V37State, dt: float) -> PhaseChargeReport:
    """Return the independent global-phase charges of the centered update.

    For a real phase-invariant potential, ``Im(<q_prev,q>)/dt`` is preserved
    by the centered two-layer recurrence up to floating-point roundoff.
    """
    if not math.isfinite(dt) or dt <= 0.0:
        raise ValueError("dt must be finite and positive")
    psi = _cpu(state.psi)
    psi_prev = _cpu(state.psi_prev)
    chi = _cpu(state.chi)
    chi_prev = _cpu(state.chi_prev)
    return PhaseChargeReport(
        float(np.imag(np.vdot(psi_prev, psi)) / dt),
        float(np.imag(np.vdot(chi_prev, chi)) / dt),
    )


@dataclass(frozen=True)
class HamiltonianEstimate:
    """Continuous Hamiltonian evaluated with a backward numerical velocity."""

    value: float
    velocity_scheme: str = "backward first difference"


def hamiltonian_estimate(state: V37State, dt: float, *, chi0: float = 19.0) -> HamiltonianEstimate:
    if not math.isfinite(dt) or dt <= 0.0:
        raise ValueError("dt must be finite and positive")
    psi_velocity = (state.psi - state.psi_prev) / dt
    chi_velocity = (state.chi - state.chi_prev) / dt
    value = hamiltonian(state.psi, state.chi, psi_velocity, chi_velocity, chi0=chi0)
    return HamiltonianEstimate(float(_cpu(value)))


@dataclass(frozen=True)
class RelativeDrift:
    initial: float
    current: float
    absolute: float
    relative: float


def relative_drift(initial: float, current: float) -> RelativeDrift:
    if not math.isfinite(initial) or not math.isfinite(current):
        raise ValueError("drift endpoints must be finite")
    absolute = current - initial
    scale = max(abs(initial), np.finfo(float).tiny)
    return RelativeDrift(initial, current, absolute, abs(absolute) / scale)


def health_observer() -> Callable[[V37State, float], StateHealthReport]:
    return lambda state, _dt: state_health(state)


def phase_charge_observer() -> Callable[[V37State, float], PhaseChargeReport]:
    return phase_charges


def hamiltonian_observer(*, chi0: float = 19.0) -> Callable[[V37State, float], HamiltonianEstimate]:
    return lambda state, dt: hamiltonian_estimate(state, dt, chi0=chi0)
