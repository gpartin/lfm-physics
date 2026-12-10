"""Scoped V3.7 sectors proved from the same reciprocal action.

This module supplies numerical representations of the free Dirac operator,
the selected source-free Maxwell residual, and the weak-clock Poisson readout.
It does not turn these scoped branches into universal nonlinear claims.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import numpy as np

from lfm.equations import EquationRecord
from lfm.limits import C19_SPEED, C19_SPEED_SQUARED, KG_MASS

_I2 = np.eye(2, dtype=np.complex128)
_Z2 = np.zeros((2, 2), dtype=np.complex128)
_SIGMA_X = np.array([[0.0, 1.0], [1.0, 0.0]], dtype=np.complex128)
_SIGMA_Y = np.array([[0.0, -1j], [1j, 0.0]], dtype=np.complex128)
_SIGMA_Z = np.array([[1.0, 0.0], [0.0, -1.0]], dtype=np.complex128)

DIRAC_BETA = np.block([[_I2, _Z2], [_Z2, -_I2]])
DIRAC_ALPHA: tuple[np.ndarray, ...] = tuple(
    np.block([[_Z2, sigma], [sigma, _Z2]]) for sigma in (_SIGMA_X, _SIGMA_Y, _SIGMA_Z)
)
DIRAC_GAMMA: tuple[np.ndarray, ...] = (DIRAC_BETA,) + tuple(
    DIRAC_BETA @ alpha for alpha in DIRAC_ALPHA
)


def _vector3(value: Any, *, name: str) -> np.ndarray:
    result = np.asarray(value, dtype=float)
    if result.shape != (3,):
        raise ValueError(f"{name} must have shape (3,), got {result.shape}")
    if not np.all(np.isfinite(result)):
        raise ValueError(f"{name} must contain only finite values")
    return result


def free_dirac_hamiltonian(momentum: Any, *, mass: float = KG_MASS) -> np.ndarray:
    """Return ``mass*beta + sqrt(12)*alpha.p`` in standard coordinates."""
    p = _vector3(momentum, name="momentum")
    if not math.isfinite(mass) or mass < 0.0:
        raise ValueError("mass must be finite and nonnegative")
    result = mass * DIRAC_BETA.copy()
    for alpha, component in zip(DIRAC_ALPHA, p, strict=True):
        result += C19_SPEED * component * alpha
    return result


def free_dirac_residual(
    spinor_t: Any,
    spatial_derivatives: Any,
    spinor: Any,
    *,
    mass: float = KG_MASS,
) -> np.ndarray:
    """Return ``i gamma^0 d_t psi + i c gamma^j d_j psi - m psi``."""
    psi = np.asarray(spinor, dtype=np.complex128)
    psi_t = np.asarray(spinor_t, dtype=np.complex128)
    gradient = np.asarray(spatial_derivatives, dtype=np.complex128)
    if psi.shape != (4,) or psi_t.shape != (4,) or gradient.shape != (3, 4):
        raise ValueError("spinor, spinor_t, and spatial_derivatives need shapes (4,), (4,), (3,4)")
    result = 1j * (DIRAC_GAMMA[0] @ psi_t) - mass * psi
    for axis in range(3):
        result += 1j * C19_SPEED * (DIRAC_GAMMA[axis + 1] @ gradient[axis])
    return result


@dataclass(frozen=True)
class MaxwellResidual:
    """Four source-free Maxwell residuals in the selected V3.7 wave sector."""

    divergence_e: Any
    divergence_b: Any
    faraday: Any
    ampere: Any


def source_free_maxwell_residual(
    e_t: Any,
    b_t: Any,
    curl_e: Any,
    curl_b: Any,
    divergence_e: Any,
    divergence_b: Any,
) -> MaxwellResidual:
    """Evaluate ``B_t=-curl(E)``, ``E_t=12 curl(B)``, and both Gauss laws."""
    return MaxwellResidual(
        divergence_e=divergence_e,
        divergence_b=divergence_b,
        faraday=np.asarray(b_t) + np.asarray(curl_e),
        ampere=np.asarray(e_t) - C19_SPEED_SQUARED * np.asarray(curl_b),
    )


def weak_clock_poisson_residual(
    laplacian_phi: Any, energy_density: Any, *, response_coefficient: float
) -> Any:
    """Return ``Delta Phi - energy_density/(12*D)`` on the proved family."""
    if not math.isfinite(response_coefficient) or response_coefficient <= 0.0:
        raise ValueError("response_coefficient must be finite and positive")
    return laplacian_phi - energy_density / (C19_SPEED_SQUARED * response_coefficient)


def weak_clock_green_kernel(distance: Any, *, response_coefficient: float) -> Any:
    """Return the positive clock-dent kernel ``1/(4*pi*12*D*r)``."""
    if not math.isfinite(response_coefficient) or response_coefficient <= 0.0:
        raise ValueError("response_coefficient must be finite and positive")
    radius = np.asarray(distance, dtype=float)
    if np.any(~np.isfinite(radius)) or np.any(radius <= 0.0):
        raise ValueError("distance must be finite and strictly positive")
    return 1.0 / (4.0 * math.pi * C19_SPEED_SQUARED * response_coefficient * radius)


DERIVED_EQUATIONS: tuple[EquationRecord, ...] = (
    EquationRecord(
        "DER-V37-DIRAC",
        "Free linearized Dirac sector",
        "(i gamma^0 d_t + i sqrt(12) gamma^j d_j - 19) psi_D = 0",
        "lean-verified",
        "Four-component phase-space readout of the selected uniform-vacuum transverse tangent.",
        "LeanDiracDerivation and LeanEinstein Stage2.FreeDiracSector",
    ),
    EquationRecord(
        "DER-V37-MAXWELL",
        "Selected source-free Maxwell wave",
        "div E=div B=0; d_t B=-curl E; d_t E=12 curl B",
        "lean-verified",
        "Approved four-face circular chi wave along one selected axis, either handedness.",
        "LeanEinstein Stage2.CorkscrewMaxwell",
    ),
    EquationRecord(
        "DER-V37-CLOCK-POISSON",
        "Weak clock Poisson readout",
        "Delta Phi = energy_density/(12 D)",
        "lean-verified",
        (
            "Static first-order source law on the declared rotating populated family; "
            "clock is |chi|/19."
        ),
        "LeanEinstein Stage2 BodyContinuum and ThreeSectors",
    ),
    EquationRecord(
        "OPEN-V37-NEWTON-FORCE",
        "Sourced Newtonian force",
        "m_eff x_ddot = -grad V",
        "open",
        "Requires a common envelope potential derived from the live reciprocal fields.",
        "Paper 45 V40.5 limit-equation hierarchy section 11",
    ),
    EquationRecord(
        "OPEN-V37-EINSTEIN",
        "Einstein field equations",
        "G_mn = 8 pi G T_mn",
        "open",
        "Requires internal metric reconstruction, nonlinear backreaction, and radiative closure.",
        "LeanEinstein five-stage program; stages 3 through 5 remain open",
    ),
    EquationRecord(
        "OPEN-V37-NAVIER-STOKES",
        "Navier-Stokes",
        "rho(D_t v) = -grad p + viscosity terms + force",
        "open",
        (
            "Requires collisions, closure, equation of state, and dissipative scaling "
            "not derived here."
        ),
        "Paper 45 V40.5 limit-equation hierarchy sections 9, 10, and 15",
    ),
)
