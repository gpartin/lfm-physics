"""Controlled continuum and large-scale limits of the V3.7 action.

The Klein-Gordon and Schrodinger entries are Lean-verified for one selected
linearized transverse branch. The later entries are mathematical
consequences with the assumptions recorded in ``LIMIT_EQUATIONS``. They are
not claims about every nonlinear V3.7 solution or physical SI observables.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from lfm.equations import EquationRecord
from lfm.v37 import CHI0

C19_SPEED_SQUARED: float = 12.0
C19_SPEED: float = math.sqrt(C19_SPEED_SQUARED)
KG_MASS: float = CHI0
KG_MASS_SQUARED: float = KG_MASS**2
SCHRODINGER_COEFFICIENT: float = C19_SPEED_SQUARED / (2.0 * KG_MASS)
EFFECTIVE_MASS: float = 1.0 / (2.0 * SCHRODINGER_COEFFICIENT)
QUANTUM_EULER_COEFFICIENT: float = 2.0 * SCHRODINGER_COEFFICIENT**2

# One direction from each opposite C19 bond pair. The exact selected-branch
# symbol is four times the weighted sum over these nine representatives.
C19_POSITIVE_DIRECTIONS: tuple[tuple[int, int, int], ...] = (
    (1, 0, 0),
    (0, 1, 0),
    (0, 0, 1),
    (1, 1, 0),
    (1, -1, 0),
    (1, 0, 1),
    (1, 0, -1),
    (0, 1, 1),
    (0, 1, -1),
)
C19_POSITIVE_WEIGHTS: tuple[float, ...] = (2.0,) * 3 + (1.0,) * 6


def _vector3(value: Any, *, name: str) -> np.ndarray:
    result = np.asarray(value, dtype=float)
    if result.shape != (3,):
        raise ValueError(f"{name} must have shape (3,), got {result.shape}")
    if not np.all(np.isfinite(result)):
        raise ValueError(f"{name} must contain only finite values")
    return result


def c19_spatial_symbol(momentum: Any) -> float:
    """Return the exact selected-branch C19 symbol S(k)."""
    k = _vector3(momentum, name="momentum")
    total = 0.0
    for direction, weight in zip(C19_POSITIVE_DIRECTIONS, C19_POSITIVE_WEIGHTS, strict=True):
        total += weight * (1.0 - math.cos(float(np.dot(k, direction))))
    return 4.0 * total


def centered_mode_frequency(momentum: Any, dt: float, *, branch: int = 1) -> float:
    """Solve the exact centered-time dispersion on its principal branch.

    The equation is ``2(1-cos(omega*dt)) = dt^2(361 + S(k))``.
    """
    if not math.isfinite(dt) or dt <= 0.0:
        raise ValueError("dt must be finite and positive")
    if branch not in (-1, 1):
        raise ValueError("branch must be -1 or 1")
    energy = math.sqrt(KG_MASS_SQUARED + c19_spatial_symbol(momentum))
    argument = 0.5 * dt * energy
    if argument > 1.0 + 1.0e-14:
        raise ValueError("mode is outside the stable principal centered-time band")
    argument = min(argument, 1.0)
    return branch * (2.0 / dt) * math.asin(argument)


def klein_gordon_omega_squared(momentum: Any) -> float:
    """Return the proved normalized long-wave symbol 361 + 12|k|^2."""
    k = _vector3(momentum, name="momentum")
    return KG_MASS_SQUARED + C19_SPEED_SQUARED * float(np.dot(k, k))


def klein_gordon_residual(phi_tt: Any, laplacian_phi: Any, phi: Any) -> Any:
    """Return ``phi_tt - 12*Laplacian(phi) + 361*phi``."""
    return phi_tt - C19_SPEED_SQUARED * laplacian_phi + KG_MASS_SQUARED * phi


def schrodinger_frequency(momentum: Any) -> float:
    """Return the proved positive-frequency slow-envelope symbol."""
    k = _vector3(momentum, name="momentum")
    return SCHRODINGER_COEFFICIENT * float(np.dot(k, k))


def schrodinger_residual(u_t: Any, laplacian_u: Any) -> Any:
    """Return ``i*u_t + (6/19)*Laplacian(u)``."""
    return 1j * u_t + SCHRODINGER_COEFFICIENT * laplacian_u


def exact_rest_frequency_shift(momentum: Any) -> float:
    """Return the positive KG frequency after subtracting the rest gap."""
    return math.sqrt(klein_gordon_omega_squared(momentum)) - KG_MASS


def schrodinger_remainder(momentum: Any) -> float:
    """Return exact rest shift minus its Schrodinger approximation."""
    k = _vector3(momentum, name="momentum")
    q = C19_SPEED_SQUARED * float(np.dot(k, k))
    denominator = 2.0 * KG_MASS * (math.sqrt(KG_MASS_SQUARED + q) + KG_MASS) ** 2
    return -(q**2) / denominator


def schrodinger_remainder_bound(momentum: Any) -> float:
    """Return the Lean-proved absolute remainder bound q^2/(8*19^3)."""
    k = _vector3(momentum, name="momentum")
    q = C19_SPEED_SQUARED * float(np.dot(k, k))
    return q**2 / (8.0 * KG_MASS**3)


def madelung_velocity(phase_gradient: Any) -> Any:
    """Return the envelope velocity ``(12/19)*grad(S)``."""
    return 2.0 * SCHRODINGER_COEFFICIENT * np.asarray(phase_gradient)


def continuity_residual(rho_t: Any, divergence_rho_velocity: Any) -> Any:
    """Return the exact Madelung continuity residual."""
    return rho_t + divergence_rho_velocity


def quantum_hamilton_jacobi_residual(
    phase_t: Any,
    phase_gradient_squared: Any,
    amplitude_curvature: Any,
    *,
    epsilon: float = 1.0,
) -> Any:
    """Return the exact quantum Hamilton-Jacobi residual.

    ``amplitude_curvature`` is ``Laplacian(sqrt(rho))/sqrt(rho)`` and must be
    evaluated only where the amplitude is nonzero.
    """
    if not math.isfinite(epsilon) or epsilon < 0.0:
        raise ValueError("epsilon must be finite and nonnegative")
    alpha = SCHRODINGER_COEFFICIENT
    return phase_t + alpha * phase_gradient_squared - alpha * epsilon**2 * amplitude_curvature


def quantum_euler_rhs(gradient_amplitude_curvature: Any, *, epsilon: float = 1.0) -> Any:
    """Return the wave-curvature force in the exact Madelung Euler form."""
    if not math.isfinite(epsilon) or epsilon < 0.0:
        raise ValueError("epsilon must be finite and nonnegative")
    return QUANTUM_EULER_COEFFICIENT * epsilon**2 * np.asarray(gradient_amplitude_curvature)


def hamilton_jacobi_residual(phase_t: Any, phase_gradient_squared: Any) -> Any:
    """Return the free Hamilton-Jacobi residual after the smooth limit."""
    return phase_t + SCHRODINGER_COEFFICIENT * phase_gradient_squared


def classical_hamiltonian(momentum: Any) -> float:
    """Return the free Hamiltonian ``(6/19)|p|^2``."""
    p = _vector3(momentum, name="momentum")
    return SCHRODINGER_COEFFICIENT * float(np.dot(p, p))


def characteristic_velocity(momentum: Any) -> np.ndarray:
    """Return ``dx/dt = (12/19)p`` for the free characteristics."""
    p = _vector3(momentum, name="momentum")
    return 2.0 * SCHRODINGER_COEFFICIENT * p


def liouville_residual(f_t: Any, gradient_x_f: Any, momentum: Any) -> Any:
    """Return the free phase-space transport residual."""
    p = _vector3(momentum, name="momentum")
    gradient = np.asarray(gradient_x_f)
    if gradient.shape[0] != 3:
        raise ValueError("gradient_x_f must have a leading axis of length 3")
    velocity = characteristic_velocity(p)
    return f_t + np.tensordot(velocity, gradient, axes=(0, 0))


def mass_moment_residual(rho_t: Any, divergence_momentum: Any) -> Any:
    """Return the zeroth-moment continuity residual."""
    return rho_t + divergence_momentum


def momentum_moment_residual(momentum_t: Any, divergence_flux: Any) -> Any:
    """Return the first-moment residual, including any supplied pressure."""
    return momentum_t + divergence_flux


def pressureless_euler_residual(velocity_t: Any, advective_acceleration: Any) -> Any:
    """Return the conditional monokinetic pressureless-Euler residual."""
    return velocity_t + advective_acceleration


LIMIT_EQUATIONS: tuple[EquationRecord, ...] = (
    EquationRecord(
        "LIM-V37-DISP",
        "Exact centered C19 dispersion",
        "2(1-cos(omega*dt)) = dt^2[361 + S(k)]",
        "lean-verified",
        "Selected transverse linearized V3.7 branch at finite spacing and timestep.",
        "LeanKleinGordonDerivation KLEINGORDON-003",
    ),
    EquationRecord(
        "LIM-V37-KG",
        "Free Klein-Gordon",
        "(d_t^2 - 12 Delta + 361) phi = 0",
        "lean-verified",
        "Normalized long-wave readout of the selected transverse branch.",
        "LeanKleinGordonDerivation KLEINGORDON-004 through 007 and 014",
    ),
    EquationRecord(
        "LIM-V37-SCH",
        "Free Schrodinger envelope",
        "i d_t u = -(6/19) Delta u",
        "lean-verified",
        "Positive-frequency, rest-phase-removed low-momentum KG envelope.",
        "LeanKleinGordonDerivation KLEINGORDON-008 through 010",
    ),
    EquationRecord(
        "LIM-V37-CONT",
        "Madelung continuity",
        "d_t rho + div(rho v) = 0; v = (12/19) grad S",
        "derived-consequence",
        "Exact amplitude-phase rewrite where the envelope is nonzero.",
        "Paper 45 V40.5 limit-equation hierarchy section 5",
    ),
    EquationRecord(
        "LIM-V37-QHJ",
        "Quantum Hamilton-Jacobi",
        "d_t S + (6/19)|grad S|^2 - (6/19) eps^2 Delta(sqrt(rho))/sqrt(rho) = 0",
        "derived-consequence",
        "Exact amplitude-phase rewrite away from envelope zeros.",
        "Paper 45 V40.5 limit-equation hierarchy section 6",
    ),
    EquationRecord(
        "LIM-V37-QEULER",
        "Quantum Euler",
        "d_t v + (v.grad)v = (72/361) eps^2 grad[Delta(sqrt(rho))/sqrt(rho)]",
        "derived-consequence",
        "Gradient of the quantum Hamilton-Jacobi equation for irrotational flow.",
        "Paper 45 V40.5 limit-equation hierarchy section 6",
    ),
    EquationRecord(
        "LIM-V37-HJ",
        "Free Hamilton-Jacobi",
        "d_t S + (6/19)|grad S|^2 = 0",
        "derived-consequence",
        "Smooth semiclassical family with uniformly controlled wave curvature.",
        "Paper 45 V40.5 limit-equation hierarchy section 7",
    ),
    EquationRecord(
        "LIM-V37-NEWTON-FREE",
        "Newtonian free characteristics",
        "x_dot = (12/19)p; p_dot = 0; x_ddot = 0",
        "derived-consequence",
        "Characteristics of the free Hamilton-Jacobi equation; no force or gravity.",
        "Paper 45 V40.5 limit-equation hierarchy section 7",
    ),
    EquationRecord(
        "LIM-V37-LIOUVILLE",
        "Free Liouville transport",
        "d_t f + (12/19)p.grad_x f = 0",
        "derived-consequence",
        "Free Wigner transport and controlled semiclassical measure.",
        "Paper 45 V40.5 limit-equation hierarchy section 8",
    ),
    EquationRecord(
        "LIM-V37-MOMENTS",
        "Free transport moments",
        "d_t rho + div(rho vbar)=0; d_t(rho vbar)+div(rho vbar tensor vbar + P)=0",
        "derived-consequence",
        "Exact zeroth and first moments; not closed until the momentum distribution is specified.",
        "Paper 45 V40.5 limit-equation hierarchy section 9",
    ),
    EquationRecord(
        "LIM-V37-PRESSURELESS-EULER",
        "Pressureless Euler",
        "d_t rho + div(rho v)=0; d_t v + (v.grad)v=0",
        "conditional-closure",
        "Monokinetic single-stream closure only; invalid after multistreaming.",
        "Paper 45 V40.5 limit-equation hierarchy section 10",
    ),
)
