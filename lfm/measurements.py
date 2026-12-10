"""Measurements of the equation sectors supported by the V3.7 package.

Each report distinguishes applicability, residual size, and the scoped claim.
The functions inspect native state or an explicitly derived readout; they do
not promote a selected branch to a universal physical claim.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import numpy as np

from lfm.derived import DIRAC_GAMMA
from lfm.limits import (
    C19_SPEED,
    C19_SPEED_SQUARED,
    KG_MASS,
    centered_mode_frequency,
    schrodinger_frequency,
)
from lfm.operators import (
    c19_tangent_force,
    curl,
    divergence,
    negative_c19_laplacian,
    periodic_spectral_gradient,
)
from lfm.v37 import CHI0, V37State, accelerations, centered_step, density

if TYPE_CHECKING:
    from collections.abc import Callable

    from lfm.patterns import DiracPlaneWave, InverseRadiusPattern


@dataclass(frozen=True)
class ResidualNorm:
    """Absolute and scale-normalized residual norms."""

    rms: float
    maximum: float
    reference_rms: float
    relative_rms: float


@dataclass(frozen=True)
class KleinGordonReport:
    applicable: bool
    matches_selected_tangent: bool
    residual: ResidualNorm
    dominant_mode: tuple[int, int, int]
    wavevector: tuple[float, float, float]
    measured_phase_step: float
    expected_phase_step: float
    phase_error: float
    chi_backreaction_rms: float
    equation_id: str = "LIM-V37-KG"
    scope: str = "Selected transverse linearized V3.7 tangent."


@dataclass(frozen=True)
class SchrodingerReport:
    applicable: bool
    matches_slow_envelope: bool
    wavevector: tuple[float, float, float]
    measured_frequency_shift: float
    expected_frequency_shift: float
    relative_frequency_error: float
    low_momentum: bool
    equation_id: str = "LIM-V37-SCH"
    scope: str = "Positive-frequency low-momentum envelope of the selected KG tangent."


@dataclass(frozen=True)
class MaxwellWaveReport:
    applicable: bool
    matches_selected_sector: bool
    divergence_e: ResidualNorm
    divergence_b: ResidualNorm
    faraday: ResidualNorm
    ampere: ResidualNorm
    psi_leakage_rms: float
    chi_density_defect_rms: float
    field_activity_rms: float
    equation_id: str = "DER-V37-MAXWELL"
    scope: str = "Selected axial circular source-free Maxwell wave sector."


@dataclass(frozen=True)
class DiracReport:
    applicable: bool
    matches_free_dirac: bool
    residual: ResidualNorm
    equation_id: str = "DER-V37-DIRAC"
    scope: str = "Free linearized four-component Dirac readout."


@dataclass(frozen=True)
class InverseRadiusReport:
    applicable: bool
    matches_discrete_poisson: bool
    matches_inverse_radius: bool
    poisson_residual: ResidualNorm
    fitted_inverse_radius_coefficient: float
    expected_inverse_radius_coefficient: float
    coefficient_relative_error: float
    equation_id: str = "DER-V37-CLOCK-POISSON"
    scope: str = "Weak clock-dent C19 Green readout; not a force law."


def _cpu(value: Any) -> np.ndarray:
    module = type(value).__module__.split(".", 1)[0]
    if module == "cupy":  # pragma: no cover - optional GPU path
        import cupy as cp  # type: ignore[import-untyped]

        return cp.asnumpy(value)
    return np.asarray(value)


def _residual_norm(residual: Any, reference: Any = 1.0) -> ResidualNorm:
    value = np.asarray(residual)
    magnitude = np.abs(value)
    rms = float(np.sqrt(np.mean(magnitude**2)))
    maximum = float(np.max(magnitude))
    reference_value = np.asarray(reference)
    reference_rms = float(np.sqrt(np.mean(np.abs(reference_value) ** 2)))
    relative = rms / max(reference_rms, np.finfo(float).tiny)
    return ResidualNorm(rms, maximum, reference_rms, relative)


def _dominant_mode(field: np.ndarray) -> tuple[tuple[int, int, int], np.ndarray]:
    spectrum = np.fft.fftn(field)
    flat_index = int(np.argmax(np.abs(spectrum)))
    index = np.unravel_index(flat_index, field.shape)
    signed_values = tuple(
        int(value if value <= size // 2 else value - size)
        for value, size in zip(index, field.shape, strict=True)
    )
    signed = (signed_values[0], signed_values[1], signed_values[2])
    wavevector = 2.0 * np.pi * np.asarray(signed, dtype=float) / np.asarray(field.shape)
    return signed, wavevector


def _phase_step(previous: np.ndarray, current: np.ndarray) -> float:
    overlap = np.vdot(previous, current)
    if abs(overlap) <= np.finfo(float).tiny:
        return math.nan
    return float(-np.angle(overlap))


def _wrapped_error(value: float, expected: float) -> float:
    difference = value - expected
    return float(math.atan2(math.sin(difference), math.cos(difference)))


def measure_klein_gordon(
    state: V37State,
    dt: float,
    *,
    component: int = 1,
    tolerance: float = 1.0e-6,
) -> KleinGordonReport:
    """Measure the selected transverse KG tangent in a native state."""
    if component not in (1, 2):
        raise ValueError("component must be one of the two transverse Psi components")
    current = _cpu(state.psi[component]).astype(np.complex128, copy=False)
    previous = _cpu(state.psi_prev[component]).astype(np.complex128, copy=False)
    amplitude = float(np.sqrt(np.mean(np.abs(current) ** 2)))
    applicable = bool(amplitude > 100.0 * np.finfo(float).eps)
    mode, wavevector = _dominant_mode(current)
    expected_step = centered_mode_frequency(wavevector, dt) * dt
    measured_step = _phase_step(previous, current)
    phase_error = _wrapped_error(measured_step, expected_step) if applicable else math.nan

    native = accelerations(state.psi, state.chi)
    native_component = _cpu(native.psi[component])
    tangent = c19_tangent_force(current)
    residual = _residual_norm(native_component - tangent, tangent)
    chi_backreaction = float(np.sqrt(np.mean(np.abs(_cpu(native.chi)) ** 2)))
    matches = bool(
        applicable
        and residual.relative_rms <= tolerance
        and abs(phase_error) <= max(tolerance, 1.0e-12)
    )
    return KleinGordonReport(
        applicable,
        matches,
        residual,
        mode,
        (float(wavevector[0]), float(wavevector[1]), float(wavevector[2])),
        measured_step,
        expected_step,
        phase_error,
        chi_backreaction,
    )


def measure_schrodinger(
    state: V37State,
    dt: float,
    *,
    component: int = 1,
    max_momentum: float = 0.5,
    tolerance: float = 0.05,
) -> SchrodingerReport:
    """Measure the positive-frequency slow envelope of the KG tangent."""
    kg = measure_klein_gordon(state, dt, component=component, tolerance=max(tolerance, 1e-6))
    wavevector = np.asarray(kg.wavevector)
    current = _cpu(state.psi[component])
    previous = _cpu(state.psi_prev[component])
    measured_omega = _phase_step(previous, current) / dt
    rest_omega = centered_mode_frequency((0.0, 0.0, 0.0), dt)
    measured_shift = measured_omega - rest_omega
    expected_shift = schrodinger_frequency(wavevector)
    error = abs(measured_shift - expected_shift) / max(abs(expected_shift), np.finfo(float).tiny)
    low_momentum = bool(float(np.linalg.norm(wavevector)) <= max_momentum)
    applicable = kg.applicable and measured_omega > 0.0
    return SchrodingerReport(
        applicable,
        bool(applicable and low_momentum and error <= tolerance),
        kg.wavevector,
        float(measured_shift),
        float(expected_shift),
        float(error),
        low_momentum,
    )


def _maxwell_fields(
    chi_current: np.ndarray,
    chi_next: np.ndarray,
    *,
    dt: float,
    spacing: float,
) -> tuple[np.ndarray, np.ndarray]:
    electric = -(chi_next - chi_current) / dt
    magnetic = curl(chi_current, forward=True, spacing=spacing)
    return electric, magnetic


def measure_maxwell(
    state: V37State,
    dt: float,
    *,
    spacing: float = 1.0,
    tolerance: float = 1.0e-9,
) -> MaxwellWaveReport:
    """Measure the proved axial circular Maxwell sector from native fields.

    The complete action deterministically supplies two forecast layers.  This
    permits staggered time residuals to be evaluated from one committed
    two-layer state without accepting caller-supplied E or B arrays.
    """
    first = centered_step(state, dt)
    second = centered_step(first, dt)
    chi0 = _cpu(state.chi)
    chi1 = _cpu(first.chi)
    chi2 = _cpu(second.chi)
    electric0, magnetic0 = _maxwell_fields(chi0, chi1, dt=dt, spacing=spacing)
    electric1, magnetic1 = _maxwell_fields(chi1, chi2, dt=dt, spacing=spacing)
    faraday_value = (magnetic1 - magnetic0) / dt + curl(electric0, forward=True, spacing=spacing)
    ampere_value = (electric1 - electric0) / dt - C19_SPEED_SQUARED * curl(
        magnetic1, forward=False, spacing=spacing
    )
    div_e_value = divergence(electric0, forward=False, spacing=spacing)
    div_b_value = divergence(magnetic0, forward=True, spacing=spacing)
    faraday_reference = (magnetic1 - magnetic0) / dt
    ampere_reference = (electric1 - electric0) / dt
    activity = float(np.sqrt(np.mean(np.abs(electric0) ** 2) + np.mean(np.abs(magnetic0) ** 2)))
    div_e = _residual_norm(div_e_value, electric0 / max(spacing, np.finfo(float).tiny))
    div_b = _residual_norm(div_b_value, magnetic0 / max(spacing, np.finfo(float).tiny))
    faraday = _residual_norm(faraday_value, faraday_reference)
    ampere = _residual_norm(ampere_value, ampere_reference)
    psi_leakage = float(np.sqrt(np.mean(np.abs(_cpu(state.psi)) ** 2)))
    density_defect = _cpu(density(state.chi)) - CHI0**2
    density_defect_rms = float(np.sqrt(np.mean(np.abs(density_defect) ** 2)))
    applicable = bool(activity > 100.0 * np.finfo(float).eps)
    residuals = (div_e, div_b, faraday, ampere)
    matches = bool(
        applicable
        and all(item.relative_rms <= tolerance or item.rms <= tolerance for item in residuals)
        and psi_leakage <= tolerance * max(activity, 1.0)
        and density_defect_rms <= tolerance * CHI0**2
    )
    return MaxwellWaveReport(
        applicable,
        matches,
        div_e,
        div_b,
        faraday,
        ampere,
        psi_leakage,
        density_defect_rms,
        activity,
    )


def measure_dirac(
    spinor: Any,
    spinor_t: Any,
    *,
    spacing: float = 1.0,
    mass: float = KG_MASS,
    tolerance: float = 1.0e-10,
) -> DiracReport:
    """Measure the free Dirac equation on a periodic four-component readout."""
    value = np.asarray(spinor, dtype=np.complex128)
    time_derivative = np.asarray(spinor_t, dtype=np.complex128)
    if value.ndim != 4 or value.shape[0] != 4 or time_derivative.shape != value.shape:
        raise ValueError("spinor and spinor_t must have shape (4, nx, ny, nz)")
    gradient = periodic_spectral_gradient(value, spacing=spacing)
    residual = 1j * np.einsum("ab,b...->a...", DIRAC_GAMMA[0], time_derivative)
    residual -= mass * value
    for axis in range(3):
        residual += (
            1j * C19_SPEED * np.einsum("ab,b...->a...", DIRAC_GAMMA[axis + 1], gradient[axis])
        )
    reference = mass * value
    norm = _residual_norm(residual, reference)
    applicable = bool(float(np.sqrt(np.mean(np.abs(value) ** 2))) > 100.0 * np.finfo(float).eps)
    return DiracReport(applicable, bool(applicable and norm.relative_rms <= tolerance), norm)


def measure_dirac_pattern(pattern: DiracPlaneWave, *, tolerance: float = 1.0e-10) -> DiracReport:
    """Measure a constructed free-Dirac readout pattern."""
    return measure_dirac(pattern.spinor, pattern.spinor_t, tolerance=tolerance)


def _native_subject(subject: Any) -> tuple[V37State, float]:
    if hasattr(subject, "state") and callable(subject.state) and hasattr(subject, "dt"):
        return subject.state(), float(subject.dt)
    if isinstance(subject, tuple) and len(subject) == 2 and isinstance(subject[0], V37State):
        return subject[0], float(subject[1])
    raise TypeError("native derivation subject must be a LatticePattern or (V37State, dt)")


def measure_klein_gordon_subject(subject: Any, **kwargs: Any) -> KleinGordonReport:
    state, dt = _native_subject(subject)
    return measure_klein_gordon(state, dt, **kwargs)


def measure_schrodinger_subject(subject: Any, **kwargs: Any) -> SchrodingerReport:
    state, dt = _native_subject(subject)
    return measure_schrodinger(state, dt, **kwargs)


def measure_maxwell_subject(subject: Any, **kwargs: Any) -> MaxwellWaveReport:
    state, dt = _native_subject(subject)
    return measure_maxwell(state, dt, **kwargs)


def measure_dirac_subject(subject: Any, **kwargs: Any) -> DiracReport:
    if not all(hasattr(subject, name) for name in ("spinor", "spinor_t")):
        raise TypeError("Dirac subject must expose spinor and spinor_t readouts")
    return measure_dirac(subject.spinor, subject.spinor_t, **kwargs)


def measure_pattern(pattern: Any) -> Any:
    """Dispatch a canonical pattern to its registered equation measurement."""
    equation_id = getattr(pattern, "equation_id", None)
    if not isinstance(equation_id, str):
        raise TypeError("pattern must declare a string equation_id")
    from lfm.derivations import evaluate_derivation

    return evaluate_derivation(equation_id, pattern).report


def measure_inverse_radius(
    pattern: InverseRadiusPattern,
    *,
    poisson_tolerance: float = 1.0e-10,
    coefficient_tolerance: float = 0.25,
) -> InverseRadiusReport:
    """Measure the exact periodic C19 Poisson solve and its ``1/r`` tail."""
    lhs = negative_c19_laplacian(pattern.dent, spacing=pattern.spacing)
    rhs = pattern.source / (12.0 * pattern.response_coefficient)
    residual = _residual_norm(lhs - rhs, rhs)

    shape = pattern.dent.shape
    coordinates = np.indices(shape)
    distance_sq = np.zeros(shape, dtype=float)
    for axis, size in enumerate(shape):
        raw = np.abs(coordinates[axis] - pattern.center[axis])
        periodic = np.minimum(raw, size - raw) * pattern.spacing
        distance_sq += periodic**2
    radius = np.sqrt(distance_sq)
    lower = 2.0 * pattern.spacing
    upper = 0.3 * min(size * pattern.spacing for size in shape)
    mask = (radius >= lower) & (radius <= upper)
    if np.count_nonzero(mask) < 4:
        fitted = math.nan
        coefficient_error = math.inf
        inverse_applicable = False
    else:
        design = np.column_stack((1.0 / radius[mask], np.ones(np.count_nonzero(mask))))
        fitted, _offset = np.linalg.lstsq(design, pattern.dent[mask], rcond=None)[0]
        expected = pattern.source_strength / (4.0 * np.pi * 12.0 * pattern.response_coefficient)
        coefficient_error = abs(float(fitted) - expected) / max(abs(expected), np.finfo(float).tiny)
        inverse_applicable = True
    expected = pattern.source_strength / (4.0 * np.pi * 12.0 * pattern.response_coefficient)
    return InverseRadiusReport(
        inverse_applicable,
        residual.relative_rms <= poisson_tolerance,
        bool(inverse_applicable and coefficient_error <= coefficient_tolerance),
        residual,
        float(fitted),
        float(expected),
        float(coefficient_error),
    )


def maxwell_observer(
    *, spacing: float = 1.0, tolerance: float = 1.0e-9
) -> Callable[[V37State, float], MaxwellWaveReport]:
    """Return a run observer for the selected Maxwell sector."""
    return lambda state, dt: measure_maxwell(state, dt, spacing=spacing, tolerance=tolerance)


def klein_gordon_observer(
    *, component: int = 1, tolerance: float = 1.0e-6
) -> Callable[[V37State, float], KleinGordonReport]:
    """Return a run observer for the selected KG tangent."""
    return lambda state, dt: measure_klein_gordon(
        state, dt, component=component, tolerance=tolerance
    )


def schrodinger_observer(
    *, component: int = 1, max_momentum: float = 0.5, tolerance: float = 0.05
) -> Callable[[V37State, float], SchrodingerReport]:
    """Return a run observer for the slow positive-frequency envelope."""
    return lambda state, dt: measure_schrodinger(
        state,
        dt,
        component=component,
        max_momentum=max_momentum,
        tolerance=tolerance,
    )
