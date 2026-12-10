"""Constructors for native and derived V3.7 equation patterns.

Native patterns carry both committed layers required by the centered update.
Readout patterns are explicitly labeled and cannot be loaded as native state.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import TYPE_CHECKING, Any, Literal

import numpy as np

if TYPE_CHECKING:
    from collections.abc import Mapping

from lfm.derived import free_dirac_hamiltonian
from lfm.limits import C19_POSITIVE_DIRECTIONS, C19_POSITIVE_WEIGHTS, centered_mode_frequency
from lfm.v37 import CHI0, V37State


def _shape3(shape: int | tuple[int, int, int]) -> tuple[int, int, int]:
    result = (shape, shape, shape) if isinstance(shape, int) else tuple(shape)
    if len(result) != 3 or any(not isinstance(size, int) or size < 2 for size in result):
        raise ValueError("shape must contain three integer sizes of at least 2")
    return result


def _mode3(mode: tuple[int, int, int], shape: tuple[int, int, int]) -> tuple[int, int, int]:
    result = tuple(int(value) for value in mode)
    if len(result) != 3:
        raise ValueError("mode must contain three integers")
    if all(value % size == 0 for value, size in zip(result, shape, strict=True)):
        raise ValueError("mode must be nonzero on the periodic lattice")
    return result


def _wavevector(mode: tuple[int, int, int], shape: tuple[int, int, int]) -> np.ndarray:
    return 2.0 * np.pi * np.asarray(mode, dtype=float) / np.asarray(shape, dtype=float)


def _phase_grid(shape: tuple[int, int, int], wavevector: np.ndarray) -> np.ndarray:
    coordinates = np.indices(shape, dtype=float)
    return np.tensordot(wavevector, coordinates, axes=(0, 0))


def _vacuum_arrays(shape: tuple[int, int, int]) -> tuple[np.ndarray, np.ndarray]:
    psi = np.zeros((3,) + shape, dtype=np.complex128)
    chi = np.zeros_like(psi)
    chi[0] = CHI0
    return psi, chi


@dataclass(frozen=True)
class LatticePattern:
    """A complete two-layer native pattern with provenance and scope."""

    name: str
    equation_id: str
    psi: np.ndarray
    psi_prev: np.ndarray
    chi: np.ndarray
    chi_prev: np.ndarray
    dt: float
    scope: str
    additive: bool = False
    metadata: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        state = V37State(self.psi, self.psi_prev, self.chi, self.chi_prev)
        if not np.isfinite(self.dt) or self.dt <= 0.0:
            raise ValueError("dt must be finite and positive")
        object.__setattr__(self, "psi", np.asarray(state.psi, dtype=np.complex128).copy())
        object.__setattr__(self, "psi_prev", np.asarray(state.psi_prev, dtype=np.complex128).copy())
        object.__setattr__(self, "chi", np.asarray(state.chi, dtype=np.complex128).copy())
        object.__setattr__(self, "chi_prev", np.asarray(state.chi_prev, dtype=np.complex128).copy())
        object.__setattr__(self, "metadata", MappingProxyType(dict(self.metadata)))

    @property
    def shape(self) -> tuple[int, int, int]:
        return self.psi.shape[1:]

    def state(self) -> V37State:
        """Return an independent committed state for simulation or measurement."""
        return V37State(
            psi=self.psi.copy(),
            psi_prev=self.psi_prev.copy(),
            chi=self.chi.copy(),
            chi_prev=self.chi_prev.copy(),
        )


@dataclass(frozen=True)
class DiracPlaneWave:
    """A four-component free-Dirac readout pattern, not a native field state."""

    spinor: np.ndarray
    spinor_prev: np.ndarray
    spinor_t: np.ndarray
    momentum: np.ndarray
    energy: float
    dt: float
    frequency_sign: Literal[-1, 1]
    scope: str = "Free linearized four-component Dirac readout."
    equation_id: str = "DER-V37-DIRAC"


@dataclass(frozen=True)
class InverseRadiusPattern:
    """Finite periodic C19 Green readout and its continuum comparison."""

    dent: np.ndarray
    source: np.ndarray
    continuum: np.ndarray
    center: tuple[int, int, int]
    spacing: float
    response_coefficient: float
    source_strength: float
    equation_id: str = "DER-V37-CLOCK-POISSON"
    scope: str = "Weak clock-dent readout; not a derived force law."


def vacuum_pattern(shape: int | tuple[int, int, int] = 16, *, dt: float = 0.005) -> LatticePattern:
    """Return the exact uniform V3.7 vacuum."""
    lattice_shape = _shape3(shape)
    psi, chi = _vacuum_arrays(lattice_shape)
    return LatticePattern(
        "uniform-vacuum",
        "NATIVE-V37-VACUUM",
        psi,
        psi.copy(),
        chi,
        chi.copy(),
        dt,
        "Exact stationary native vacuum.",
        additive=False,
    )


def klein_gordon_mode(
    shape: int | tuple[int, int, int],
    mode: tuple[int, int, int],
    *,
    amplitude: complex = 1.0e-5,
    dt: float = 0.005,
    time_index: int = 0,
) -> LatticePattern:
    """Prepare the selected transverse native tangent carrying one KG mode.

    This is an exact solution of the action-derived tangent recurrence.  A
    finite amplitude is only an approximate solution of the nonlinear action.
    """
    lattice_shape = _shape3(shape)
    lattice_mode = _mode3(mode, lattice_shape)
    if not np.isfinite(amplitude.real) or not np.isfinite(amplitude.imag) or amplitude == 0:
        raise ValueError("amplitude must be finite and nonzero")
    k = _wavevector(lattice_mode, lattice_shape)
    omega = centered_mode_frequency(k, dt)
    spatial_phase = _phase_grid(lattice_shape, k)
    phase = spatial_phase - time_index * omega * dt
    phase_prev = spatial_phase - (time_index - 1) * omega * dt
    psi, chi = _vacuum_arrays(lattice_shape)
    psi_prev = np.zeros_like(psi)
    psi[1] = amplitude * np.exp(1j * phase)
    psi_prev[1] = amplitude * np.exp(1j * phase_prev)
    return LatticePattern(
        "transverse-klein-gordon-mode",
        "LIM-V37-KG",
        psi,
        psi_prev,
        chi,
        chi.copy(),
        dt,
        "Selected transverse linearized V3.7 tangent; finite amplitude is approximate.",
        additive=True,
        metadata={
            "mode": lattice_mode,
            "wavevector": tuple(float(value) for value in k),
            "omega": float(omega),
            "amplitude": complex(amplitude),
            "polarization_component": 1,
        },
    )


def schrodinger_envelope_mode(
    shape: int | tuple[int, int, int],
    mode: tuple[int, int, int],
    *,
    amplitude: complex = 1.0e-5,
    dt: float = 0.005,
    time_index: int = 0,
) -> LatticePattern:
    """Prepare the positive-frequency low-momentum KG carrier for its envelope."""
    pattern = klein_gordon_mode(shape, mode, amplitude=amplitude, dt=dt, time_index=time_index)
    metadata = dict(pattern.metadata)
    metadata["carrier_removed_for_readout"] = CHI0
    return LatticePattern(
        "positive-frequency-schrodinger-envelope",
        "LIM-V37-SCH",
        pattern.psi,
        pattern.psi_prev,
        pattern.chi,
        pattern.chi_prev,
        pattern.dt,
        "Positive-frequency low-momentum envelope of the selected KG tangent.",
        additive=True,
        metadata=metadata,
    )


def maxwell_light_wave(
    shape: int | tuple[int, int, int],
    *,
    mode_number: int = 1,
    amplitude: float = 1.0,
    handedness: Literal["left", "right"] = "right",
    dt: float = 1.0 / 19.0,
    time_index: int = 0,
) -> LatticePattern:
    """Prepare the exact axial circular native wave proved in the V3.7 action.

    The wave travels along the third lattice axis.  Its two transverse ``chi``
    components rotate while the longitudinal component maintains
    ``|chi|=19``.  The previous layer is phase matched to the exact centered
    dispersion, so the canonical update advances the pattern without a held
    track or post-step correction.
    """
    lattice_shape = _shape3(shape)
    if not isinstance(mode_number, int) or mode_number == 0:
        raise ValueError("mode_number must be a nonzero integer")
    if not np.isfinite(amplitude) or not 0.0 < abs(amplitude) <= CHI0:
        raise ValueError("abs(amplitude) must lie in (0, 19]")
    if handedness not in ("left", "right"):
        raise ValueError("handedness must be 'left' or 'right'")
    if not np.isfinite(dt) or dt <= 0.0:
        raise ValueError("dt must be finite and positive")
    hand = 1.0 if handedness == "right" else -1.0
    pitch = 2.0 * np.pi * mode_number / lattice_shape[2]
    argument = math.sqrt(12.0) * dt * abs(math.sin(pitch / 2.0))
    if argument > 1.0 + 1.0e-14:
        raise ValueError("wave lies outside the stable centered-time band")
    phase_advance = 2.0 * math.asin(min(argument, 1.0))
    if pitch < 0.0:
        phase_advance = -phase_advance
    longitudinal = math.sqrt(max(0.0, CHI0**2 - amplitude**2))
    z = np.arange(lattice_shape[2], dtype=float)[None, None, :]
    phase = pitch * z - time_index * phase_advance
    phase_prev = pitch * z - (time_index - 1) * phase_advance
    psi = np.zeros((3,) + lattice_shape, dtype=np.complex128)
    chi = np.zeros_like(psi)
    chi_prev = np.zeros_like(psi)
    chi[0] = amplitude * np.cos(phase)
    chi[1] = hand * amplitude * np.sin(phase)
    chi[2] = longitudinal
    chi_prev[0] = amplitude * np.cos(phase_prev)
    chi_prev[1] = hand * amplitude * np.sin(phase_prev)
    chi_prev[2] = longitudinal
    return LatticePattern(
        "exact-circular-maxwell-light-wave",
        "DER-V37-MAXWELL",
        psi,
        psi.copy(),
        chi,
        chi_prev,
        dt,
        "Exact native axial circular wave and selected source-free Maxwell readout.",
        additive=False,
        metadata={
            "axis": 2,
            "mode_number": mode_number,
            "pitch": pitch,
            "phase_advance": phase_advance,
            "omega": phase_advance / dt,
            "handedness": handedness,
            "amplitude": amplitude,
            "longitudinal": longitudinal,
        },
    )


def dirac_plane_wave(
    shape: int | tuple[int, int, int],
    mode: tuple[int, int, int],
    *,
    spin: Literal[0, 1] = 0,
    frequency_sign: Literal[-1, 1] = 1,
    amplitude: complex = 1.0,
    dt: float = 0.005,
) -> DiracPlaneWave:
    """Construct a free four-component Dirac readout plane wave.

    This constructor operates in the derived readout space.  It deliberately
    does not claim to place a nonlinear localized electron in the native
    ``Psi``/``chi`` lattice.
    """
    lattice_shape = _shape3(shape)
    lattice_mode = _mode3(mode, lattice_shape)
    if spin not in (0, 1):
        raise ValueError("spin must be 0 or 1")
    if frequency_sign not in (-1, 1):
        raise ValueError("frequency_sign must be -1 or 1")
    if amplitude == 0 or not np.isfinite(amplitude.real) or not np.isfinite(amplitude.imag):
        raise ValueError("amplitude must be finite and nonzero")
    momentum = _wavevector(lattice_mode, lattice_shape)
    hamiltonian = free_dirac_hamiltonian(momentum)
    energies, vectors = np.linalg.eigh(hamiltonian)
    index = (2 + spin) if frequency_sign > 0 else spin
    eigenvalue = float(energies[index])
    basis = vectors[:, index]
    phase = np.exp(1j * _phase_grid(lattice_shape, momentum))
    spinor = amplitude * basis[:, None, None, None] * phase[None, ...]
    spinor_t = -1j * eigenvalue * spinor
    spinor_prev = spinor * np.exp(1j * eigenvalue * dt)
    return DiracPlaneWave(
        spinor=spinor,
        spinor_prev=spinor_prev,
        spinor_t=spinor_t,
        momentum=momentum,
        energy=abs(eigenvalue),
        dt=dt,
        frequency_sign=frequency_sign,
    )


def inverse_radius_pattern(
    shape: int | tuple[int, int, int],
    *,
    center: tuple[int, int, int] | None = None,
    response_coefficient: float,
    source_strength: float = 1.0,
    spacing: float = 1.0,
) -> InverseRadiusPattern:
    """Construct the exact mean-zero periodic C19 Green readout.

    The finite torus cannot carry an uncompensated Poisson source, so the
    exact discrete pattern uses a point source plus the required uniform
    neutralizing background.  ``continuum`` supplies the corresponding
    positive ``1/r`` comparison away from the source.
    """
    lattice_shape = _shape3(shape)
    if not np.isfinite(response_coefficient) or response_coefficient <= 0.0:
        raise ValueError("response_coefficient must be finite and positive")
    if not np.isfinite(source_strength) or source_strength == 0.0:
        raise ValueError("source_strength must be finite and nonzero")
    if not np.isfinite(spacing) or spacing <= 0.0:
        raise ValueError("spacing must be finite and positive")
    origin = center or tuple(size // 2 for size in lattice_shape)
    if len(origin) != 3 or any(
        not 0 <= value < size for value, size in zip(origin, lattice_shape, strict=True)
    ):
        raise ValueError("center must lie inside the lattice")
    source = np.zeros(lattice_shape, dtype=float)
    source[origin] = source_strength
    source -= source_strength / np.prod(lattice_shape)

    frequencies = [2.0 * np.pi * np.fft.fftfreq(size) for size in lattice_shape]
    kx, ky, kz = np.meshgrid(*frequencies, indexing="ij")
    symbol = np.zeros(lattice_shape, dtype=float)
    for direction, weight in zip(C19_POSITIVE_DIRECTIONS, C19_POSITIVE_WEIGHTS, strict=True):
        angle = direction[0] * kx + direction[1] * ky + direction[2] * kz
        symbol += 4.0 * weight * (1.0 - np.cos(angle))
    radial_symbol = symbol / (12.0 * spacing**2)
    source_spectrum = np.fft.fftn(source)
    dent_spectrum = np.zeros_like(source_spectrum)
    mask = radial_symbol > 1.0e-14
    dent_spectrum[mask] = source_spectrum[mask] / (
        12.0 * response_coefficient * radial_symbol[mask]
    )
    dent = np.fft.ifftn(dent_spectrum).real

    coordinates = np.indices(lattice_shape)
    distance_sq = np.zeros(lattice_shape, dtype=float)
    for axis, size in enumerate(lattice_shape):
        raw = np.abs(coordinates[axis] - origin[axis])
        periodic = np.minimum(raw, size - raw) * spacing
        distance_sq += periodic**2
    distance = np.sqrt(distance_sq)
    continuum = np.full(lattice_shape, np.nan, dtype=float)
    away = distance > 0.0
    continuum[away] = source_strength / (4.0 * np.pi * 12.0 * response_coefficient * distance[away])
    return InverseRadiusPattern(
        dent=dent,
        source=source,
        continuum=continuum,
        center=origin,
        spacing=spacing,
        response_coefficient=response_coefficient,
        source_strength=source_strength,
    )
