"""Canonical periodic lattice operators used by pattern measurements.

The native action remains the authority.  These helpers expose the C19
operators and periodic spectral derivatives needed to measure its proved
continuum readouts; they do not add an evolution law.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from lfm.v37 import C19_DIRECTIONS, C19_WEIGHTS


def c19_neighbor_sum(field: Any) -> Any:
    """Return ``sum_n w_n [field(i+n)-field(i)]`` on periodic axes."""
    result = np.zeros_like(field)
    component_offset = field.ndim - 3
    for direction, weight in zip(C19_DIRECTIONS, C19_WEIGHTS, strict=True):
        neighbor = field
        for lattice_axis, offset in enumerate(direction, start=component_offset):
            if offset:
                neighbor = np.roll(neighbor, -offset, axis=lattice_axis)
        result += weight * (neighbor - field)
    return result


def c19_laplacian(field: Any, *, spacing: float = 1.0) -> Any:
    """Return the continuum-normalized periodic C19 Laplacian.

    The directed weighted neighbor sum has long-wave symbol ``-6 |k|^2``.
    Dividing by ``6*spacing**2`` therefore converges to the ordinary
    three-dimensional Laplacian.
    """
    if not np.isfinite(spacing) or spacing <= 0.0:
        raise ValueError("spacing must be finite and positive")
    return c19_neighbor_sum(np.asarray(field)) / (6.0 * spacing**2)


def negative_c19_laplacian(field: Any, *, spacing: float = 1.0) -> Any:
    """Return ``-Delta_C19`` with positive small-momentum symbol."""
    return -c19_laplacian(field, spacing=spacing)


def c19_tangent_force(field: Any, *, radius: float = 19.0) -> Any:
    """Selected transverse linearized force from the native action."""
    if not np.isfinite(radius) or radius <= 0.0:
        raise ValueError("radius must be finite and positive")
    return -(radius**2) * np.asarray(field) + 2.0 * c19_neighbor_sum(np.asarray(field))


def periodic_spectral_gradient(field: Any, *, spacing: float = 1.0) -> np.ndarray:
    """Return exact periodic Fourier derivatives along the last three axes."""
    value = np.asarray(field, dtype=np.complex128)
    if value.ndim < 3:
        raise ValueError("field needs at least three spatial axes")
    if not np.isfinite(spacing) or spacing <= 0.0:
        raise ValueError("spacing must be finite and positive")
    spatial_shape = value.shape[-3:]
    spectrum = np.fft.fftn(value, axes=(-3, -2, -1))
    derivatives = []
    for local_axis, size in enumerate(spatial_shape):
        wave = 2.0 * np.pi * np.fft.fftfreq(size, d=spacing)
        shape = [1] * value.ndim
        shape[value.ndim - 3 + local_axis] = size
        derivative_spectrum = 1j * wave.reshape(shape) * spectrum
        derivatives.append(np.fft.ifftn(derivative_spectrum, axes=(-3, -2, -1)))
    return np.stack(derivatives, axis=0)


def forward_difference(field: Any, axis: int, *, spacing: float = 1.0) -> Any:
    """Periodic forward difference along one of the three spatial axes."""
    if axis not in (0, 1, 2):
        raise ValueError("axis must be 0, 1, or 2")
    if not np.isfinite(spacing) or spacing <= 0.0:
        raise ValueError("spacing must be finite and positive")
    array = np.asarray(field)
    return (np.roll(array, -1, axis=array.ndim - 3 + axis) - array) / spacing


def backward_difference(field: Any, axis: int, *, spacing: float = 1.0) -> Any:
    """Periodic backward difference along one of the three spatial axes."""
    if axis not in (0, 1, 2):
        raise ValueError("axis must be 0, 1, or 2")
    if not np.isfinite(spacing) or spacing <= 0.0:
        raise ValueError("spacing must be finite and positive")
    array = np.asarray(field)
    return (array - np.roll(array, 1, axis=array.ndim - 3 + axis)) / spacing


def curl(field: Any, *, forward: bool, spacing: float = 1.0) -> np.ndarray:
    """Periodic staggered curl of a component-first three-vector field."""
    value = np.asarray(field)
    if value.ndim != 4 or value.shape[0] != 3:
        raise ValueError("field must have shape (3, nx, ny, nz)")
    difference = forward_difference if forward else backward_difference
    out = np.empty_like(value)
    out[0] = difference(value[2], 1, spacing=spacing) - difference(value[1], 2, spacing=spacing)
    out[1] = difference(value[0], 2, spacing=spacing) - difference(value[2], 0, spacing=spacing)
    out[2] = difference(value[1], 0, spacing=spacing) - difference(value[0], 1, spacing=spacing)
    return out


def divergence(field: Any, *, forward: bool, spacing: float = 1.0) -> Any:
    """Periodic staggered divergence of a component-first vector field."""
    value = np.asarray(field)
    if value.ndim != 4 or value.shape[0] != 3:
        raise ValueError("field must have shape (3, nx, ny, nz)")
    difference = forward_difference if forward else backward_difference
    return sum(difference(value[axis], axis, spacing=spacing) for axis in range(3))
