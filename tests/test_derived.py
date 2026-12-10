"""Tests for the scoped Lean-verified V3.7 sector readouts."""

from __future__ import annotations

import math

import numpy as np
import pytest

import lfm


def test_dirac_clifford_relations() -> None:
    identity = np.eye(4, dtype=np.complex128)
    np.testing.assert_allclose(lfm.DIRAC_BETA @ lfm.DIRAC_BETA, identity)
    for axis, alpha in enumerate(lfm.DIRAC_ALPHA):
        np.testing.assert_allclose(alpha @ alpha, identity)
        np.testing.assert_allclose(alpha @ lfm.DIRAC_BETA + lfm.DIRAC_BETA @ alpha, 0.0)
        for other in range(axis):
            beta = lfm.DIRAC_ALPHA[other]
            np.testing.assert_allclose(alpha @ beta + beta @ alpha, 0.0)


def test_free_dirac_hamiltonian_squares_to_kg_symbol() -> None:
    momentum = np.array([0.2, -0.4, 0.1])
    hamiltonian = lfm.free_dirac_hamiltonian(momentum)
    expected = lfm.klein_gordon_omega_squared(momentum) * np.eye(4)
    np.testing.assert_allclose(hamiltonian @ hamiltonian, expected, atol=1.0e-13)
    np.testing.assert_allclose(hamiltonian, hamiltonian.conj().T)


def test_dirac_residual_for_spatially_uniform_positive_rest_mode() -> None:
    spinor = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.complex128)
    spinor_t = -1j * 19.0 * spinor
    gradient = np.zeros((3, 4), dtype=np.complex128)
    np.testing.assert_allclose(lfm.free_dirac_residual(spinor_t, gradient, spinor), 0.0)


def test_source_free_maxwell_residual() -> None:
    curl_e = np.array([1.0, 2.0, -3.0])
    curl_b = np.array([-0.5, 0.25, 1.5])
    result = lfm.source_free_maxwell_residual(
        e_t=12.0 * curl_b,
        b_t=-curl_e,
        curl_e=curl_e,
        curl_b=curl_b,
        divergence_e=0.0,
        divergence_b=0.0,
    )
    np.testing.assert_allclose(result.faraday, 0.0)
    np.testing.assert_allclose(result.ampere, 0.0)
    assert result.divergence_e == 0.0
    assert result.divergence_b == 0.0


def test_weak_clock_poisson_and_green_helpers() -> None:
    response = 7.5
    density = np.array([1.0, 2.0])
    laplacian_phi = density / (12.0 * response)
    np.testing.assert_allclose(
        lfm.weak_clock_poisson_residual(laplacian_phi, density, response_coefficient=response),
        0.0,
    )
    radii = np.array([1.0, 2.0, 4.0])
    kernel = lfm.weak_clock_green_kernel(radii, response_coefficient=response)
    np.testing.assert_allclose(kernel * radii, 1.0 / (4.0 * math.pi * 12.0 * response))


@pytest.mark.parametrize("value", [0.0, -1.0, math.inf, math.nan])
def test_weak_clock_requires_valid_response_coefficient(value: float) -> None:
    with pytest.raises(ValueError, match="response_coefficient"):
        lfm.weak_clock_green_kernel(1.0, response_coefficient=value)
