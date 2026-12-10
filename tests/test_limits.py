"""Tests for the supported V3.7 continuum-limit equation API."""

from __future__ import annotations

import math

import numpy as np
import pytest

import lfm


def test_equation_registry_has_no_unscoped_claims() -> None:
    assert len(lfm.LIMIT_EQUATIONS) == 11
    assert len(lfm.DERIVED_EQUATIONS) == 6
    assert len(lfm.ALL_EQUATIONS) == 17
    assert {record.status for record in lfm.ALL_EQUATIONS} == {
        "lean-verified",
        "derived-consequence",
        "conditional-closure",
        "open",
    }
    open_ids = {
        record.identifier for record in lfm.equations_with_status(lfm.ALL_EQUATIONS, "open")
    }
    assert open_ids == {
        "OPEN-V37-NEWTON-FORCE",
        "OPEN-V37-EINSTEIN",
        "OPEN-V37-NAVIER-STOKES",
    }


@pytest.mark.parametrize("axis", range(3))
def test_c19_symbol_has_isotropic_long_wave_coefficient(axis: int) -> None:
    errors = []
    for h in (1.0e-2, 5.0e-3, 2.5e-3):
        momentum = np.zeros(3)
        momentum[axis] = h
        errors.append(abs(lfm.c19_spatial_symbol(momentum) / h**2 - 12.0))
    assert errors[1] < errors[0]
    assert errors[2] < errors[1]
    assert errors[2] < 1.0e-4


def test_exact_centered_dispersion_identity() -> None:
    momentum = np.array([0.12, -0.07, 0.04])
    dt = 0.01
    omega = lfm.centered_mode_frequency(momentum, dt)
    left = 2.0 * (1.0 - math.cos(omega * dt))
    right = dt**2 * (361.0 + lfm.c19_spatial_symbol(momentum))
    assert left == pytest.approx(right, rel=2.0e-13, abs=2.0e-15)
    assert lfm.centered_mode_frequency(momentum, dt, branch=-1) == -omega


def test_centered_dispersion_rejects_unstable_band() -> None:
    with pytest.raises(ValueError, match="stable principal"):
        lfm.centered_mode_frequency([0.0, 0.0, 0.0], 1.0)


def test_kg_and_schrodinger_coefficients() -> None:
    momentum = np.array([0.2, -0.3, 0.4])
    k2 = float(momentum @ momentum)
    assert lfm.C19_SPEED_SQUARED == 12.0
    assert lfm.KG_MASS == 19.0
    assert lfm.klein_gordon_omega_squared(momentum) == pytest.approx(361.0 + 12.0 * k2)
    assert pytest.approx(6.0 / 19.0) == lfm.SCHRODINGER_COEFFICIENT
    assert pytest.approx(19.0 / 12.0) == lfm.EFFECTIVE_MASS
    assert lfm.schrodinger_frequency(momentum) == pytest.approx((6.0 / 19.0) * k2)


def test_schrodinger_remainder_obeys_lean_bound() -> None:
    for scale in (0.01, 0.05, 0.1, 0.2):
        momentum = scale * np.array([1.0, -0.5, 0.25])
        remainder = lfm.schrodinger_remainder(momentum)
        bound = lfm.schrodinger_remainder_bound(momentum)
        assert remainder <= 0.0
        assert abs(remainder) <= bound * (1.0 + 1.0e-10)


def test_madelung_and_classical_coefficients() -> None:
    gradient = np.array([1.0, 2.0, -3.0])
    np.testing.assert_allclose(lfm.madelung_velocity(gradient), (12.0 / 19.0) * gradient)
    np.testing.assert_allclose(
        lfm.quantum_euler_rhs(gradient, epsilon=0.5),
        (72.0 / 361.0) * 0.25 * gradient,
    )
    assert lfm.classical_hamiltonian(gradient) == pytest.approx(
        (6.0 / 19.0) * float(gradient @ gradient)
    )
    np.testing.assert_allclose(lfm.characteristic_velocity(gradient), (12.0 / 19.0) * gradient)


def test_liouville_residual_contracts_transport_velocity() -> None:
    momentum = np.array([1.0, -2.0, 0.5])
    gradient = np.arange(24.0).reshape(3, 2, 4)
    expected = np.tensordot((12.0 / 19.0) * momentum, gradient, axes=(0, 0))
    np.testing.assert_allclose(lfm.liouville_residual(0.0, gradient, momentum), expected)
