"""Contract tests for the LeanEinstein V3.7 package API."""

from __future__ import annotations

import numpy as np
import pytest

from lfm.v37 import (
    C19_DIRECTIONS,
    C19_WEIGHTS,
    CHI0,
    KAPPA,
    B,
    V37Config,
    V37Simulation,
    V37State,
    accelerations,
    centered_step,
    composites,
    lagrangian,
    potential_energy,
)


def _vacuum(n: int = 3) -> tuple[np.ndarray, np.ndarray]:
    shape = (3, n, n, n)
    psi = np.zeros(shape, dtype=np.complex128)
    chi = np.zeros(shape, dtype=np.complex128)
    chi[0] = CHI0
    return psi, chi


def test_v37_constants_and_c19_geometry() -> None:
    assert CHI0 == 19.0
    assert B == 1.0
    assert KAPPA == 19.0
    assert len(C19_DIRECTIONS) == 18
    assert C19_WEIGHTS.count(2.0) == 6
    assert C19_WEIGHTS.count(1.0) == 12
    assert sum(C19_WEIGHTS) == 24.0
    assert set(C19_DIRECTIONS) == {tuple(-x for x in d) for d in C19_DIRECTIONS}


def test_uniform_vacuum_is_stationary_and_has_zero_potential() -> None:
    psi, chi = _vacuum()
    accel = accelerations(psi, chi)
    potential = potential_energy(psi, chi)
    np.testing.assert_array_equal(accel.psi, 0.0)
    np.testing.assert_array_equal(accel.chi, 0.0)
    assert float(potential.local) == 0.0
    assert float(potential.area) == 0.0
    assert float(potential.chi_spring) == 0.0
    assert float(lagrangian(psi, chi, psi, chi * 0.0)) == 0.0


def test_c19_reductions_vanish_on_uniform_fields() -> None:
    rng = np.random.default_rng(1209)
    psi_site = rng.normal(size=3) + 1j * rng.normal(size=3)
    chi_site = rng.normal(size=3) + 1j * rng.normal(size=3)
    psi = np.broadcast_to(psi_site[:, None, None, None], (3, 3, 3, 3)).copy()
    chi = np.broadcast_to(chi_site[:, None, None, None], (3, 3, 3, 3)).copy()
    result = composites(psi, chi)
    np.testing.assert_allclose(result.g, 0.0, atol=1e-14)
    np.testing.assert_allclose(result.h, 0.0, atol=1e-14)


@pytest.mark.parametrize("seed", [17, 29])
def test_accelerations_are_negative_real_coordinate_gradient(seed: int) -> None:
    """Independent directional finite difference checks every action term."""
    rng = np.random.default_rng(seed)
    shape = (3, 2, 2, 2)
    psi = 0.07 * (rng.normal(size=shape) + 1j * rng.normal(size=shape))
    chi = np.zeros(shape, dtype=np.complex128)
    chi[0] = CHI0
    chi += 0.03 * (rng.normal(size=shape) + 1j * rng.normal(size=shape))
    dpsi = rng.normal(size=shape) + 1j * rng.normal(size=shape)
    dchi = rng.normal(size=shape) + 1j * rng.normal(size=shape)
    accel = accelerations(psi, chi)

    eps = 2.0e-7
    plus = potential_energy(psi + eps * dpsi, chi + eps * dchi).total
    minus = potential_energy(psi - eps * dpsi, chi - eps * dchi).total
    finite_difference = float((plus - minus) / (2.0 * eps))
    force_contraction = -float(np.real(np.vdot(accel.psi, dpsi) + np.vdot(accel.chi, dchi)))
    np.testing.assert_allclose(finite_difference, force_contraction, rtol=3e-7, atol=2e-5)


def test_centered_step_is_synchronous_and_does_not_mutate_input() -> None:
    psi, chi = _vacuum()
    psi[1, 1, 1, 1] = 0.05 + 0.02j
    state = V37State(psi=psi, psi_prev=psi.copy(), chi=chi, chi_prev=chi.copy())
    psi_before = state.psi.copy()
    chi_before = state.chi.copy()
    expected = accelerations(psi_before, chi_before)
    dt = 0.001
    result = centered_step(state, dt)
    np.testing.assert_array_equal(state.psi, psi_before)
    np.testing.assert_array_equal(state.chi, chi_before)
    np.testing.assert_allclose(result.psi, psi_before + dt**2 * expected.psi)
    np.testing.assert_allclose(result.chi, chi_before + dt**2 * expected.chi)
    np.testing.assert_array_equal(result.psi_prev, psi_before)
    np.testing.assert_array_equal(result.chi_prev, chi_before)


def test_centered_update_is_exactly_reversible_as_a_two_layer_map() -> None:
    rng = np.random.default_rng(51)
    psi, chi = _vacuum()
    psi += 1.0e-3 * (rng.normal(size=psi.shape) + 1j * rng.normal(size=psi.shape))
    chi += 1.0e-3 * (rng.normal(size=chi.shape) + 1j * rng.normal(size=chi.shape))
    psi_prev = psi + 2.0e-4 * (rng.normal(size=psi.shape) + 1j * rng.normal(size=psi.shape))
    chi_prev = chi + 2.0e-4 * (rng.normal(size=chi.shape) + 1j * rng.normal(size=chi.shape))
    initial = V37State(psi=psi, psi_prev=psi_prev, chi=chi, chi_prev=chi_prev)
    forward = centered_step(initial, 0.001)
    reversed_layers = V37State(
        psi=forward.psi_prev,
        psi_prev=forward.psi,
        chi=forward.chi_prev,
        chi_prev=forward.chi,
    )
    backward = centered_step(reversed_layers, 0.001)
    np.testing.assert_allclose(backward.psi, psi_prev, rtol=0.0, atol=2e-16)
    np.testing.assert_allclose(backward.chi, chi_prev, rtol=0.0, atol=2e-16)


def test_simulation_uses_complex_c3_fields_and_runs() -> None:
    sim = V37Simulation(V37Config(grid_size=3, dt=0.001, backend="cpu"))
    psi, chi = sim.fields()
    assert psi.shape == (3, 3, 3, 3)
    assert chi.shape == (3, 3, 3, 3)
    assert np.issubdtype(psi.dtype, np.complexfloating)
    assert sim.backend_name == "numpy"
    sim.run(2)
    assert sim.state.step == 2
    assert sim.energy() == 0.0


def test_invalid_scalar_fields_are_rejected() -> None:
    scalar = np.zeros((3, 3, 3), dtype=np.complex128)
    with pytest.raises(ValueError, match="shape"):
        accelerations(scalar, scalar)


def test_canonical_config_rejects_parameter_drift() -> None:
    with pytest.raises(ValueError, match="fixes chi0"):
        V37Config(chi0=18.0)


@pytest.mark.gpu
def test_gpu_matches_cpu_when_available() -> None:
    cp = pytest.importorskip("cupy")
    try:
        if cp.cuda.runtime.getDeviceCount() < 1:
            pytest.skip("no CUDA device")
    except cp.cuda.runtime.CUDARuntimeError:
        pytest.skip("CUDA runtime unavailable")

    rng = np.random.default_rng(44)
    shape = (3, 3, 3, 3)
    psi = 0.01 * (rng.normal(size=shape) + 1j * rng.normal(size=shape))
    chi = np.zeros(shape, dtype=np.complex128)
    chi[0] = CHI0
    chi += 0.01 * (rng.normal(size=shape) + 1j * rng.normal(size=shape))
    cpu = accelerations(psi, chi)
    gpu = accelerations(cp.asarray(psi), cp.asarray(chi))
    np.testing.assert_allclose(cp.asnumpy(gpu.psi), cpu.psi, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(cp.asnumpy(gpu.chi), cpu.chi, rtol=1e-12, atol=1e-12)
