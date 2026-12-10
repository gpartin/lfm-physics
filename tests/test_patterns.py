"""Construction, measurement, and observer tests for supported sectors."""

from __future__ import annotations

import numpy as np
import pytest

import lfm


def test_exact_maxwell_wave_is_native_and_measured_from_fields() -> None:
    pattern = lfm.maxwell_light_wave(8, mode_number=2, handedness="right")
    report = lfm.measure_pattern(pattern)
    assert report.applicable
    assert report.matches_selected_sector
    assert report.faraday.maximum < 1.0e-10
    assert report.ampere.maximum < 1.0e-10
    assert report.chi_density_defect_rms < 1.0e-12


def test_maxwell_measurement_rejects_vacuum_and_perturbation() -> None:
    vacuum = lfm.vacuum_pattern(8, dt=1.0 / 19.0)
    assert not lfm.measure_maxwell(vacuum.state(), vacuum.dt).applicable

    pattern = lfm.maxwell_light_wave(8, mode_number=2)
    state = pattern.state()
    state.chi[0, 0, 0, 0] += 0.1
    report = lfm.measure_maxwell(state, pattern.dt)
    assert report.applicable
    assert not report.matches_selected_sector


def test_simulation_loads_pattern_runs_and_samples_observer() -> None:
    pattern = lfm.maxwell_light_wave(8, mode_number=2)
    sim = lfm.Simulation(
        lfm.SimulationConfig(grid_size=pattern.shape, dt=pattern.dt, backend="cpu")
    )
    sim.load_pattern(pattern)
    result = sim.run(
        4,
        observers={"maxwell": lfm.maxwell_observer()},
        sample_every=2,
        sample_initial=True,
    )
    assert result.initial_step == 0
    assert result.final_step == 4
    assert [sample.step for sample in result.samples] == [0, 2, 4]
    assert all(sample.values["maxwell"].matches_selected_sector for sample in result.samples)


def test_transverse_kg_constructor_and_measurement() -> None:
    pattern = lfm.klein_gordon_mode(12, (1, 0, 0), amplitude=1.0e-6, dt=0.002)
    report = lfm.measure_klein_gordon(pattern.state(), pattern.dt, tolerance=1.0e-8)
    assert report.applicable
    assert report.matches_selected_tangent
    assert report.dominant_mode == (1, 0, 0)
    assert abs(report.phase_error) < 1.0e-12


def test_schrodinger_constructor_measures_slow_envelope() -> None:
    pattern = lfm.schrodinger_envelope_mode(32, (1, 0, 0), amplitude=1.0e-6, dt=0.001)
    report = lfm.measure_schrodinger(pattern.state(), pattern.dt, tolerance=0.06)
    assert report.applicable
    assert report.low_momentum
    assert report.matches_slow_envelope


def test_dirac_readout_constructor_and_measurement() -> None:
    pattern = lfm.dirac_plane_wave(8, (1, 0, 0), spin=1, frequency_sign=1)
    report = lfm.measure_dirac_pattern(pattern)
    assert report.applicable
    assert report.matches_free_dirac
    assert report.residual.relative_rms < 1.0e-12


def test_inverse_radius_pattern_solves_discrete_c19_poisson() -> None:
    pattern = lfm.inverse_radius_pattern(32, response_coefficient=2.5)
    report = lfm.measure_inverse_radius(pattern, coefficient_tolerance=0.35)
    assert report.applicable
    assert report.matches_discrete_poisson
    assert report.poisson_residual.relative_rms < 1.0e-11
    assert report.matches_inverse_radius


def test_exact_pattern_cannot_be_added_but_tangent_can() -> None:
    config = lfm.SimulationConfig(grid_size=8, dt=1.0 / 19.0, backend="cpu")
    sim = lfm.Simulation(config)
    with pytest.raises(ValueError, match="cannot be additively"):
        sim.place(lfm.maxwell_light_wave(8), mode="add")

    tangent = lfm.klein_gordon_mode(8, (1, 0, 0), amplitude=1.0e-7, dt=config.dt)
    sim.place(tangent, mode="add")
    psi, chi = sim.fields()
    assert np.max(np.abs(psi)) > 0.0
    np.testing.assert_allclose(chi[0], lfm.CHI0)


def test_pattern_dt_must_match_simulation() -> None:
    sim = lfm.Simulation(lfm.SimulationConfig(grid_size=8, dt=0.005, backend="cpu"))
    with pytest.raises(ValueError, match="pattern dt"):
        sim.load_pattern(lfm.maxwell_light_wave(8))


def test_generic_measurement_dispatches_every_constructor() -> None:
    patterns = (
        lfm.klein_gordon_mode(12, (1, 0, 0), amplitude=1.0e-6),
        lfm.schrodinger_envelope_mode(32, (1, 0, 0), amplitude=1.0e-6, dt=0.001),
        lfm.dirac_plane_wave(8, (1, 0, 0)),
        lfm.inverse_radius_pattern(32, response_coefficient=2.5),
    )
    reports = tuple(lfm.measure_pattern(pattern) for pattern in patterns)
    assert reports[0].matches_selected_tangent
    assert reports[1].matches_slow_envelope
    assert reports[2].matches_free_dirac
    assert reports[3].matches_discrete_poisson
