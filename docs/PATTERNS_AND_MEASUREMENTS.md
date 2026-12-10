# Canonical patterns and measurements

Version 3.1 introduced the executable canonical-equation and pattern library.
Version 3.2 binds those measurements to explicit derivation contracts and
adversarial controls. Formal proof remains outside this package. The package
constructs states supported by the pinned derivations, evolves them with the
same V3.7 action, and measures registered equation residuals.

## Complete native state

A native `LatticePattern` includes current and previous committed layers for
both complex three-component fields. This is necessary because a static
picture does not determine a second-order dynamical state.

```python
import lfm

wave = lfm.maxwell_light_wave(32, mode_number=8, handedness="right")
sim = lfm.Simulation(
    lfm.SimulationConfig(grid_size=wave.shape, dt=wave.dt, backend="cpu")
)
sim.load_pattern(wave)
```

## Exact native Maxwell carrier

`maxwell_light_wave` implements the proved axial circular carrier. `Psi` is
zero. Two transverse components of `chi` rotate with lattice position and
time while the third component keeps `|chi|=19`. The phase advance is selected
from the exact centered-time dispersion.

`measure_maxwell` accepts only native committed layers. It forecasts the next
two layers with the canonical equations, constructs the proved staggered
electric and magnetic readouts from native differences, and returns Gauss,
Faraday, and Ampere residuals. Vacuum is reported as inapplicable rather than
as a zero-field Maxwell-wave success.

```python
report = lfm.measure_maxwell(wave.state(), wave.dt)
assert report.matches_selected_sector
```

This is the selected axial circular source-free sector. It is not arbitrary
sourced Maxwell electromagnetism.

## Klein-Gordon and Schrodinger

`klein_gordon_mode` prepares the selected transverse `Psi` tangent around the
uniform `chi=(19,0,0)` vacuum. It is exact for the linearized recurrence; a
finite amplitude remains approximate for the nonlinear action.

`schrodinger_envelope_mode` prepares the same positive-frequency carrier in
the low-momentum regime. Its measurement compares the rest-phase-removed
frequency with the proved `6/19` envelope coefficient.

## Dirac readout

`dirac_plane_wave` and `measure_dirac` operate in the proved free
four-component readout space. A `DiracPlaneWave` is deliberately not loadable
as a native lattice pattern and is not described as a nonlinear localized
electron.

## Inverse-radius C19 Green response

`inverse_radius_pattern` solves the exact finite-periodic, mean-zero C19
Poisson problem. A periodic lattice requires a uniform neutralizing
background; it cannot contain an uncompensated net Poisson source.

```python
green = lfm.inverse_radius_pattern(64, response_coefficient=2.5)
report = lfm.measure_inverse_radius(green)
print(report.matches_discrete_poisson)
print(report.fitted_inverse_radius_coefficient)
```

The report separately grades the exact discrete Poisson residual and the
large-distance continuum `1/r` coefficient. This is the proved weak clock
dent/Green readout, not a derived Newtonian force. A `1/r^2` force requires a
separate native motion-coupling result.

## Run observers

Observers measure committed states without changing their evolution:

```python
result = sim.run(
    100,
    sample_every=10,
    sample_initial=True,
    observers={"maxwell": lfm.maxwell_observer()},
)

for sample in result.samples:
    print(sample.step, sample.values["maxwell"].matches_selected_sector)
```

Observers never project, normalize, repair, or otherwise alter a state.
