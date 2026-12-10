# lfm-physics

[![Tests](https://github.com/gpartin/lfm-physics/actions/workflows/test.yml/badge.svg)](https://github.com/gpartin/lfm-physics/actions/workflows/test.yml)
[![PyPI](https://img.shields.io/pypi/v/lfm-physics)](https://pypi.org/project/lfm-physics/)
[![Python 3.10 | 3.11 | 3.12](https://img.shields.io/pypi/pyversions/lfm-physics)](https://pypi.org/project/lfm-physics/)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

`lfm-physics` is a focused numerical implementation of the LeanEinstein V3.7
research action. Every lattice site stores two native complex three-component
fields,

```text
Psi_i(t), chi_i(t) in C^3.
```

The package contains only this current action, its reciprocal governing
equations, the synchronous centered update, canonical pattern constructors,
and equation measurements supported by the current Lean and Paper 45
derivations. It contains no scalar-chi engine, historical GOV API, particle
catalog, fitted force, or compatibility layer.

This is a mathematical research library. Its scoped continuum results do not
by themselves establish a localized electron, interacting charge, universal
Maxwell theory, Einstein gravity, Navier-Stokes, SI calibration, or a model of
nature.

## Install

```bash
pip install lfm-physics
```

Optional CuPy execution:

```bash
pip install "lfm-physics[gpu-cuda12x]"
```

## Native V3.7 simulation

```python
import lfm

sim = lfm.V37Simulation(
    lfm.V37Config(grid_size=16, dt=0.005, backend="auto")
)
sim.run(100)
psi, chi = sim.fields()
print(psi.shape, chi.shape)
print(sim.energy())
```

The empty periodic vacuum is `Psi = 0`, `chi = (19, 0, 0)`. Both fields have
shape `(3, nx, ny, nz)` and a complex dtype.

## Construct, measure, and run a light wave

```python
import lfm

wave = lfm.maxwell_light_wave(
    32,
    mode_number=8,
    handedness="right",
)

initial = lfm.measure_maxwell(wave.state(), wave.dt)
print(initial.matches_selected_sector)

sim = lfm.Simulation(
    lfm.SimulationConfig(grid_size=wave.shape, dt=wave.dt, backend="cpu")
)
sim.load_pattern(wave)
result = sim.run(
    100,
    sample_every=10,
    sample_initial=True,
    observers={"maxwell": lfm.maxwell_observer()},
)
```

The constructor supplies both committed layers and uses the exact finite
lattice dispersion. The analyzer derives its `E` and `B` readouts from native
`chi` differences and measures the selected axial circular source-free
Maxwell sector. It does not accept caller-supplied `E` or `B` arrays.

## Other pattern APIs

```python
kg = lfm.klein_gordon_mode(32, (1, 0, 0))
kg_report = lfm.measure_klein_gordon(kg.state(), kg.dt)

sch = lfm.schrodinger_envelope_mode(32, (1, 0, 0))
sch_report = lfm.measure_schrodinger(sch.state(), sch.dt)

dirac = lfm.dirac_plane_wave(16, (1, 0, 0))
dirac_report = lfm.measure_dirac_pattern(dirac)

green = lfm.inverse_radius_pattern(64, response_coefficient=2.5)
green_report = lfm.measure_inverse_radius(green)
```

The inverse-radius constructor is the finite-periodic C19 Green readout. It
separately reports the exact discrete Poisson residual and the continuum
`1/r` coefficient. It is a weak clock-dent result, not a derived `1/r^2`
force law. See
[`docs/PATTERNS_AND_MEASUREMENTS.md`](docs/PATTERNS_AND_MEASUREMENTS.md).

## Native action

Define

```text
rhoPsi_i = Psi_i^dagger Psi_i
rhoChi_i = chi_i^dagger chi_i
W_i      = chi_i cross Psi_i
```

with `chi0 = 19`, `B = 1`, and `kappa = 19`. C19 has six face neighbors of
weight 2 and twelve edge neighbors of weight 1. The action sums all 18
directed neighbors at every site.

```text
L = T - U

T = (1/2) sum_i ||d_t Psi_i||^2
  + (1/2) sum_i ||d_t chi_i||^2

U_local = sum_i [
    (rhoChi_i - chi0^2)^6 / (4 chi0^8)
    + (1/2) rhoChi_i rhoPsi_i
    + (1/4) rhoPsi_i^2
]

U_area = sum_i sum_n [
    w_n ||W_(i+n) - W_i||^2 / (2 chi0^2)
]

U_chi_spring = sum_i sum_n [
    (w_n/2) ||chi_(i+n) - chi_i||^2
]

U = U_local + U_area + U_chi_spring
H = T + U
```

## Native governing equations

Define

```text
S_i = rhoPsi_i + rhoChi_i
G_i = sum_n w_n (W_i - W_(i+n))
H_i = sum_n w_n (chi_i - chi_(i+n))
```

Then

```text
Equation 1:
d_t^2 Psi_i =
    -S_i Psi_i
    -(2/chi0^2) [G_i cross conjugate(chi_i)]

Equation 2:
d_t^2 chi_i =
    -[rhoPsi_i + 3(rhoChi_i - chi0^2)^5/chi0^8] chi_i
    -(2/chi0^2) [conjugate(Psi_i) cross G_i]
    -2 H_i
```

The centered update is synchronous:

```text
q_i^(m+1) = 2 q_i^m - q_i^(m-1) + dt^2 a_i(q^m),
q = (Psi, chi).
```

## Supported equation hierarchy

The API exposes every currently supported equation with a machine-readable
status in `lfm.ALL_EQUATIONS`.

| Equation | Status | Scope |
|---|---|---|
| Exact centered C19 dispersion | Lean-verified | Selected transverse linearized branch |
| Free Klein-Gordon | Lean-verified | Normalized long-wave readout |
| Free Schrodinger | Lean-verified | Positive-frequency slow envelope |
| Madelung continuity and quantum Hamilton-Jacobi/Euler | Derived consequence | Exact rewrite away from zeros |
| Hamilton-Jacobi and free Newtonian characteristics | Derived consequence | Controlled semiclassical family; no force |
| Free Liouville and moment hierarchy | Derived consequence | Collisionless transport |
| Pressureless Euler | Conditional closure | Monokinetic single stream only |
| Free Dirac | Lean-verified | Linearized uniform-vacuum transverse sector |
| Source-free Maxwell | Lean-verified | Approved four-face circular wave along one axis |
| Weak clock Poisson law | Lean-verified | Selected rotating populated weak-source family |
| Sourced Newtonian force, Einstein, Navier-Stokes | Open | Required dynamics are not derived |

The exact formulas, assumptions, and evidence boundaries are in
[`docs/DERIVED_AND_LIMIT_EQUATIONS.md`](docs/DERIVED_AND_LIMIT_EQUATIONS.md).

```python
import lfm

print(lfm.klein_gordon_omega_squared([0.1, 0.0, 0.0]))
print(lfm.schrodinger_frequency([0.1, 0.0, 0.0]))

for equation in lfm.ALL_EQUATIONS:
    print(equation.identifier, equation.status, equation.equation)
```

## Development

```bash
git clone https://github.com/gpartin/lfm-physics.git
cd lfm-physics
python -m pip install -e ".[dev]"
python -m pytest
ruff check lfm tests
ruff format --check lfm tests
mypy lfm --ignore-missing-imports --no-error-summary
```

Source commits and SHA-256 receipts are packaged in
[`lfm/v37/authority.json`](lfm/v37/authority.json) and
[`lfm/equation_authority.json`](lfm/equation_authority.json).

## License and citation

MIT License. See [LICENSE](LICENSE) and [CITATION.cff](CITATION.cff).
