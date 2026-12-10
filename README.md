# lfm-physics

[![Tests](https://github.com/gpartin/lfm-physics/actions/workflows/test.yml/badge.svg)](https://github.com/gpartin/lfm-physics/actions/workflows/test.yml)
[![PyPI](https://img.shields.io/pypi/v/lfm-physics)](https://pypi.org/project/lfm-physics/)
[![Python 3.10 | 3.11 | 3.12](https://img.shields.io/pypi/pyversions/lfm-physics)](https://pypi.org/project/lfm-physics/)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

`lfm-physics` 2.0 implements the finite periodic **LeanEinstein V3.7**
research action. Each cubic-lattice site carries two native complex
three-component fields,

```text
Psi_i(t), chi_i(t) in C^3.
```

The package evaluates their reciprocal action, both governing accelerations,
and their synchronous centered two-layer update. The implementation is a
research tool, not evidence by itself for a physical electron, Maxwell theory,
gravity, the Standard Model, or a continuum description of nature.

The exact source authority is recorded in
[`lfm/v37/authority.json`](lfm/v37/authority.json). Package 1.x's scalar-chi
solver remains available for historical reproduction through `lfm.legacy`,
but it is not the V3.7 implementation.

## Install

```bash
pip install lfm-physics
```

Optional CUDA execution uses CuPy:

```bash
pip install "lfm-physics[gpu-cuda12x]"
```

## Quick start

```python
import lfm

sim = lfm.V37Simulation(
    lfm.V37Config(grid_size=16, dt=0.005, backend="auto")
)

# Empty periodic V3.7 vacuum: Psi = 0, chi = (19, 0, 0).
sim.run(100)
psi, chi = sim.fields()       # both have shape (3, 16, 16, 16)
print(sim.backend_name)
print(sim.energy())
```

To prepare a nonzero state and velocity, use `set_fields`. The previous layer
is constructed consistently for the centered update:

```python
import numpy as np
from lfm.v37 import CHI0

n = 8
shape = (3, n, n, n)
psi = np.zeros(shape, dtype=np.complex128)
chi = np.zeros(shape, dtype=np.complex128)
chi[0] = CHI0
psi[1, n // 2, n // 2, n // 2] = 1.0e-3j

sim = lfm.V37Simulation(lfm.V37Config(grid_size=n, dt=0.001))
sim.set_fields(psi, chi)
sim.run(10)
```

## V3.7 action

Define

```text
rhoPsi_i = Psi_i^dagger Psi_i
rhoChi_i = chi_i^dagger chi_i
W_i      = chi_i cross Psi_i
```

with `chi0 = 19`, `B = 1`, and `kappa = 19`. C19 contains six face
neighbors of weight 2 and twelve edge neighbors of weight 1. All 18 directed
neighbors occur at every site, so both orientations of each physical bond are
included.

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

The Python API uses the standard three-vector cross product, the Hodge dual
of Lean's `(01, 02, 12)` exterior-area coordinate order. This is a signed
permutation and therefore preserves every norm and difference in the action.

## Governing equations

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

The factors of two in the bond forces are tied to directed bond counting. An
undirected implementation needs the equivalent normalization rather than
copying these factors onto a differently counted energy.

The synchronous centered update is

```text
q_i^(m+1) = 2 q_i^m - q_i^(m-1) + dt^2 a_i(q^m),
q = (Psi, chi).
```

Both accelerations read the same committed current layer. The implementation
then constructs private next arrays and commits both fields together. It adds
no Laplacian replacement, damping, projection, clipping, held background,
source, particle track, or post-step correction.

## Direct action API

```python
from lfm.v37 import accelerations, composites, potential_energy

c = composites(psi, chi)
a = accelerations(psi, chi)
u = potential_energy(psi, chi)

print(c.rho_psi, c.rho_chi)
print(u.local, u.area, u.chi_spring, u.total)
print(a.psi.shape, a.chi.shape)
```

The test suite checks the compact accelerations against independent centered
finite differences of the full action in arbitrary real and imaginary field
directions.

## Historical package 1.x API

The former scalar-chi, Laplacian-based API and its examples are retained only
to reproduce old package results:

```python
from lfm.legacy import Simulation, SimulationConfig
```

Those classes do not implement V3.7. Existing source imports such as
`from lfm import Simulation` remain temporarily available for compatibility,
but new work should use `V37Simulation` and `V37Config`.

## Development

```bash
git clone https://github.com/gpartin/lfm-physics.git
cd lfm-physics
python -m pip install -e ".[dev]"
python -m pytest
ruff check .
ruff format --check .
```

The V3.7 migration contract and claim boundary are recorded in
[`docs/V3_7_MIGRATION_PREFLIGHT.md`](docs/V3_7_MIGRATION_PREFLIGHT.md).
The line-by-line source mapping and exterior-basis conversion are recorded in
[`docs/V3_7_SOURCE_AUDIT.md`](docs/V3_7_SOURCE_AUDIT.md).

## License and citation

MIT License. See [LICENSE](LICENSE) and [CITATION.cff](CITATION.cff).
