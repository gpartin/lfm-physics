# V3.7 quick-start guide

Version 2.0's current research API implements the finite periodic
LeanEinstein V3.7 action. Each site stores `Psi` and `chi` as complex
three-component fields. Arrays therefore have shape `(3, nx, ny, nz)`.

## Minimal vacuum run

```python
import lfm

config = lfm.V37Config(grid_size=16, dt=0.005, backend="auto")
sim = lfm.V37Simulation(config)
sim.run(100)

psi, chi = sim.fields()
print(psi.shape, chi.shape)
print(sim.backend_name, sim.energy())
```

The initial state is the uniform periodic vacuum `Psi = 0` and
`chi = (19, 0, 0)`. It is stationary under the V3.7 equations.

## Prepare a perturbation

```python
import numpy as np
import lfm
from lfm.v37 import CHI0

n = 8
shape = (3, n, n, n)
psi = np.zeros(shape, dtype=np.complex128)
chi = np.zeros(shape, dtype=np.complex128)
chi[0] = CHI0

mid = n // 2
psi[1, mid, mid, mid] = 1.0e-3j

sim = lfm.V37Simulation(lfm.V37Config(grid_size=n, dt=0.001))
sim.set_fields(psi, chi)
sim.run(10)
```

`set_fields` also accepts `psi_velocity` and `chi_velocity`. It prepares the
previous committed layer with the local acceleration correction appropriate
to the centered update.

## Inspect the action directly

```python
from lfm.v37 import accelerations, composites, potential_energy

c = composites(psi, chi)
a = accelerations(psi, chi)
u = potential_energy(psi, chi)

print(u.local)
print(u.area)
print(u.chi_spring)
print(u.total)
```

The action and full equations are listed in the project README. The source
identity and hashes are in `lfm/v37/authority.json`.

## Historical package 1.x API

For reproduction only:

```python
from lfm.legacy import Simulation, SimulationConfig
```

The legacy engine stores scalar chi and does not implement V3.7. Do not mix
legacy results with V3.7 evidence.
