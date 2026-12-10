# Installation

## Requirements

- Python 3.10 or newer
- NumPy ≥ 1.24
- SciPy ≥ 1.10

## Install from PyPI

```bash
pip install lfm-physics
```

## Optional extras

**GPU acceleration** (requires a CUDA-capable GPU and CUDA 12):

```bash
pip install "lfm-physics[gpu]"
```

**Visualisation** (matplotlib):

```bash
pip install "lfm-physics[viz]"
```

**Everything**:

```bash
pip install "lfm-physics[all]"
```

**Documentation** (to build these docs locally):

```bash
pip install "lfm-physics[docs]"
```

## Install from source

```bash
git clone https://github.com/gpartin/lfm-physics.git
cd lfm-physics
pip install -e ".[all,dev]"
```

## Verify the install

```python
import lfm
print(lfm.__version__)
from lfm.v37 import CHI0, KAPPA, B
print(CHI0, KAPPA, B)  # 19.0, 19.0, 1.0
```

## Backend detection

`V37Simulation` can auto-detect optional CuPy execution:

- **GPU**: CuPy is used if it is installed and a CUDA device is present.
- **CPU**: NumPy is the fallback.

You can force a specific backend:

```python
sim = lfm.V37Simulation(lfm.V37Config(grid_size=16, backend="cpu"))
sim = lfm.V37Simulation(lfm.V37Config(grid_size=16, backend="gpu"))
sim = lfm.V37Simulation(lfm.V37Config(grid_size=16, backend="auto"))
```

CPU/GPU parity means the same finite V3.7 formulas are evaluated. Floating
point roundoff can still differ between devices.
