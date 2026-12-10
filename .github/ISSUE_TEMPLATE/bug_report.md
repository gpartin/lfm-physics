---
name: Bug Report
about: Report a bug in lfm-physics
title: "[BUG] "
labels: bug
assignees: ""
---

**Describe the bug**
A clear description of what the bug is.

**To Reproduce**
```python
import lfm

config = lfm.V37Config(grid_size=16, dt=0.005)
sim = lfm.V37Simulation(config)
# ... steps to reproduce
```

**Expected behavior**
What you expected to happen.

**Environment**
- OS: [e.g. Windows 11, Ubuntu 22.04]
- Python: [e.g. 3.12]
- lfm-physics version: [e.g. 3.0.0]
- GPU (if applicable): [e.g. RTX 4060]
- CuPy version (if applicable): [e.g. 13.0]

**Additional context**
Any other context — stack traces, screenshots, etc.
