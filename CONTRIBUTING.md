# Contributing to lfm-physics

## Development setup

```bash
git clone https://github.com/gpartin/lfm-physics.git
cd lfm-physics
python -m pip install -e ".[dev]"
pre-commit install
```

For optional CuPy execution, install the wheel matching the local runtime:

```bash
python -m pip install -e ".[dev,gpu-cuda12x]"
```

Run the local gate before opening a pull request:

```bash
python -m pytest
ruff check lfm tests
ruff format --check lfm tests
mypy lfm --ignore-missing-imports --no-error-summary
```

## Framework rules

- The native framework is exactly the complex-C3 V3.7 action documented in
  `README.md` and pinned by `lfm/v37/authority.json`.
- Both field forces must remain reciprocal variations of the same action.
- Do not add scalar-chi compatibility code, fitted particle catalogs,
  external force laws, held backgrounds, projections, or post-step fixes.
- Derived equations need an `EquationRecord` with an evidence status, scope,
  source, and a numerical contract test where applicable.
- A selected branch or prepared state must not be documented as a universal
  nonlinear result.
- Python source must remain ASCII-only.

## Pull requests

1. Create a branch.
2. Add or update tests.
3. Run the full local gate.
4. Explain the mathematical source and claim boundary.
5. Open a pull request against `main`.
