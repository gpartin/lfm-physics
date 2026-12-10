# Testing a derivation

`lfm-physics` separates four things that are easy to conflate:

1. the native V3.7 fields and update;
2. a derived readout;
3. an equation residual evaluated on that readout; and
4. the evidence status and scope of the claim.

The package registry contains all 17 published equation records. Fourteen are
executable; the three open targets (sourced Newton force, Einstein closure and
Navier–Stokes) deliberately raise `NotImplementedError`.

```python
import lfm

registry = lfm.default_registry()
for identifier, entry in registry.entries.items():
    print(identifier, entry.spec.evidence_kind, entry.spec.executable)
```

Native pattern evaluators accept the package pattern object or `(state, dt)`.
Derived consequence evaluators accept an independently assembled mapping with
`residual` and `reference`. The evaluator does not construct either side.

```python
report = registry.evaluate(
    "LIM-V37-CONT",
    {"residual": [0.0, 0.0], "reference": [1.0, 1.0]},
).report
assert report.matches_equation
```

## Falsification controls

Every claim needs at least one positive recovery and one negative rejection.
`lfm.run_falsification` enforces that structure. The bundled five-sector red
team is available as `lfm.run_builtin_red_team()`.

## Refinement

`lfm.run_refinement` freezes a declared sequence of at least three decreasing
levels, records every residual, estimates pairwise convergence order and fails
if applicability, matching, monotonicity, order or the finest tolerance fails.
Grid spacing, timestep, amplitude and domain are separate axes. A passing
single-axis study is never represented as a complete continuum limit.

## Claim boundary

A small residual means only that the supplied state/readout satisfies the
registered equation within the declared tolerance. It does not prove that the
state forms spontaneously, is stable indefinitely, is unique, or represents a
physical particle. Analytic-reference and derived-readout evidence are never
reported as native-dynamics emergence.
