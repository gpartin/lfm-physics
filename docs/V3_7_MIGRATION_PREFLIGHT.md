# V3.7 release red-team preflight

## Requested finish line

Release a focused `lfm-physics` package whose complete public API implements
the LeanEinstein V3.7 finite periodic action, its two synchronous centered
field equations, and only the derived readouts supported by current evidence.

## Required pass gates

1. The native state is exactly `Psi, chi in C^3` at each cubic site, with
   current and previous committed layers for both fields.
2. The constants are `chi0 = 19`, `B = 1`, and `kappa = 19`.
3. The action contains exactly the V3.7 local, directed C19 area, and directed
   C19 chi-spring energies.
4. The numerical accelerations agree with independent finite differences of
   the action in real and imaginary directions.
5. Every update reads one committed current layer, writes private next arrays,
   and commits Psi and chi together.
6. Periodic C19 geometry has six face neighbors of weight 2 and twelve edge
   neighbors of weight 1, including both directed orientations.
7. CPU tests pass. GPU parity is tested when CuPy and a CUDA device are
   available; its absence is reported rather than treated as CPU evidence.
8. The wheel contains both implementations, both source-authority records,
   the type marker, and user documentation, and installs cleanly.
9. Every derived equation is registered as Lean-verified, a documented
   consequence, conditional closure, or open.
10. No historical scalar-chi engine, compatibility API, particle catalog,
    or historical example enters the wheel or source distribution.

## Disallowed live mechanisms

- Scalar chi substituted for complex three-component chi.
- An ordinary 19-point Laplacian substituted for either action bond term.
- The older quartic or scalar flat-octic potential.
- A fitted wave-speed, force, damping, projection, normalization, clipping,
  source, particle track, or post-step correction.
- In-place site updates or an independently updated third field.
- A historical equation, example, evidence bundle, or compatibility API.

## Planned live mechanisms

- Direct evaluation of the V3.7 action composites `rhoPsi`, `rhoChi`, `W`,
  `S`, `G`, and `H`.
- The two action-derived accelerations in compact complex notation.
- A synchronous two-layer centered update.
- Optional NumPy or CuPy array execution of the same formulas.
- Residual and symbol helpers for the scoped KG, Schrodinger, Madelung,
  Hamilton-Jacobi, Liouville, free Dirac, Maxwell-wave, and weak-clock results.

## Claim boundary

Passing this release establishes that the package evaluates and advances the
finite periodic V3.7 action and faithfully exposes the listed scoped equation
readouts. It does not establish a localized physical electron, general sourced
Maxwell theory, Einstein closure, Navier-Stokes, Standard Model parameters, SI
calibration, or arbitrary nonlinear continuum convergence.
