# V3.7 implementation source audit

## Formal source

- Repository: `https://github.com/gpartin/LeanEinsteinDerivation`
- Reviewed commit: `04d1a57326b30c368095cc8e95f18757ae48890e`
- Action: `LeanEinstein/V37Substrate.lean`
- Complete real-coordinate variation:
  `LeanEinstein/Stage1/VariationalTools.lean`
- Centered equations: `LeanEinstein/Stage1/Equations.lean`

The exact SHA-256 values are packaged in `lfm/v37/authority.json`.

## Numerical transcription

The Python implementation retains:

- two complex three-component fields;
- unit kinetic normalization for both fields;
- the sixth-power chi-density well;
- the mixed local density and Psi self-energy;
- all 18 directed C19 area bonds;
- all 18 directed C19 chi-spring bonds; and
- the synchronous centered two-layer update.

The implementation's `wedge` function returns the standard cross-product
vector. Lean stores the same exterior area in `(01, 02, 12)` coordinates.
The map from Lean's coordinates to the Python coordinates is

```text
(A01, A02, A12) -> (A12, -A02, A01).
```

This is an orthogonal signed permutation. It preserves the norm of every area
and every neighboring area difference, so it leaves the action unchanged. It
also makes the compact published force terms literal standard cross products.

## Independent numerical checks

`tests/test_v37.py` perturbs arbitrary real and imaginary components of both
fields and compares a centered finite difference of the complete potential
with the contraction of the two implemented accelerations. This check covers
the local, area, and chi-spring forces and both endpoints of every directed
bond. Separate tests cover C19 enumeration, the exact vacuum, synchronous
buffer semantics, centered reversibility, field shape, and optional CPU/GPU
parity.

## Derived-equation sources

- Klein-Gordon and Schrodinger: `LeanKleinGordonDerivation` commit
  `9a769ff129d309da3a17566e6c6fa27107341612`.
- Free Dirac, selected source-free Maxwell wave, and weak clock Poisson family:
  `LeanEinsteinDerivation` commit
  `04d1a57326b30c368095cc8e95f18757ae48890e`.
- Pinned free-Dirac dependency:
  `b9a928a71746a23a154c91f3211110e12fe18a22`.
- Madelung, Hamilton-Jacobi, Liouville, moment, and conditional pressureless
  Euler equations: documented consequences of the proved Schrodinger envelope
  with the assumptions in `DERIVED_AND_LIMIT_EQUATIONS.md`.

Exact hashes for the selected proof certificates are packaged in
`lfm/equation_authority.json`. `tests/test_limits.py` checks the C19 symbol,
exact centered dispersion, KG/Schrodinger coefficients, Lean remainder bound,
and transport coefficients. `tests/test_derived.py` checks the Clifford
relations, Dirac-to-KG square, rest-mode residual, Maxwell residual, and weak
clock normalization.

## Claim boundary

These checks establish a faithful finite-lattice transcription and numerical
contracts for the scoped equations. Proof status comes from the cited Lean
repositories, not from the Python tests. Open physical interpretations remain
explicitly open in the equation registry.

## Pattern and measurement layer introduced in version 3.1

The pattern API adds no force or evolution term. `LatticePattern` stores the
two committed native layers required by the centered recurrence, and
`V37Simulation.load_pattern` copies those layers into the same canonical
state evolved by `centered_step`.

The exact circular Maxwell constructor transcribes `Corkscrew.history` and
the action-derived centered dispersion. Its analyzer constructs staggered
electric and magnetic observations from native `chi` differences and uses
canonical forecast layers to evaluate the lattice Gauss, Faraday, and Ampere
residuals. It rejects zero-field vacuum as inapplicable.

The KG and Schrodinger constructors are explicitly selected-transverse
tangent patterns. The Dirac constructor is explicitly a four-component
readout and cannot be loaded as native nonlinear particle state. The
inverse-radius constructor is the mean-zero finite-periodic C19 Green solve;
its report separates exact discrete Poisson closure from the continuum `1/r`
tail and does not label the result as a force.
