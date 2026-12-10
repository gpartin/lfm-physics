# Derived and limit equations

This document is the equation-coverage contract for `lfm-physics` 3.0. The
native action is V3.7. Every result below is labeled by evidence and scope.
No equation in this document is a second fundamental update law for the
lattice; all are readouts or controlled limits of the two native fields.

## Three layers

1. **Native substrate:** each site stores and synchronously evolves complex
   `Psi in C^3` and complex `chi in C^3` under the V3.7 action.
2. **Operational observer:** physical clocks, rulers, sources, and probes must
   be built from the same fields. That bridge is incomplete for the general
   limit hierarchy.
3. **Continuum readout:** the equations below describe selected coarse-grained
   or linearized observables in the stated coordinates.

Therefore the broad physical interpretation remains:

```text
REPRESENTATION AUDIT INCOMPLETE
```

## Exact selected-branch lattice dispersion

For one transverse linearized branch, Lean proves

```text
2[1 - cos(omega dt)] = dt^2 [361 + S(k)]
S(k) = 4 sum_b w_b [1 - cos(k dot b)]
```

where the sum uses one representative from each of the nine opposite C19
bond pairs. This is implemented by `c19_spatial_symbol` and
`centered_mode_frequency`.

Status: **Lean-verified**.

## Klein-Gordon

The normalized long-wave readout has C19 coefficient 12 and rest gap 19:

```text
(d_t^2 - 12 Delta + 361) phi = 0
omega^2 = 361 + 12 |k|^2
```

Status: **Lean-verified** for finite mode sums and for the scoped smooth
long-wave convergence theorem. It is not a statement about every nonlinear
V3.7 solution. The speed `sqrt(12)` and gap `19` are native-coordinate values,
not SI calibrations.

## Schrodinger envelope

After selecting positive frequency, removing the rest phase, and using slow
coordinates, Lean proves

```text
i d_t u = -(6/19) Delta u.
```

The coefficient follows from

```text
12 / (2*19) = 6/19.
```

For `q = 12|k|^2`, the exact rest-frequency shift has remainder bounded by

```text
|sqrt(19^2 + q) - 19 - q/(2*19)| <= q^2/(8*19^3).
```

Status: **Lean-verified** for the scoped positive-frequency envelope.

## Exact Madelung equations

For

```text
i epsilon d_t u = -(6/19) epsilon^2 Delta u,
u = sqrt(rho) exp(i S/epsilon),
```

away from zeros of `u`, define

```text
v = (12/19) grad S.
```

The exact real and imaginary parts are

```text
d_t rho + div(rho v) = 0,

d_t S + (6/19)|grad S|^2
  - (6/19) epsilon^2 Delta(sqrt(rho))/sqrt(rho) = 0,

d_t v + (v dot grad)v
  = (72/361) epsilon^2 grad[Delta(sqrt(rho))/sqrt(rho)].
```

Status: **derived mathematical consequence**, not a separate Lean gate. The
intensity `rho` is not automatically Born probability, physical mass density,
or charge.

## Hamilton-Jacobi and Newtonian free motion

For a smooth semiclassical family whose wave-curvature term stays controlled,
the limit is

```text
d_t S + (6/19)|grad S|^2 = 0,
H(p) = (6/19)|p|^2,
x_dot = (12/19)p,
p_dot = 0,
x_ddot = 0.
```

Writing `H=|p|^2/(2 m_eff)` gives `m_eff=19/12` in native units.

Status: **derived mathematical consequence**. This is free inertial motion,
not a derived force law or Newtonian gravity.

## Liouville and moment equations

The free phase-space transport equation is

```text
d_t f + (12/19) p dot grad_x f = 0.
```

Its first two moments satisfy

```text
d_t rho + div(rho vbar) = 0,

d_t(rho vbar)
  + div(rho vbar tensor vbar + P) = 0.
```

Status: **derived mathematical consequence**. The moment hierarchy is not
closed until the momentum distribution is specified.

For monokinetic, single-stream data only, `P=0` and the equations reduce to

```text
d_t rho + div(rho v) = 0,
d_t v + (v dot grad)v = 0.
```

Status: **conditional pressureless-Euler closure**. It is invalid after
multistreaming and is not Navier-Stokes.

## Free Dirac sector

The V3.7 action agrees with the pinned LeanDirac action, and the selected
uniform-vacuum transverse tangent yields

```text
(i gamma^0 d_t + i sqrt(12) gamma^j d_j - 19) psi_D = 0.
```

Equivalently,

```text
i d_t psi_D = [-i sqrt(12) alpha dot grad + 19 beta] psi_D.
```

`free_dirac_hamiltonian` and `free_dirac_residual` use the standard four by
four representation and satisfy

```text
H_D^2 = (361 + 12 |p|^2) I_4.
```

Status: **Lean-verified** for the free linearized phase-space readout. This is
not a localized nonlinear electron, interacting charge, exchange-statistics
derivation, measured mass, or SI prediction.

## Selected source-free Maxwell wave

For the approved four-face circular `chi` wave along one selected axis, either
handedness, Lean proves

```text
div E = 0,
div B = 0,
d_t B = -curl E,
d_t E = 12 curl B.
```

The wave speed is `sqrt(12)` in native continuum units.

Status: **Lean-verified** for the declared wave family. It is not a theorem for
arbitrary fields, sourced electromagnetism, charge coupling, or a universal
internal/spatial-frame identification.

## Weak clock Poisson readout

On the declared rotating populated weak-source family, define the fractional
clock dent from `|chi|/19` and `Phi = -dent`. Lean proves

```text
Delta Phi = energy_density/(12 D),

dent(y) = integral dE(x) / [4 pi 12 D |y-x|].
```

`D` is the response coefficient of that prepared background, not a universal
constant. The API therefore requires it explicitly.

Status: **Lean-verified** for that static first-order family. Interpreting the
magnitude readout as an inhabitant clock and recovering the remaining metric
components are downstream tasks.

## Open equations deliberately not promoted

The registry includes the following as `open` so code cannot silently treat
them as established outputs:

- sourced Newtonian force and a universal potential coupling;
- the Einstein field equations and dynamical/radiative GR closure;
- collisions, equation of state, viscosity, heat flow, and Navier-Stokes;
- nonlinear electron localization, charge, magnetic response, and SI mass;
- arbitrary nonlinear continuum convergence.

## Formal sources

- LeanEinstein V3.7 action and reciprocal equations: commit
  `04d1a57326b30c368095cc8e95f18757ae48890e`.
- LeanKleinGordonDerivation KG/Schrodinger chain: commit
  `9a769ff129d309da3a17566e6c6fa27107341612`.
- LeanEinstein three-sector theorem: commit
  `04d1a57326b30c368095cc8e95f18757ae48890e`.
- Pinned LeanDirac dependency:
  `b9a928a71746a23a154c91f3211110e12fe18a22`.

Exact file hashes are in `lfm/equation_authority.json`.
