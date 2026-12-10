# Release 3.2 red-team report

## Finish line

Release 3.2 may publish only if source authority, equation-registry coverage,
positive/negative controls, refinement logic, safe checkpointing, evidence
tamper detection, finite-state guards, code quality, documentation, wheel
contents and supported-Python tests pass.

## Threats tested

- a constructor and evaluator sharing assumptions and accepting anything;
- inactive vacuum being called a wave;
- wrong Dirac time evolution;
- a perturbed Green field passing the Poisson check;
- an open target appearing executable;
- missing or inconsistent authority receipts;
- non-monotone or under-order refinement being accepted;
- pickle-capable checkpoints;
- NaN/Inf entering a run silently;
- an altered evidence file retaining a valid manifest;
- unbuilt or unpublished documentation.

## Claim limits

The red team tests software behavior and selectivity. It is not an independent
physics reproduction. The Dirac constructor remains a reference readout test;
the inverse-radius constructor remains an analytic C19 Green reference; the
Maxwell constructor remains the selected axial circular source-free sector.
No release gate upgrades those scopes.

## External readiness

The package supplies a reproducible route for outside testing but does not
claim “world-class” adoption, independent reproduction, or broad community
validation. Those require evidence from users outside the maintainer team.
