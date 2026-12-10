# Reproducible evidence

## Checkpoints

`save_checkpoint` writes the complete current and previous `Psi` and `chi`
layers plus the numerical configuration to compressed NPZ. `load_checkpoint`
uses `allow_pickle=False`, validates the exact member set, reconstructs the
configuration and verifies the field shape. Checkpoints contain data, not
executable Python objects.

## Evidence bundles

`write_evidence_bundle` writes separate JSON records for the derivation,
configuration, result and environment, with optional NPZ arrays. A manifest
contains a SHA-256 digest for every payload. `verify_evidence_bundle` fails on
added, missing or modified files.

The bundle should record:

- exact derivation identifier and authority receipt;
- source commit and package version;
- lattice shape, timestep, dtype, backend, boundary and seed;
- initial-condition construction and every tolerance;
- positive and negative controls;
- refinement levels and observed orders;
- state-health, energy-estimate and phase-charge diagnostics;
- raw residual arrays when practical.

## Conservation language

The centered update is reversible and symplectic. The continuous Hamiltonian
reported by the package uses a backward first-difference velocity and is a
numerical estimate, not an exactly conserved discrete energy. The independent
global phase charges use the two-layer centered recurrence. Long-run evidence
must show bounded drift and timestep improvement rather than merely quote one
endpoint.

## Independent reproduction

This project currently provides maintainer-authored verification and a public
replication protocol. That is not an independent reproduction. Independent
validation requires a separate group to select a clean environment, follow
the protocol without unpublished assistance, retain the complete artifact
bundle and report failures as well as successes.
