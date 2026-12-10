---
title: "lfm-physics: a provenance-bound toolkit for testing Lattice Field Medium derivations"
tags:
  - Python
  - lattice field theory
  - formal verification
  - reproducible research
authors:
  - name: Greg D. Partin
    orcid: 0009-0004-0327-6528
date: 9 December 2026
bibliography: paper.bib
---

# Summary

`lfm-physics` implements the finite periodic Paper 45 v40.5 / LeanEinstein
V3.7 two-complex-field action on directed C19 cubic geometry. It advances the
native fields with a synchronous centered recurrence and exposes provenance-
bound contracts for all currently catalogued limit and derived equations.

The toolkit distinguishes native dynamics, linearized native dynamics,
derived readouts and analytic references. Its executable tests retain explicit
applicability assumptions, falsifying controls, refinement axes and claim
boundaries. Open targets remain machine-readable but non-executable.

# Statement of need

Research code can easily confuse a generated reference solution with evidence
that a nonlinear model produces that solution. This package makes the
distinction explicit. It supplies positive and negative controls, convergence
gates, finite-state and conservation diagnostics, safe checkpoints, and
checksummed evidence bundles. Exact source commits and SHA-256 receipts bind
the numerical transcription to its Lean authority.

# Limitations

A passing residual is not proof that a state forms naturally, persists, is
unique, or describes nature. The bundled red team is maintainer-authored and
is not independent replication. Sourced Newtonian force, Einstein closure and
Navier–Stokes remain open.

# Reproducibility

The repository tests Python 3.10–3.12 on Linux, Windows and macOS. A public
replication protocol follows FAIR research-software principles [@fair4rs].

# References
