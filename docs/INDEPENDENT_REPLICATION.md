# Independent replication protocol

1. Start from a clean operating-system account or disposable environment.
2. Install a supported Python version (3.10–3.12) and the released wheel.
3. Record wheel and authority-file SHA-256 hashes.
4. Run `python -m pytest` from the matching source tag.
5. Run `python scripts/red_team_release.py`.
6. Repeat each claimed derivation with one positive and at least one negative
   control chosen by the reproducer.
7. Run at least three levels for every declared refinement axis.
8. Store a checksummed evidence bundle and the complete command log.
9. Report hardware, software, seeds, tolerances and all failures.
10. Publish the bundle without relying on maintainer interpretation.

Passing this protocol supports software reproducibility. Physical validation
requires experimental or observational comparisons beyond this repository.
