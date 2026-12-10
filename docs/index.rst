lfm-physics
===========

*Numerically evaluate the finite periodic LeanEinstein V3.7 action.*

**lfm-physics** is a focused research library for two native complex
three-component fields on directed C19 cubic geometry. Version 3.2 evaluates
the V3.7 action, both reciprocal accelerations, a synchronous centered update,
constructs supported native/readout patterns, measures their registered
equations, and retains explicit evidence status. Version 3.2 adds executable
derivation contracts, adversarial controls, refinement gates, safe
checkpoints, diagnostics and checksummed evidence bundles.

.. code-block:: python

   import lfm

   wave = lfm.maxwell_light_wave(16, mode_number=4)
   sim = lfm.Simulation(lfm.SimulationConfig(grid_size=16, dt=wave.dt))
   sim.load_pattern(wave)
   result = sim.run(100, observers={"maxwell": lfm.maxwell_observer()}, sample_every=10)
   psi, chi = sim.fields()
   print(sim.energy())

.. toctree::
   :maxdepth: 2
   :caption: Equations and API

   DERIVED_AND_LIMIT_EQUATIONS
   PATTERNS_AND_MEASUREMENTS
   DERIVATION_TESTING
   REPRODUCIBLE_EVIDENCE
   api

.. toctree::
   :maxdepth: 1
   :caption: Project

   V3_7_MIGRATION_PREFLIGHT
   V3_7_SOURCE_AUDIT
   RED_TEAM_REPORT_3_2
   INDEPENDENT_REPLICATION

Indices and tables
==================

* :ref:`genindex`
* :ref:`modindex`
* :ref:`search`
