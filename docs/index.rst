lfm-physics
===========

*Numerically evaluate the finite periodic LeanEinstein V3.7 action.*

**lfm-physics** is a focused research library for two native complex
three-component fields on directed C19 cubic geometry. Version 3.0 evaluates
the V3.7 action, both reciprocal accelerations, a synchronous centered update,
and the supported equation hierarchy with explicit evidence status.

.. code-block:: python

   import lfm

   sim = lfm.V37Simulation(lfm.V37Config(grid_size=16, dt=0.005))
   sim.run(100)
   psi, chi = sim.fields()
   print(sim.energy())

.. toctree::
   :maxdepth: 2
   :caption: Equations and API

   DERIVED_AND_LIMIT_EQUATIONS
   api

.. toctree::
   :maxdepth: 1
   :caption: Project

   V3_7_MIGRATION_PREFLIGHT
   V3_7_SOURCE_AUDIT

Indices and tables
==================

* :ref:`genindex`
* :ref:`modindex`
* :ref:`search`
