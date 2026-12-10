lfm-physics
===========

*Numerically evaluate the finite periodic LeanEinstein V3.7 action.*

**lfm-physics** is a research library for two native complex three-component
fields on directed C19 cubic geometry. Version 2.0 evaluates the V3.7 action,
both reciprocal accelerations, and a synchronous centered update. It does not
by itself establish a physical electron, Maxwell theory, gravity, or continuum
closure.

.. code-block:: python

   import lfm

   sim = lfm.V37Simulation(lfm.V37Config(grid_size=16, dt=0.005))
   sim.run(100)
   psi, chi = sim.fields()
   print(sim.energy())

.. toctree::
   :maxdepth: 2
   :caption: Getting Started

   installation
   quickstart

.. toctree::
   :maxdepth: 2
   :caption: API Reference

   api/v37

.. toctree::
   :maxdepth: 1
   :caption: Project

   V3_7_MIGRATION_PREFLIGHT
   V3_7_SOURCE_AUDIT
   changelog
   contributing

Historical package 1.x documentation remains in the source tree for
reproduction but is intentionally excluded from the version 2.0 site.

Indices and tables
==================

* :ref:`genindex`
* :ref:`modindex`
* :ref:`search`
