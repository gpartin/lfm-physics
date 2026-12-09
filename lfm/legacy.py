"""Explicit access to the pre-V3.7 scalar-chi simulation API.

These objects are retained for reproduction of package 1.x examples and test
records.  They do not implement the LeanEinstein V3.7 action and must not be
used as evidence for that framework.
"""

from lfm.config import BoundaryType, ChiMode, FieldLevel, PhysicsScale, SimulationConfig
from lfm.core.evolver import Evolver
from lfm.core.integrator import SimulationState, create_initial_state, step_leapfrog
from lfm.simulation import Simulation

__all__ = [
    "BoundaryType",
    "ChiMode",
    "Evolver",
    "FieldLevel",
    "PhysicsScale",
    "Simulation",
    "SimulationConfig",
    "SimulationState",
    "create_initial_state",
    "step_leapfrog",
]
