"""Machine-readable status records for current V3.7 equation outputs."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

EquationStatus = Literal[
    "lean-verified",
    "derived-consequence",
    "conditional-closure",
    "open",
]


@dataclass(frozen=True)
class EquationRecord:
    """One equation with its evidence level and scope boundary."""

    identifier: str
    name: str
    equation: str
    status: EquationStatus
    scope: str
    source: str


def equations_with_status(
    equations: tuple[EquationRecord, ...], status: EquationStatus
) -> tuple[EquationRecord, ...]:
    """Filter an equation registry without changing its declared order."""
    return tuple(record for record in equations if record.status == status)
