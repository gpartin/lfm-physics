"""Refinement and falsification gates for LFM derivation tests."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from collections.abc import Callable, Iterable, Mapping


@dataclass(frozen=True)
class RefinementPlan:
    """One controlled numerical refinement with a declared finish line."""

    axis: str
    values: tuple[float, ...]
    expected_order_minimum: float
    maximum_finest_residual: float
    require_monotone: bool = True

    def __post_init__(self) -> None:
        if not self.axis:
            raise ValueError("refinement axis must be nonempty")
        if len(self.values) < 3:
            raise ValueError("a refinement plan requires at least three levels")
        if any(not math.isfinite(value) or value <= 0.0 for value in self.values):
            raise ValueError("refinement values must be finite and positive")
        if any(fine >= coarse for coarse, fine in zip(self.values, self.values[1:], strict=False)):
            raise ValueError("refinement values must be strictly decreasing")
        if self.expected_order_minimum < 0.0:
            raise ValueError("expected order must be nonnegative")
        if self.maximum_finest_residual < 0.0:
            raise ValueError("maximum residual must be nonnegative")


@dataclass(frozen=True)
class RefinementPoint:
    level: float
    residual: float
    applicable: bool
    matched: bool
    metadata: Mapping[str, Any]


@dataclass(frozen=True)
class RefinementReport:
    plan: RefinementPlan
    points: tuple[RefinementPoint, ...]
    observed_orders: tuple[float, ...]
    monotone: bool
    passed: bool
    failure_reasons: tuple[str, ...]


def run_refinement(
    plan: RefinementPlan,
    *,
    build: Callable[[float], Any],
    evaluate: Callable[[Any], Any],
    residual: Callable[[Any], float],
    applicable: Callable[[Any], bool],
    matched: Callable[[Any], bool],
    metadata: Callable[[Any], Mapping[str, Any]] | None = None,
) -> RefinementReport:
    """Execute a declared refinement without changing parameters mid-run."""
    points: list[RefinementPoint] = []
    for level in plan.values:
        subject = build(level)
        report = evaluate(subject)
        value = float(residual(report))
        if not math.isfinite(value) or value < 0.0:
            raise ValueError(f"non-finite or negative residual at {plan.axis}={level}")
        points.append(
            RefinementPoint(
                level,
                value,
                bool(applicable(report)),
                bool(matched(report)),
                dict(metadata(report)) if metadata else {},
            )
        )

    orders: list[float] = []
    for coarse, fine in zip(points, points[1:], strict=False):
        if coarse.residual == 0.0 and fine.residual == 0.0:
            orders.append(math.inf)
        elif coarse.residual <= 0.0 or fine.residual <= 0.0:
            orders.append(-math.inf)
        else:
            orders.append(
                math.log(coarse.residual / fine.residual) / math.log(coarse.level / fine.level)
            )

    monotone = all(
        fine.residual <= coarse.residual for coarse, fine in zip(points, points[1:], strict=False)
    )
    reasons: list[str] = []
    if not all(point.applicable for point in points):
        reasons.append("one or more refinement levels were inapplicable")
    if not all(point.matched for point in points):
        reasons.append("one or more refinement levels failed the equation match")
    if plan.require_monotone and not monotone:
        reasons.append("residual did not improve monotonically")
    finite_orders = [order for order in orders if math.isfinite(order)]
    if finite_orders and min(finite_orders) < plan.expected_order_minimum:
        reasons.append("observed convergence order was below the declared minimum")
    if not finite_orders and not all(order == math.inf for order in orders):
        reasons.append("convergence order was not measurable")
    if points[-1].residual > plan.maximum_finest_residual:
        reasons.append("finest residual exceeded the declared maximum")
    return RefinementReport(
        plan, tuple(points), tuple(orders), monotone, not reasons, tuple(reasons)
    )


@dataclass(frozen=True)
class ControlCase:
    name: str
    subject: Any
    expected_match: bool


@dataclass(frozen=True)
class ControlResult:
    name: str
    expected_match: bool
    observed_match: bool
    passed: bool


@dataclass(frozen=True)
class FalsificationReport:
    controls: tuple[ControlResult, ...]
    passed: bool


def run_falsification(
    controls: Iterable[ControlCase],
    *,
    evaluate: Callable[[Any], Any],
    matched: Callable[[Any], bool],
) -> FalsificationReport:
    """Require both positive recovery and declared negative-control rejection."""
    results: list[ControlResult] = []
    for control in controls:
        observed = bool(matched(evaluate(control.subject)))
        results.append(
            ControlResult(
                control.name,
                control.expected_match,
                observed,
                observed == control.expected_match,
            )
        )
    if not results:
        raise ValueError("at least one falsification control is required")
    if not any(result.expected_match for result in results):
        raise ValueError("controls must include a positive case")
    if not any(not result.expected_match for result in results):
        raise ValueError("controls must include a negative case")
    return FalsificationReport(tuple(results), all(result.passed for result in results))
