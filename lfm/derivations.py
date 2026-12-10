"""Executable contracts for testing proposed LFM derivations.

The registry keeps mathematical authority, applicability assumptions, the
native/readout boundary, falsifying controls, and the executable evaluator in
one place.  A successful residual evaluation never upgrades the declared
evidence status or scope.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from types import MappingProxyType
from typing import TYPE_CHECKING, Any, Literal

import numpy as np

if TYPE_CHECKING:
    from lfm.equations import EquationStatus

InputKind = Literal["native-state", "derived-readout", "analytic-reference"]
EvidenceKind = Literal[
    "native-dynamics",
    "linearized-native-dynamics",
    "derived-readout",
    "analytic-reference",
]


@dataclass(frozen=True)
class AuthorityReceipt:
    """Immutable source identity for one derivation contract."""

    repository: str
    commit: str
    files: tuple[tuple[str, str], ...]
    theorem_or_section: str

    def __post_init__(self) -> None:
        if len(self.commit) != 40 or any(char not in "0123456789abcdef" for char in self.commit):
            raise ValueError("authority commit must be a lowercase 40-character Git hash")
        if not self.repository.startswith("https://"):
            raise ValueError("authority repository must be an HTTPS URL")
        for path, digest in self.files:
            if not path or len(digest) != 64:
                raise ValueError("authority files require a path and SHA-256 digest")


@dataclass(frozen=True)
class DerivationSpec:
    """Machine-readable scientific contract for one equation test."""

    identifier: str
    name: str
    equation: str
    status: EquationStatus
    scope: str
    input_kind: InputKind
    evidence_kind: EvidenceKind
    assumptions: tuple[str, ...]
    required_controls: tuple[str, ...]
    refinement_axes: tuple[str, ...]
    authority: AuthorityReceipt
    executable: bool = True

    def __post_init__(self) -> None:
        if not self.identifier or not self.name or not self.equation or not self.scope:
            raise ValueError("derivation identity, equation, and scope must be nonempty")
        if not self.assumptions:
            raise ValueError("a derivation contract must declare its assumptions")
        if not self.required_controls:
            raise ValueError("a derivation contract must declare falsifying controls")
        if not self.refinement_axes:
            raise ValueError("a derivation contract must declare at least one refinement axis")


@dataclass(frozen=True)
class DerivationEvaluation:
    """One evaluator result paired with the contract that constrains it."""

    spec: DerivationSpec
    report: Any


@dataclass(frozen=True)
class RegisteredDerivation:
    spec: DerivationSpec
    evaluator: Callable[..., Any] | None


@dataclass(frozen=True)
class ScalarResidualReport:
    """Generic report for a user-supplied derived-readout residual."""

    applicable: bool
    matches_equation: bool
    rms: float
    maximum: float
    relative_rms: float


class DerivationRegistry:
    """Explicit, duplicate-safe registry for built-in or research derivations."""

    def __init__(self) -> None:
        self._entries: dict[str, RegisteredDerivation] = {}

    def register(
        self,
        spec: DerivationSpec,
        evaluator: Callable[..., Any] | None,
        *,
        replace: bool = False,
    ) -> None:
        if evaluator is not None and not callable(evaluator):
            raise TypeError("derivation evaluator must be callable")
        if spec.executable != (evaluator is not None):
            raise ValueError("spec executable flag must agree with evaluator availability")
        if spec.identifier in self._entries and not replace:
            raise ValueError(f"derivation {spec.identifier!r} is already registered")
        self._entries[spec.identifier] = RegisteredDerivation(spec, evaluator)

    def get(self, identifier: str) -> RegisteredDerivation:
        try:
            return self._entries[identifier]
        except KeyError:
            raise KeyError(f"unknown derivation identifier {identifier!r}") from None

    def evaluate(self, identifier: str, subject: Any, /, **kwargs: Any) -> DerivationEvaluation:
        entry = self.get(identifier)
        if entry.evaluator is None:
            raise NotImplementedError(
                f"{identifier} is an open equation record, not an executable derivation"
            )
        return DerivationEvaluation(entry.spec, entry.evaluator(subject, **kwargs))

    @property
    def entries(self) -> Mapping[str, RegisteredDerivation]:
        return MappingProxyType(dict(self._entries))

    @property
    def specs(self) -> tuple[DerivationSpec, ...]:
        return tuple(entry.spec for entry in self._entries.values())


def _paper45_authority(
    theorem_or_section: str,
    *files: tuple[str, str],
) -> AuthorityReceipt:
    return AuthorityReceipt(
        repository="https://github.com/gpartin/LeanEinsteinDerivation",
        commit="0461f772027a5b649c927b3c752bef2b288c8270",
        files=files,
        theorem_or_section=theorem_or_section,
    )


FLAT_CLOCK_FILES = (
    (
        "LeanEinstein/FlatClockAction.lean",
        "9443a85b648a9212fbd042a86979ca601c0dd54cee7eadf09a1c4c38b36130c6",
    ),
    (
        "LeanEinstein/FlatClockFoundation.lean",
        "5afe805c731b0d8c68a9ebbd1584c008cc6426e4c4174b8ee9c5b184e25fbec4",
    ),
    (
        "LeanEinstein/FlatClockShared.lean",
        "dbc59f977da8b448258691422f11c84e7a7f4debf6336380f73b478a9c013659",
    ),
    (
        "LeanEinstein/ChiSpatialVariation.lean",
        "8255e1c34128c6fed9e855d070a2256f9abb0cc56db298827b197704cc6b7732",
    ),
)


def builtin_derivation_specs() -> tuple[DerivationSpec, ...]:
    """Return contracts without importing their numerical evaluators."""
    common_controls = (
        "zero-field inapplicability",
        "random-field rejection",
        "phase- or geometry-breaking perturbation rejection",
    )
    primary = (
        DerivationSpec(
            "LIM-V37-KG",
            "Selected transverse Klein-Gordon tangent",
            "(d_t^2 - 12 Delta + 361) phi = 0",
            "lean-verified",
            "Normalized long-wave readout of the selected transverse branch.",
            "native-state",
            "linearized-native-dynamics",
            (
                "uniform chi vacuum",
                "one transverse Psi component",
                "small-amplitude tangent regime",
                "periodic C19 lattice",
            ),
            common_controls,
            ("timestep", "amplitude", "wavelength", "domain"),
            _paper45_authority("KLEINGORDON-003 through KLEINGORDON-014", *FLAT_CLOCK_FILES),
        ),
        DerivationSpec(
            "LIM-V37-SCH",
            "Positive-frequency Schrodinger envelope",
            "i d_t u = -(6/19) Delta u",
            "lean-verified",
            "Positive-frequency, rest-phase-removed low-momentum KG envelope.",
            "native-state",
            "linearized-native-dynamics",
            (
                "all Klein-Gordon tangent assumptions",
                "positive-frequency branch",
                "low lattice momentum",
            ),
            common_controls + ("high-momentum rejection", "negative-frequency rejection"),
            ("timestep", "momentum", "amplitude"),
            _paper45_authority("Paper 45 v40.5 selected limit hierarchy", *FLAT_CLOCK_FILES),
        ),
        DerivationSpec(
            "DER-V37-MAXWELL",
            "Selected source-free Maxwell wave",
            "div E=div B=0; d_t B=-curl E; d_t E=12 curl B",
            "lean-verified",
            "Approved four-face circular chi wave along one selected axis, either handedness.",
            "native-state",
            "native-dynamics",
            (
                "Psi is zero",
                "chi magnitude equals chi0",
                "axial circular carrier",
                "periodic C19 lattice",
            ),
            common_controls + ("noncircular-polarization rejection",),
            ("timestep", "wavelength", "domain", "perturbation"),
            _paper45_authority(
                "LeanEinstein Stage2 CorkscrewMaxwell",
                *FLAT_CLOCK_FILES,
                (
                    "LeanEinstein/FlatClockShared.lean",
                    "dbc59f977da8b448258691422f11c84e7a7f4debf6336380f73b478a9c013659",
                ),
            ),
        ),
        DerivationSpec(
            "DER-V37-DIRAC",
            "Free linearized Dirac readout",
            "(i gamma^0 d_t + i sqrt(12) gamma^j d_j - 19) psi_D = 0",
            "lean-verified",
            "Four-component phase-space readout of the selected uniform-vacuum transverse tangent.",
            "derived-readout",
            "derived-readout",
            (
                "uniform-vacuum transverse tangent",
                "declared four-component readout map",
                "free linearized sector",
            ),
            common_controls + ("wrong-mass rejection", "wrong-frequency rejection"),
            ("timestep", "momentum", "domain"),
            _paper45_authority(
                "Earlier free-Dirac chain retained as scoped readout", *FLAT_CLOCK_FILES
            ),
        ),
        DerivationSpec(
            "DER-V37-CLOCK-POISSON",
            "Weak clock Poisson reference",
            "Delta Phi = energy_density/(12 D)",
            "lean-verified",
            (
                "Static first-order source law on the declared rotating populated family; "
                "clock is |chi|/19."
            ),
            "analytic-reference",
            "analytic-reference",
            (
                "declared weak clock response coefficient",
                "mean-zero periodic source",
                "static first-order family",
            ),
            common_controls + ("non-neutral periodic-source rejection",),
            ("spacing", "domain", "source width"),
            _paper45_authority("Paper 45 weak clock Poisson reference", *FLAT_CLOCK_FILES),
        ),
    )
    primary_ids = {spec.identifier for spec in primary}
    from lfm.derived import DERIVED_EQUATIONS
    from lfm.limits import LIMIT_EQUATIONS

    generic: list[DerivationSpec] = []
    for record in LIMIT_EQUATIONS + DERIVED_EQUATIONS:
        if record.identifier in primary_ids:
            continue
        is_open = record.status == "open"
        generic.append(
            DerivationSpec(
                record.identifier,
                record.name,
                record.equation,
                record.status,
                record.scope,
                "derived-readout",
                "derived-readout",
                ("caller supplies every declared readout term", "record scope remains binding"),
                ("zero-reference inapplicability", "nonzero residual rejection"),
                ("resolution", "domain", "amplitude"),
                _paper45_authority(record.source, *FLAT_CLOCK_FILES),
                executable=not is_open,
            )
        )
    return primary + tuple(generic)


def measure_declared_residual(subject: Any, *, tolerance: float = 1.0e-8) -> ScalarResidualReport:
    """Evaluate an independently constructed residual for a derived equation.

    ``subject`` must be a mapping with ``residual`` and ``reference`` arrays.
    This function does not construct either side of the equation and therefore
    cannot turn a self-generated solution into an emergence claim.
    """
    if not isinstance(subject, Mapping) or "residual" not in subject or "reference" not in subject:
        raise TypeError("derived residual subject requires residual and reference entries")
    residual = np.asarray(subject["residual"])
    reference = np.asarray(subject["reference"])
    if residual.shape != reference.shape and reference.size != 1:
        raise ValueError("residual and reference must have the same shape or scalar reference")
    if not np.all(np.isfinite(residual)) or not np.all(np.isfinite(reference)):
        raise ValueError("residual inputs must be finite")
    magnitude = np.abs(residual)
    reference_rms = float(np.sqrt(np.mean(np.abs(reference) ** 2)))
    rms = float(np.sqrt(np.mean(magnitude**2)))
    maximum = float(np.max(magnitude))
    applicable = bool(reference_rms > 100.0 * np.finfo(float).eps)
    relative = rms / max(reference_rms, np.finfo(float).tiny)
    return ScalarResidualReport(
        applicable, bool(applicable and relative <= tolerance), rms, maximum, relative
    )


def create_builtin_registry() -> DerivationRegistry:
    """Create a fresh registry whose evaluators are independent of constructors."""
    from lfm.measurements import (
        measure_dirac_subject,
        measure_inverse_radius,
        measure_klein_gordon_subject,
        measure_maxwell_subject,
        measure_schrodinger_subject,
    )

    evaluators: dict[str, Callable[..., Any]] = {
        "LIM-V37-KG": measure_klein_gordon_subject,
        "LIM-V37-SCH": measure_schrodinger_subject,
        "DER-V37-MAXWELL": measure_maxwell_subject,
        "DER-V37-DIRAC": measure_dirac_subject,
        "DER-V37-CLOCK-POISSON": measure_inverse_radius,
    }
    registry = DerivationRegistry()
    for spec in builtin_derivation_specs():
        evaluator = evaluators.get(spec.identifier)
        if evaluator is None and spec.executable:
            evaluator = measure_declared_residual
        registry.register(spec, evaluator)
    return registry


_DEFAULT_REGISTRY: DerivationRegistry | None = None


def default_registry() -> DerivationRegistry:
    """Return the process-local built-in registry, creating it lazily."""
    global _DEFAULT_REGISTRY
    if _DEFAULT_REGISTRY is None:
        _DEFAULT_REGISTRY = create_builtin_registry()
    return _DEFAULT_REGISTRY


def evaluate_derivation(identifier: str, subject: Any, /, **kwargs: Any) -> DerivationEvaluation:
    """Evaluate one registered contract without changing its evidence status."""
    return default_registry().evaluate(identifier, subject, **kwargs)
