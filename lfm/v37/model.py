"""Canonical V3.7 two-field C19 action and centered evolution.

This module is a direct numerical transcription of the finite periodic action
defined in LeanEinstein/V37Substrate.lean.  Fields have shape
``(3, nx, ny, nz)`` and complex dtype.  The component axis is first.

The C19 sums are directed: all 18 neighbors are evaluated at every site, so
both orientations of each physical bond occur in the action.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Literal

import numpy as np

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping

CHI0: float = 19.0
B: float = 1.0
KAPPA: float = 19.0

# Order matches LeanEinstein.V37Substrate.c19Coord.  Array axes are offset by
# one because axis 0 stores the three complex field components.
C19_DIRECTIONS: tuple[tuple[int, int, int], ...] = (
    (1, 0, 0),
    (-1, 0, 0),
    (0, 1, 0),
    (0, -1, 0),
    (0, 0, 1),
    (0, 0, -1),
    (-1, -1, 0),
    (-1, 1, 0),
    (1, -1, 0),
    (1, 1, 0),
    (-1, 0, -1),
    (-1, 0, 1),
    (1, 0, -1),
    (1, 0, 1),
    (0, -1, -1),
    (0, -1, 1),
    (0, 1, -1),
    (0, 1, 1),
)
C19_WEIGHTS: tuple[float, ...] = (2.0,) * 6 + (1.0,) * 12


def _array_module(value: Any):
    """Return NumPy or CuPy without requiring CuPy for CPU installations."""
    module = type(value).__module__.split(".", 1)[0]
    if module == "cupy":  # pragma: no cover - exercised by optional GPU tests
        import cupy as cp  # type: ignore[import-untyped]

        return cp
    return np


def _neighbor(field: Any, direction: tuple[int, int, int], xp: Any) -> Any:
    """Periodic value at i + direction for a component-first field."""
    result = field
    for lattice_axis, offset in enumerate(direction, start=1):
        if offset:
            result = xp.roll(result, -offset, axis=lattice_axis)
    return result


def _validate_field(name: str, field: Any) -> None:
    if field.ndim != 4 or field.shape[0] != 3:
        raise ValueError(f"{name} must have shape (3, nx, ny, nz), got {field.shape}")
    if not np.issubdtype(field.dtype, np.complexfloating):
        raise TypeError(f"{name} must have a complex dtype, got {field.dtype}")


def _validate_pair(psi: Any, chi: Any) -> None:
    _validate_field("psi", psi)
    _validate_field("chi", chi)
    if psi.shape != chi.shape:
        raise ValueError(f"psi and chi shapes differ: {psi.shape} != {chi.shape}")


def density(field: Any) -> Any:
    """Hermitian magnitude squared, summed over the three components."""
    _validate_field("field", field)
    xp = _array_module(field)
    return xp.sum(xp.real(xp.conj(field) * field), axis=0)


def wedge(left: Any, right: Any) -> Any:
    """Complex bilinear cross product (Hodge dual of Lean's area basis).

    Lean stores the exterior components in ``(01, 02, 12)`` order.  This
    public numerical API stores the equivalent Hodge-dual vector in standard
    cross-product order.  The signed permutation preserves every norm and
    difference in the action and makes the compact force equations literal.
    """
    _validate_pair(left, right)
    xp = _array_module(left)
    out = xp.empty_like(left)
    out[0] = left[1] * right[2] - left[2] * right[1]
    out[1] = left[2] * right[0] - left[0] * right[2]
    out[2] = left[0] * right[1] - left[1] * right[0]
    return out


@dataclass(frozen=True)
class V37Composites:
    """Action composites evaluated from one committed field layer."""

    rho_psi: Any
    rho_chi: Any
    w: Any
    s: Any
    g: Any
    h: Any


def composites(psi: Any, chi: Any) -> V37Composites:
    """Evaluate rhoPsi, rhoChi, W, S, G, and H on periodic C19 geometry."""
    _validate_pair(psi, chi)
    xp = _array_module(psi)
    rho_psi = density(psi)
    rho_chi = density(chi)
    w_field = wedge(chi, psi)
    g_field = xp.zeros_like(w_field)
    h_field = xp.zeros_like(chi)
    for direction, weight in zip(C19_DIRECTIONS, C19_WEIGHTS, strict=True):
        g_field += weight * (w_field - _neighbor(w_field, direction, xp))
        h_field += weight * (chi - _neighbor(chi, direction, xp))
    return V37Composites(
        rho_psi=rho_psi,
        rho_chi=rho_chi,
        w=w_field,
        s=rho_psi + rho_chi,
        g=g_field,
        h=h_field,
    )


@dataclass(frozen=True)
class V37Acceleration:
    """The two action-derived accelerations."""

    psi: Any
    chi: Any


def accelerations(psi: Any, chi: Any, *, chi0: float = CHI0) -> V37Acceleration:
    """Return the exact compact V3.7 equations of motion.

    No Laplacian, damping, projection, clipping, or post-step correction is
    added.  Both accelerations are evaluated from the same committed fields.
    """
    if chi0 <= 0.0:
        raise ValueError(f"chi0 must be positive, got {chi0}")
    xp = _array_module(psi)
    c = composites(psi, chi)
    chi0_sq = chi0 * chi0
    chi0_8 = chi0_sq**4
    radial = 3.0 * (c.rho_chi - chi0_sq) ** 5 / chi0_8
    psi_accel = -c.s[None, ...] * psi
    psi_accel -= (2.0 / chi0_sq) * wedge(c.g, xp.conj(chi))
    chi_accel = -(c.rho_psi + radial)[None, ...] * chi
    chi_accel -= (2.0 / chi0_sq) * wedge(xp.conj(psi), c.g)
    chi_accel -= 2.0 * c.h
    return V37Acceleration(psi=psi_accel, chi=chi_accel)


@dataclass(frozen=True)
class V37Potential:
    """Potential-energy ledger for the V3.7 action."""

    local: Any
    area: Any
    chi_spring: Any

    @property
    def total(self) -> Any:
        return self.local + self.area + self.chi_spring


def potential_energy(psi: Any, chi: Any, *, chi0: float = CHI0) -> V37Potential:
    """Evaluate the three nonnegative terms of the directed V3.7 potential."""
    if chi0 <= 0.0:
        raise ValueError(f"chi0 must be positive, got {chi0}")
    _validate_pair(psi, chi)
    xp = _array_module(psi)
    c = composites(psi, chi)
    chi0_sq = chi0 * chi0
    chi0_8 = chi0_sq**4
    local_density = (c.rho_chi - chi0_sq) ** 6 / (4.0 * chi0_8)
    local_density += 0.5 * c.rho_chi * c.rho_psi + 0.25 * c.rho_psi**2
    local = xp.sum(local_density)
    area = xp.asarray(0.0, dtype=c.rho_psi.dtype)
    chi_spring = xp.asarray(0.0, dtype=c.rho_psi.dtype)
    for direction, weight in zip(C19_DIRECTIONS, C19_WEIGHTS, strict=True):
        dw = _neighbor(c.w, direction, xp) - c.w
        dc = _neighbor(chi, direction, xp) - chi
        area += weight * xp.sum(xp.real(xp.conj(dw) * dw)) / (2.0 * chi0_sq)
        chi_spring += 0.5 * weight * xp.sum(xp.real(xp.conj(dc) * dc))
    return V37Potential(local=local, area=area, chi_spring=chi_spring)


def kinetic_energy(psi_velocity: Any, chi_velocity: Any) -> Any:
    """Evaluate unit-normalized kinetic energy for both native fields."""
    _validate_pair(psi_velocity, chi_velocity)
    xp = _array_module(psi_velocity)
    psi_term = xp.sum(xp.real(xp.conj(psi_velocity) * psi_velocity))
    chi_term = xp.sum(xp.real(xp.conj(chi_velocity) * chi_velocity))
    return 0.5 * (psi_term + chi_term)


def hamiltonian(
    psi: Any,
    chi: Any,
    psi_velocity: Any,
    chi_velocity: Any,
    *,
    chi0: float = CHI0,
) -> Any:
    """Continuous-time Hamiltonian evaluated on one numerical state."""
    return kinetic_energy(psi_velocity, chi_velocity) + potential_energy(psi, chi, chi0=chi0).total


def lagrangian(
    psi: Any,
    chi: Any,
    psi_velocity: Any,
    chi_velocity: Any,
    *,
    chi0: float = CHI0,
) -> Any:
    """Evaluate the V3.7 action value L = T - U at one time."""
    return kinetic_energy(psi_velocity, chi_velocity) - potential_energy(psi, chi, chi0=chi0).total


@dataclass
class V37State:
    """Two committed layers of the two native complex C3 fields."""

    psi: Any
    psi_prev: Any
    chi: Any
    chi_prev: Any
    step: int = 0

    def __post_init__(self) -> None:
        _validate_pair(self.psi, self.chi)
        _validate_pair(self.psi_prev, self.chi_prev)
        if self.psi.shape != self.psi_prev.shape:
            raise ValueError("current and previous field shapes must match")


def centered_step(state: V37State, dt: float, *, chi0: float = CHI0) -> V37State:
    """Advance both fields synchronously by one centered two-layer update."""
    if not np.isfinite(dt) or dt <= 0.0:
        raise ValueError(f"dt must be finite and positive, got {dt}")
    accel = accelerations(state.psi, state.chi, chi0=chi0)
    dt_sq = dt * dt
    psi_next = 2.0 * state.psi - state.psi_prev + dt_sq * accel.psi
    chi_next = 2.0 * state.chi - state.chi_prev + dt_sq * accel.chi
    return V37State(
        psi=psi_next,
        psi_prev=state.psi.copy(),
        chi=chi_next,
        chi_prev=state.chi.copy(),
        step=state.step + 1,
    )


@dataclass(frozen=True)
class V37Config:
    """Numerical configuration for the finite periodic V3.7 system."""

    grid_size: int | tuple[int, int, int] = 16
    dt: float = 0.005
    backend: Literal["auto", "cpu", "gpu"] = "auto"
    dtype: str = "complex128"
    chi0: float = CHI0
    boundary: Literal["periodic"] = "periodic"

    def __post_init__(self) -> None:
        shape = self.lattice_shape
        if any(size < 2 for size in shape):
            raise ValueError("every lattice dimension must be at least 2")
        if not np.isfinite(self.dt) or self.dt <= 0.0:
            raise ValueError("dt must be finite and positive")
        if self.backend not in ("auto", "cpu", "gpu"):
            raise ValueError("backend must be 'auto', 'cpu', or 'gpu'")
        dtype: np.dtype[Any] = np.dtype(self.dtype)
        if dtype not in (np.dtype("complex64"), np.dtype("complex128")):
            raise ValueError("dtype must be complex64 or complex128")
        if self.chi0 != CHI0:
            raise ValueError("canonical V3.7 fixes chi0 at 19")
        if self.boundary != "periodic":
            raise ValueError(
                "the canonical finite implementation supports periodic boundaries only"
            )

    @property
    def lattice_shape(self) -> tuple[int, int, int]:
        """Resolved three-dimensional lattice shape."""
        if isinstance(self.grid_size, int):
            return (self.grid_size,) * 3
        if len(self.grid_size) != 3 or any(not isinstance(size, int) for size in self.grid_size):
            raise ValueError("grid_size must be an integer or a three-integer tuple")
        x, y, z = self.grid_size
        return (x, y, z)


@dataclass(frozen=True)
class ObservationSample:
    """Named observer results sampled from one committed layer."""

    step: int
    values: Mapping[str, Any]


@dataclass(frozen=True)
class RunResult:
    """Summary returned by a native simulation run."""

    initial_step: int
    final_step: int
    samples: tuple[ObservationSample, ...]


def _select_backend(name: str):
    if name == "cpu":
        return np
    try:  # pragma: no cover - depends on optional GPU installation
        import cupy as cp  # type: ignore[import-untyped]

        if cp.cuda.runtime.getDeviceCount() > 0:
            return cp
    except Exception:
        if name == "gpu":
            raise RuntimeError("GPU backend requested but CuPy/CUDA is unavailable") from None
    if name == "gpu":
        raise RuntimeError("GPU backend requested but no CUDA device is available")
    return np


class V37Simulation:
    """High-level finite periodic simulator for the canonical V3.7 action."""

    def __init__(self, config: V37Config | None = None) -> None:
        self.config = config or V37Config()
        self.xp = _select_backend(self.config.backend)
        shape = (3,) + self.config.lattice_shape
        dtype = self.xp.dtype(self.config.dtype)
        psi = self.xp.zeros(shape, dtype=dtype)
        chi = self.xp.zeros(shape, dtype=dtype)
        chi[0] = self.config.chi0
        self.state = V37State(
            psi=psi,
            psi_prev=psi.copy(),
            chi=chi,
            chi_prev=chi.copy(),
        )

    @property
    def backend_name(self) -> str:
        return "cupy" if self.xp.__name__ == "cupy" else "numpy"

    def set_fields(
        self,
        psi: Any,
        chi: Any,
        *,
        psi_velocity: Any | None = None,
        chi_velocity: Any | None = None,
    ) -> None:
        """Set a current state and consistently prepare its previous layer."""
        psi_now = self.xp.asarray(psi, dtype=self.config.dtype)
        chi_now = self.xp.asarray(chi, dtype=self.config.dtype)
        _validate_pair(psi_now, chi_now)
        expected = (3,) + self.config.lattice_shape
        if psi_now.shape != expected:
            raise ValueError(f"fields must have shape {expected}, got {psi_now.shape}")
        psi_v = (
            self.xp.zeros_like(psi_now)
            if psi_velocity is None
            else self.xp.asarray(psi_velocity, dtype=self.config.dtype)
        )
        chi_v = (
            self.xp.zeros_like(chi_now)
            if chi_velocity is None
            else self.xp.asarray(chi_velocity, dtype=self.config.dtype)
        )
        _validate_pair(psi_v, chi_v)
        accel = accelerations(psi_now, chi_now, chi0=self.config.chi0)
        half_dt_sq = 0.5 * self.config.dt**2
        psi_prev = psi_now - self.config.dt * psi_v + half_dt_sq * accel.psi
        chi_prev = chi_now - self.config.dt * chi_v + half_dt_sq * accel.chi
        self.state = V37State(
            psi=psi_now.copy(),
            psi_prev=psi_prev,
            chi=chi_now.copy(),
            chi_prev=chi_prev,
        )

    def set_layers(self, psi: Any, psi_prev: Any, chi: Any, chi_prev: Any) -> None:
        """Set exact current and previous committed layers without reconstruction."""
        state = V37State(
            psi=self.xp.asarray(psi, dtype=self.config.dtype),
            psi_prev=self.xp.asarray(psi_prev, dtype=self.config.dtype),
            chi=self.xp.asarray(chi, dtype=self.config.dtype),
            chi_prev=self.xp.asarray(chi_prev, dtype=self.config.dtype),
        )
        expected = (3,) + self.config.lattice_shape
        if state.psi.shape != expected:
            raise ValueError(f"fields must have shape {expected}, got {state.psi.shape}")
        self.state = V37State(
            psi=state.psi.copy(),
            psi_prev=state.psi_prev.copy(),
            chi=state.chi.copy(),
            chi_prev=state.chi_prev.copy(),
        )

    def load_pattern(self, pattern: Any) -> None:
        """Replace the lattice with a complete canonical ``LatticePattern``."""
        if not hasattr(pattern, "dt") or not hasattr(pattern, "state"):
            raise TypeError("pattern must be a canonical LatticePattern")
        if not np.isclose(float(pattern.dt), self.config.dt, rtol=0.0, atol=1.0e-15):
            raise ValueError("pattern dt must equal the simulation dt")
        prepared = pattern.state()
        self.set_layers(prepared.psi, prepared.psi_prev, prepared.chi, prepared.chi_prev)

    def place(self, pattern: Any, *, mode: Literal["replace", "add"] = "replace") -> None:
        """Place a canonical pattern on the lattice.

        Exact nonlinear patterns such as the Maxwell carrier require
        ``mode='replace'``.  Tangent patterns may be added as perturbations of
        an existing state.
        """
        if mode == "replace":
            self.load_pattern(pattern)
            return
        if mode != "add":
            raise ValueError("mode must be 'replace' or 'add'")
        if not getattr(pattern, "additive", False):
            raise ValueError("this exact pattern cannot be additively superposed")
        if not np.isclose(float(pattern.dt), self.config.dt, rtol=0.0, atol=1.0e-15):
            raise ValueError("pattern dt must equal the simulation dt")
        prepared = pattern.state()
        vacuum_psi = self.xp.zeros_like(self.state.psi)
        vacuum_chi = self.xp.zeros_like(self.state.chi)
        vacuum_chi[0] = self.config.chi0
        self.state = V37State(
            psi=self.state.psi + self.xp.asarray(prepared.psi) - vacuum_psi,
            psi_prev=self.state.psi_prev + self.xp.asarray(prepared.psi_prev) - vacuum_psi,
            chi=self.state.chi + self.xp.asarray(prepared.chi) - vacuum_chi,
            chi_prev=self.state.chi_prev + self.xp.asarray(prepared.chi_prev) - vacuum_chi,
            step=self.state.step,
        )

    def run(
        self,
        steps: int,
        *,
        observers: Mapping[str, Callable[[V37State, float], Any]] | None = None,
        sample_every: int = 1,
        sample_initial: bool = False,
        check_finite_every: int = 1,
    ) -> RunResult:
        """Advance the canonical equations and optionally sample observers."""
        if steps < 0:
            raise ValueError("steps must be nonnegative")
        if sample_every < 1:
            raise ValueError("sample_every must be at least 1")
        if check_finite_every < 1:
            raise ValueError("check_finite_every must be at least 1")
        active = dict(observers or {})
        if any(not callable(observer) for observer in active.values()):
            raise TypeError("every observer must be callable")
        initial_step = self.state.step
        samples: list[ObservationSample] = []
        if active and sample_initial:
            samples.append(
                ObservationSample(
                    self.state.step,
                    {
                        name: observer(self.state, self.config.dt)
                        for name, observer in active.items()
                    },
                )
            )
        for _ in range(steps):
            self.state = centered_step(self.state, self.config.dt, chi0=self.config.chi0)
            elapsed = self.state.step - initial_step
            if elapsed % check_finite_every == 0 or elapsed == steps:
                arrays = (self.state.psi, self.state.psi_prev, self.state.chi, self.state.chi_prev)
                if not all(bool(self.xp.all(self.xp.isfinite(value))) for value in arrays):
                    raise FloatingPointError(
                        f"non-finite native state detected at step {self.state.step}"
                    )
            if active and (elapsed % sample_every == 0 or elapsed == steps):
                samples.append(
                    ObservationSample(
                        self.state.step,
                        {
                            name: observer(self.state, self.config.dt)
                            for name, observer in active.items()
                        },
                    )
                )
        return RunResult(initial_step, self.state.step, tuple(samples))

    def fields(self) -> tuple[np.ndarray, np.ndarray]:
        """Return CPU copies of current Psi and chi."""
        if self.backend_name == "cupy":  # pragma: no cover - optional GPU
            return self.xp.asnumpy(self.state.psi), self.xp.asnumpy(self.state.chi)
        return self.state.psi.copy(), self.state.chi.copy()

    def energy(self) -> float:
        """Return a backward-velocity estimate of the continuous Hamiltonian."""
        psi_v = (self.state.psi - self.state.psi_prev) / self.config.dt
        chi_v = (self.state.chi - self.state.chi_prev) / self.config.dt
        value = hamiltonian(
            self.state.psi,
            self.state.chi,
            psi_v,
            chi_v,
            chi0=self.config.chi0,
        )
        if self.backend_name == "cupy":  # pragma: no cover - optional GPU
            return float(self.xp.asnumpy(value))
        return float(value)
