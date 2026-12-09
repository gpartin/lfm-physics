"""
Compute Backends
================

Auto-detect and provide the best available backend.

Usage::

    from lfm.core.backends import get_backend

    backend = get_backend()       # Auto-detect (GPU if available, else CPU)
    backend = get_backend("cpu")  # Force CPU
    backend = get_backend("gpu")  # Force GPU (raises if unavailable)
"""

from __future__ import annotations

from lfm.core.backends.numpy_backend import NumpyBackend

# Check GPU availability at import time (but don't fail)
try:
    from lfm.core.backends.cupy_backend import CUPY_AVAILABLE, CupyBackend
except ImportError:
    CupyBackend = None  # type: ignore[misc, assignment]
    CUPY_AVAILABLE = False


def _cuda_device_available() -> bool:
    """Return whether CuPy can access at least one CUDA device.

    Importing CuPy only proves that its Python package is installed.  Driver
    mismatches, container isolation, and ``CUDA_VISIBLE_DEVICES`` can still
    leave the process without a usable device.  Auto-selection must not pick
    the GPU backend in those cases.
    """
    if not CUPY_AVAILABLE or CupyBackend is None:
        return False

    try:
        import cupy as cp

        return bool(cp.cuda.runtime.getDeviceCount())
    except Exception:  # CuPy exposes several driver/runtime exception types.
        return False


def get_backend(preference: str = "auto") -> NumpyBackend:
    """Get a compute backend instance.

    Parameters
    ----------
    preference : str
        One of 'auto', 'cpu', 'gpu'.
        - 'auto': Use GPU if CuPy is available, else CPU.
        - 'cpu': Always use NumPy (CPU).
        - 'gpu': Use CuPy (GPU). Raises ImportError if unavailable.

    Returns
    -------
    Backend
        A NumpyBackend or CupyBackend instance.

    Raises
    ------
    ImportError
        If preference='gpu' but CuPy is not installed.
    ValueError
        If preference is not recognized.
    """
    preference = preference.lower()

    if preference == "cpu":
        return NumpyBackend()

    if preference == "gpu":
        if not CUPY_AVAILABLE or CupyBackend is None:
            raise ImportError("CuPy not installed. Install with: pip install lfm-physics[gpu]")
        if not _cuda_device_available():
            raise RuntimeError("CuPy is installed, but no usable CUDA device is available")
        return CupyBackend()  # type: ignore[return-value]

    if preference == "auto":
        if _cuda_device_available():
            return CupyBackend()  # type: ignore[return-value]
        return NumpyBackend()

    if preference == "remote":
        from lfm.core.backends.remote_backend import RemoteBackend

        return RemoteBackend()  # type: ignore[return-value]

    raise ValueError(
        f"Unknown backend preference '{preference}'. Use 'auto', 'cpu', 'gpu', or 'remote'."
    )


def gpu_available() -> bool:
    """Check whether CuPy and a usable CUDA device are available."""
    return _cuda_device_available()


__all__ = ["get_backend", "gpu_available", "NumpyBackend"]
