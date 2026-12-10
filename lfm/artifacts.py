"""Safe checkpoints and checksummed evidence bundles.

Only JSON and NumPy NPZ files with ``allow_pickle=False`` are used.  Loading a
bundle never executes serialized Python objects.
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
import os
import platform
import tempfile
from collections.abc import Mapping
from contextlib import suppress
from pathlib import Path
from typing import Any

import numpy as np

from lfm.v37 import V37Config, V37State


def _numpy(value: Any) -> np.ndarray:
    module = type(value).__module__.split(".", 1)[0]
    if module == "cupy":  # pragma: no cover - optional GPU path
        import cupy as cp  # type: ignore[import-untyped]

        return cp.asnumpy(value)
    return np.asarray(value)


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _json_value(value: Any) -> Any:
    if dataclasses.is_dataclass(value):
        return {
            field.name: _json_value(getattr(value, field.name))
            for field in dataclasses.fields(value)
        }
    if isinstance(value, Mapping):
        return {str(key): _json_value(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return [_json_value(item) for item in value]
    if isinstance(value, complex):
        return {"real": value.real, "imag": value.imag}
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, float) and not np.isfinite(value):
        raise ValueError("evidence JSON cannot contain NaN or infinity")
    return value


def _atomic_json(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    handle, temporary = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(handle, "w", encoding="utf-8", newline="\n") as stream:
            json.dump(_json_value(payload), stream, indent=2, sort_keys=True, allow_nan=False)
            stream.write("\n")
        os.replace(temporary, path)
    except Exception:
        with suppress(FileNotFoundError):
            os.unlink(temporary)
        raise


def save_checkpoint(path: str | Path, state: V37State, config: V37Config) -> Path:
    """Atomically save an exact two-layer state plus its numerical config."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    handle, temporary = tempfile.mkstemp(
        prefix=f".{target.name}.", suffix=".npz", dir=target.parent
    )
    os.close(handle)
    metadata = {
        "schema_version": "1.0.0",
        "step": state.step,
        "config": dataclasses.asdict(config),
    }
    try:
        np.savez_compressed(
            temporary,
            psi=_numpy(state.psi),
            psi_prev=_numpy(state.psi_prev),
            chi=_numpy(state.chi),
            chi_prev=_numpy(state.chi_prev),
            metadata=np.asarray(json.dumps(metadata, sort_keys=True)),
        )
        os.replace(temporary, target)
    except Exception:
        with suppress(FileNotFoundError):
            os.unlink(temporary)
        raise
    return target


def load_checkpoint(path: str | Path) -> tuple[V37State, V37Config]:
    """Load a safe NPZ checkpoint and validate every native array."""
    with np.load(Path(path), allow_pickle=False) as archive:
        required = {"psi", "psi_prev", "chi", "chi_prev", "metadata"}
        if set(archive.files) != required:
            raise ValueError("checkpoint members do not match the safe schema")
        metadata = json.loads(str(archive["metadata"].item()))
        if metadata.get("schema_version") != "1.0.0":
            raise ValueError("unsupported checkpoint schema")
        config_data = metadata["config"]
        if isinstance(config_data.get("grid_size"), list):
            config_data["grid_size"] = tuple(config_data["grid_size"])
        config = V37Config(**config_data)
        state = V37State(
            archive["psi"].copy(),
            archive["psi_prev"].copy(),
            archive["chi"].copy(),
            archive["chi_prev"].copy(),
            int(metadata["step"]),
        )
    if state.psi.shape != (3,) + config.lattice_shape:
        raise ValueError("checkpoint field shape disagrees with configuration")
    return state, config


def write_evidence_bundle(
    directory: str | Path,
    *,
    derivation: Mapping[str, Any],
    configuration: Mapping[str, Any],
    results: Mapping[str, Any],
    arrays: Mapping[str, Any] | None = None,
) -> Path:
    """Write a provenance record and SHA-256 manifest to a new directory."""
    root = Path(directory)
    root.mkdir(parents=True, exist_ok=True)
    if any(root.iterdir()):
        raise FileExistsError("evidence bundle directory must be empty")
    _atomic_json(root / "derivation.json", derivation)
    _atomic_json(root / "configuration.json", configuration)
    _atomic_json(root / "results.json", results)
    if arrays:
        array_payload = {key: _numpy(value) for key, value in arrays.items()}
        np.savez_compressed(root / "arrays.npz", **array_payload)  # type: ignore[arg-type]
    environment = {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "numpy": np.__version__,
    }
    _atomic_json(root / "environment.json", environment)
    manifest_files = sorted(path for path in root.iterdir() if path.name != "manifest.json")
    manifest = {
        "schema_version": "1.0.0",
        "files": {path.name: sha256_file(path) for path in manifest_files},
    }
    _atomic_json(root / "manifest.json", manifest)
    return root


def verify_evidence_bundle(directory: str | Path) -> bool:
    root = Path(directory)
    manifest = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
    if manifest.get("schema_version") != "1.0.0":
        return False
    expected = manifest.get("files", {})
    actual_names = {path.name for path in root.iterdir() if path.name != "manifest.json"}
    if actual_names != set(expected):
        return False
    return all(sha256_file(root / name) == digest for name, digest in expected.items())
