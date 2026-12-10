"""Small reproducible native-step benchmark; not a physics validation."""

from __future__ import annotations

import argparse
import json
import platform
import time

import numpy as np

import lfm


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--size", type=int, default=16)
    parser.add_argument("--steps", type=int, default=20)
    parser.add_argument("--backend", choices=("cpu", "gpu"), default="cpu")
    args = parser.parse_args()
    simulation = lfm.Simulation(
        lfm.SimulationConfig(grid_size=args.size, dt=0.001, backend=args.backend)
    )
    started = time.perf_counter()
    simulation.run(args.steps)
    elapsed = time.perf_counter() - started
    payload = {
        "package_version": lfm.__version__,
        "python": platform.python_version(),
        "numpy": np.__version__,
        "backend": simulation.backend_name,
        "grid_size": args.size,
        "steps": args.steps,
        "seconds": elapsed,
        "site_steps_per_second": args.size**3 * args.steps / elapsed,
    }
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
