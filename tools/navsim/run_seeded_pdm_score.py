#!/usr/bin/env python3
"""Seed the runtime, execute DiffusionDrive PDM scoring, and record runtime data."""

from __future__ import annotations

import argparse
import json
import os
import random
import runpy
import sys
import time
from pathlib import Path


def parse_args() -> tuple[argparse.Namespace, list[str]]:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--upstream-root", required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--runtime-metadata", required=True)
    return parser.parse_known_args()


def main() -> int:
    args, upstream_args = parse_args()
    if upstream_args and upstream_args[0] == "--":
        upstream_args = upstream_args[1:]

    upstream_root = Path(args.upstream_root).expanduser().resolve()
    upstream_entrypoint = upstream_root / "navsim/planning/script/run_pdm_score.py"
    if not upstream_entrypoint.is_file():
        raise FileNotFoundError(f"DiffusionDrive PDM entrypoint not found: {upstream_entrypoint}")

    os.environ["PYTHONHASHSEED"] = str(args.seed)
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    random.seed(args.seed)

    import numpy as np
    import torch

    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.use_deterministic_algorithms(True, warn_only=True)

    sys.path.insert(0, str(upstream_root))
    sys.argv = [str(upstream_entrypoint), *upstream_args]
    os.chdir(upstream_root)

    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()

    start_time = time.perf_counter()
    succeeded = False
    try:
        try:
            runpy.run_path(str(upstream_entrypoint), run_name="__main__")
            succeeded = True
        except SystemExit as error:
            if error.code not in (None, 0):
                raise
            succeeded = True
    finally:
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        elapsed_seconds = time.perf_counter() - start_time
        metadata = {
            "seed": args.seed,
            "succeeded": succeeded,
            "elapsed_seconds": elapsed_seconds,
            "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
            "cublas_workspace_config": os.environ["CUBLAS_WORKSPACE_CONFIG"],
            "torch_version": torch.__version__,
            "cuda_build": torch.version.cuda,
            "deterministic_algorithms": torch.are_deterministic_algorithms_enabled(),
            "cudnn_benchmark": torch.backends.cudnn.benchmark,
            "cudnn_deterministic": torch.backends.cudnn.deterministic,
            "peak_cuda_memory_allocated_bytes": (
                torch.cuda.max_memory_allocated() if torch.cuda.is_available() else 0
            ),
            "peak_cuda_memory_reserved_bytes": (
                torch.cuda.max_memory_reserved() if torch.cuda.is_available() else 0
            ),
        }
        metadata_path = Path(args.runtime_metadata).expanduser()
        metadata_path.parent.mkdir(parents=True, exist_ok=True)
        metadata_path.write_text(
            json.dumps(metadata, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
