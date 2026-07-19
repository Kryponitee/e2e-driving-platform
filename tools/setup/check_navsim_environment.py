#!/usr/bin/env python3
"""Validate the independent NAVSIM environment and pinned source checkout."""

from __future__ import annotations

import argparse
import importlib
import json
import platform
import subprocess
import sys
from pathlib import Path

EXPECTED_PYTHON = (3, 10)
EXPECTED_TORCH = "2.5.1"
EXPECTED_CUDA = "12.1"
PINNED_UPSTREAM_COMMIT = "9b52ed0ec06b073d82d6f392ab084c7b301c8681"


def _progress(message: str) -> None:
    print(f"[navsim-check] {message}", file=sys.stderr, flush=True)


def _version_without_build(value: str) -> str:
    return value.split("+", maxsplit=1)[0]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--upstream-root", type=Path, required=True)
    parser.add_argument("--require-gpu", action="store_true")
    parser.add_argument("--output")
    return parser.parse_args()


def _git_head(path: Path) -> str:
    if (path / ".git").is_dir():
        completed = subprocess.run(
            ["git", "-C", str(path), "rev-parse", "HEAD"],
            check=True,
            capture_output=True,
            text=True,
        )
        return completed.stdout.strip()
    marker = path / ".e2e-pinned-commit"
    if marker.is_file():
        return marker.read_text(encoding="utf-8").strip()
    raise RuntimeError(f"upstream root has no Git metadata or revision marker: {path}")


def main() -> int:
    args = parse_args()
    upstream_root = args.upstream_root.expanduser().resolve()
    if sys.version_info[:2] != EXPECTED_PYTHON:
        raise RuntimeError(
            f"expected Python {EXPECTED_PYTHON[0]}.{EXPECTED_PYTHON[1]}, "
            f"got {platform.python_version()}"
        )
    if not (upstream_root / "navsim").is_dir():
        raise RuntimeError(f"NAVSIM source package is missing under {upstream_root}")
    head = _git_head(upstream_root)
    if head != PINNED_UPSTREAM_COMMIT:
        raise RuntimeError(f"expected upstream commit {PINNED_UPSTREAM_COMMIT}, got {head}")

    _progress("importing PyTorch and CUDA metadata")
    import torch
    import torchvision

    if _version_without_build(torch.__version__) != EXPECTED_TORCH:
        raise RuntimeError(f"expected torch {EXPECTED_TORCH}, got {torch.__version__}")
    if torch.version.cuda != EXPECTED_CUDA:
        raise RuntimeError(f"expected torch CUDA {EXPECTED_CUDA}, got {torch.version.cuda}")
    if args.require_gpu and not torch.cuda.is_available():
        raise RuntimeError("--require-gpu was set but torch.cuda.is_available() is false")

    _progress("importing NAVSIM and common data/evaluation dependencies")
    sys.path.insert(0, str(upstream_root))
    module_names = [
        "navsim",
        "nuplan",
        "numpy",
        "pandas",
        "pyarrow",
        "geopandas",
        "shapely",
        "hydra",
        "cv2",
        "PIL",
        "matplotlib",
        "pytorch_lightning",
        "timm",
        "ray",
    ]
    modules = {name: importlib.import_module(name) for name in module_names}
    from navsim.common.dataclasses import SceneFilter, SensorConfig
    from navsim.common.dataloader import SceneLoader

    navsim_path = Path(modules["navsim"].__file__).resolve()
    if upstream_root not in navsim_path.parents:
        raise RuntimeError(
            f"navsim resolved to {navsim_path}, not the pinned checkout {upstream_root}"
        )

    report = {
        "status": "passed",
        "environment": "e2e-navsim",
        "python": platform.python_version(),
        "torch": torch.__version__,
        "torchvision": torchvision.__version__,
        "torch_cuda": torch.version.cuda,
        "cuda_available": torch.cuda.is_available(),
        "visible_gpus": torch.cuda.device_count(),
        "upstream_root": str(upstream_root),
        "upstream_commit": head,
        "upstream_mode": (
            "git" if (upstream_root / ".git").is_dir() else "verified-archive"
        ),
        "navsim_module": str(navsim_path),
        "imports": sorted(modules),
        "symbols": [SceneFilter.__name__, SensorConfig.__name__, SceneLoader.__name__],
        "scope": {
            "diffusiondrive_model_dependencies": False,
            "member_paper_checkout_linked": False,
        },
    }
    serialized = json.dumps(report, indent=2, ensure_ascii=False)
    if args.output:
        output_path = Path(args.output).expanduser().resolve()
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(serialized + "\n", encoding="utf-8")
    print(serialized)
    _progress("PASSED")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
