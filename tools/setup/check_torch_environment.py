#!/usr/bin/env python3
"""Validate the pinned platform PyTorch environment without training a model."""

from __future__ import annotations

import argparse
import json
import platform
import sys
from pathlib import Path
from time import perf_counter


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--expected-torch", default="2.5.1")
    parser.add_argument("--expected-cuda", default="12.1")
    parser.add_argument("--expected-gpus", type=int)
    parser.add_argument("--expected-gpu-name")
    parser.add_argument("--skip-gpu-math", action="store_true")
    parser.add_argument("--output")
    args = parser.parse_args()
    if (args.expected_gpus is None) != (args.expected_gpu_name is None):
        parser.error("--expected-gpus and --expected-gpu-name must be provided together")
    return args


def _version_without_build(value: str) -> str:
    return value.split("+", maxsplit=1)[0]


def _progress(message: str) -> None:
    print(f"[torch-check] {message}", file=sys.stderr, flush=True)


def _hardware_profile(devices: list[dict]) -> str:
    names = [device["name"].lower() for device in devices]
    if len(names) == 10 and all("rtx 3090" in name for name in names):
        return "10x-rtx-3090"
    if len(names) == 8 and all("rtx 4090" in name for name in names):
        return "8x-rtx-4090"
    return "unregistered"


def main() -> int:
    args = parse_args()

    _progress("importing PyTorch")
    import torch

    actual_torch = _version_without_build(torch.__version__)
    if actual_torch != args.expected_torch:
        raise RuntimeError(
            f"expected torch {args.expected_torch}, got {torch.__version__}"
        )
    if torch.version.cuda != args.expected_cuda:
        raise RuntimeError(
            f"expected torch CUDA {args.expected_cuda}, got {torch.version.cuda}"
        )
    if not torch.cuda.is_available():
        raise RuntimeError("torch.cuda.is_available() is false")
    if args.expected_gpus is not None and torch.cuda.device_count() != args.expected_gpus:
        raise RuntimeError(
            f"expected {args.expected_gpus} visible GPUs, got {torch.cuda.device_count()}"
        )

    devices = []
    for index in range(torch.cuda.device_count()):
        properties = torch.cuda.get_device_properties(index)
        if (
            args.expected_gpu_name is not None
            and args.expected_gpu_name.lower() not in properties.name.lower()
        ):
            raise RuntimeError(
                f"GPU {index} is {properties.name!r}, expected {args.expected_gpu_name!r}"
            )
        devices.append(
            {
                "index": index,
                "name": properties.name,
                "compute_capability": [properties.major, properties.minor],
                "total_memory_mib": round(properties.total_memory / 1024**2),
            }
        )

    _progress(f"detected {len(devices)} visible GPU(s); profile={_hardware_profile(devices)}")
    cpu_left = torch.arange(16, dtype=torch.float32).reshape(4, 4)
    cpu_right = torch.eye(4, dtype=torch.float32)
    if not torch.equal(cpu_left @ cpu_right, cpu_left):
        raise RuntimeError("CPU matrix multiplication produced an unexpected result")

    gpu_math = {"status": "skipped"}
    if not args.skip_gpu_math:
        start_time = perf_counter()
        gpu_left = torch.arange(4096, dtype=torch.float32, device="cuda:0").reshape(64, 64)
        gpu_right = torch.eye(64, dtype=torch.float32, device="cuda:0")
        gpu_result = gpu_left @ gpu_right
        torch.cuda.synchronize(0)
        if not torch.equal(gpu_result.cpu(), gpu_left.cpu()):
            raise RuntimeError("GPU matrix multiplication produced an unexpected result")
        gpu_math = {
            "status": "passed",
            "device": 0,
            "latency_ms": (perf_counter() - start_time) * 1000.0,
        }

    report = {
        "status": "passed",
        "python": platform.python_version(),
        "torch": torch.__version__,
        "torch_cuda": torch.version.cuda,
        "cudnn": torch.backends.cudnn.version(),
        "nccl": list(torch.cuda.nccl.version()),
        "arch_list": torch.cuda.get_arch_list(),
        "hardware_profile": _hardware_profile(devices),
        "expectation_mode": (
            "explicit" if args.expected_gpus is not None else "auto-detect"
        ),
        "devices": devices,
        "cpu_math": "passed",
        "gpu_math": gpu_math,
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
