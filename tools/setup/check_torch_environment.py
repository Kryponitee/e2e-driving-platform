#!/usr/bin/env python3
"""Validate the pinned platform PyTorch environment without training a model."""

from __future__ import annotations

import argparse
import json
import platform
from pathlib import Path
from time import perf_counter


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--expected-torch", default="2.5.1")
    parser.add_argument("--expected-cuda", default="12.1")
    parser.add_argument("--expected-gpus", type=int, required=True)
    parser.add_argument("--expected-gpu-name", required=True)
    parser.add_argument("--skip-gpu-math", action="store_true")
    parser.add_argument("--output")
    return parser.parse_args()


def _version_without_build(value: str) -> str:
    return value.split("+", maxsplit=1)[0]


def main() -> int:
    args = parse_args()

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
    if torch.cuda.device_count() != args.expected_gpus:
        raise RuntimeError(
            f"expected {args.expected_gpus} visible GPUs, got {torch.cuda.device_count()}"
        )

    devices = []
    for index in range(torch.cuda.device_count()):
        properties = torch.cuda.get_device_properties(index)
        if args.expected_gpu_name.lower() not in properties.name.lower():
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
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
