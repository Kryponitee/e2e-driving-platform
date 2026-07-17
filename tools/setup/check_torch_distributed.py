#!/usr/bin/env python3
"""Run a tiny NCCL all-reduce under torchrun to validate intra-node communication."""

from __future__ import annotations

import json
import os
from datetime import timedelta


def main() -> int:
    import torch
    import torch.distributed as dist

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for the NCCL smoke test")
    world_size = int(os.environ["WORLD_SIZE"])
    rank = int(os.environ["RANK"])
    local_rank = int(os.environ["LOCAL_RANK"])
    if world_size < 2:
        raise RuntimeError("launch with at least two processes")

    torch.cuda.set_device(local_rank)
    dist.init_process_group(
        backend="nccl",
        timeout=timedelta(seconds=60),
    )
    value = torch.tensor([float(rank + 1)], device=f"cuda:{local_rank}")
    dist.all_reduce(value, op=dist.ReduceOp.SUM)
    torch.cuda.synchronize(local_rank)
    expected = world_size * (world_size + 1) / 2
    if value.item() != expected:
        raise RuntimeError(f"all-reduce expected {expected}, got {value.item()}")

    report = {
        "status": "passed",
        "backend": dist.get_backend(),
        "world_size": world_size,
        "rank": rank,
        "local_rank": local_rank,
        "device": torch.cuda.get_device_name(local_rank),
        "all_reduce_result": value.item(),
    }
    print(json.dumps(report, ensure_ascii=False), flush=True)
    dist.destroy_process_group()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
