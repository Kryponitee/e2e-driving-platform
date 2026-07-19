#!/usr/bin/env python3
"""Run the deterministic synthetic Planner tiny-overfit acceptance task."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from e2e.training import run_tiny_overfit


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint-dir", required=True)
    parser.add_argument("--output", required=True, help="JSON acceptance report")
    parser.add_argument("--epochs", type=int, default=120)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--samples", type=int, default=8)
    parser.add_argument("--learning-rate", type=float, default=0.02)
    parser.add_argument("--loss-ratio-threshold", type=float, default=0.05)
    parser.add_argument("--device", default="cpu")
    parser.add_argument(
        "--progress-every",
        type=int,
        default=10,
        help="print validation loss every N epochs (default: 10)",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if args.progress_every <= 0:
        raise ValueError("--progress-every must be positive")

    def report_progress(epoch: int, total_epochs: int, validation_loss: float) -> None:
        if epoch == 1 or epoch % args.progress_every == 0 or epoch == total_epochs:
            print(
                f"[tiny-overfit] epoch {epoch:03d}/{total_epochs:03d} "
                f"validation_loss={validation_loss:.8f}",
                file=sys.stderr,
                flush=True,
            )

    print(
        f"[tiny-overfit] starting samples={args.samples} epochs={args.epochs} "
        f"device={args.device}",
        file=sys.stderr,
        flush=True,
    )
    result = run_tiny_overfit(
        args.checkpoint_dir,
        epochs=args.epochs,
        seed=args.seed,
        samples=args.samples,
        learning_rate=args.learning_rate,
        loss_ratio_threshold=args.loss_ratio_threshold,
        device=args.device,
        progress_callback=report_progress,
    )
    serialized = json.dumps(result.to_dict(), ensure_ascii=False, indent=2)
    output_path = Path(args.output).expanduser().resolve()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(serialized + "\n", encoding="utf-8")
    print(serialized)
    print(
        f"[tiny-overfit] {result.status.upper()} report={output_path}",
        file=sys.stderr,
        flush=True,
    )
    return 0 if result.status == "passed" else 1


if __name__ == "__main__":
    raise SystemExit(main())
