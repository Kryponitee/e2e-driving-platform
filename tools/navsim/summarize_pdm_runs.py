#!/usr/bin/env python3
"""Create a JSON reproducibility report from repeated NAVSIM PDM runs."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPOSITORY_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPOSITORY_ROOT / "src"))

from e2e.evaluation.reproducibility import summarize_pdm_runs  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--run",
        action="append",
        required=True,
        metavar="LABEL|CSV|METADATA",
    )
    parser.add_argument("--output", required=True)
    parser.add_argument("--tolerance", type=float, default=0.0)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    runs: list[tuple[str, Path, Path]] = []
    for run_specification in args.run:
        parts = run_specification.split("|", maxsplit=2)
        if len(parts) != 3:
            raise ValueError(f"Invalid --run value: {run_specification}")
        label, csv_path, metadata_path = parts
        runs.append((label, Path(csv_path), Path(metadata_path)))

    summary = summarize_pdm_runs(runs, tolerance=args.tolerance)
    output_path = Path(args.output).expanduser()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        json.dumps(summary, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return 0 if summary["reproducible_within_tolerance"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
