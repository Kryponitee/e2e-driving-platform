#!/usr/bin/env python3
"""Check NAVSIM data, maps, and DiffusionDrive assets."""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

REPOSITORY_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPOSITORY_ROOT / "src"))

from e2e.data.navsim_integrity import check_navsim_dataset  # noqa: E402


def _path_argument(value: str | None) -> Path | None:
    return Path(value).expanduser() if value else None


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data-root",
        default=os.environ.get("NAVSIM_DATA_ROOT"),
        help="NAVSIM root containing navsim_logs/ and sensor_blobs/",
    )
    parser.add_argument(
        "--map-root",
        default=os.environ.get("NUPLAN_MAP_ROOT"),
        help="nuPlan map directory containing nuplan-maps-v1.0.json",
    )
    parser.add_argument("--split", default="mini")
    parser.add_argument("--expected-logs", type=int, default=64)
    parser.add_argument("--expected-sensor-scenarios", type=int, default=64)
    parser.add_argument(
        "--checkpoint",
        default=os.environ.get("DIFFUSIONDRIVE_CHECKPOINT"),
    )
    parser.add_argument(
        "--anchors",
        default=os.environ.get("DIFFUSIONDRIVE_ANCHORS"),
    )
    parser.add_argument(
        "--require-assets",
        action="store_true",
        help="Fail when checkpoint or anchor paths are not provided",
    )
    args = parser.parse_args()
    if not args.data_root:
        parser.error("--data-root or NAVSIM_DATA_ROOT is required")
    if not args.map_root:
        parser.error("--map-root or NUPLAN_MAP_ROOT is required")
    return args


def main() -> int:
    args = parse_args()
    report = check_navsim_dataset(
        data_root=Path(args.data_root),
        map_root=Path(args.map_root),
        split=args.split,
        expected_logs=args.expected_logs,
        expected_sensor_scenarios=args.expected_sensor_scenarios,
        checkpoint=_path_argument(args.checkpoint),
        anchors=_path_argument(args.anchors),
        require_assets=args.require_assets,
    )
    print(json.dumps(report.to_dict(), indent=2, ensure_ascii=False))
    return 0 if report.passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
