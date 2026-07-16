#!/usr/bin/env python3
"""Load one real NAVSIM scene and print a compact DrivingBatch V1 summary."""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

REPOSITORY_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPOSITORY_ROOT))
sys.path.insert(0, str(REPOSITORY_ROOT / "src"))

from e2e.core import describe_driving_batch  # noqa: E402
from integrations.navsim import NavsimSceneAdapter  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--upstream-root", required=True)
    parser.add_argument("--data-root", required=True)
    parser.add_argument("--map-root", required=True)
    parser.add_argument("--token")
    parser.add_argument(
        "--camera-history",
        choices=("none", "current", "all"),
        default="current",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    upstream_root = Path(args.upstream_root).expanduser().resolve()
    data_root = Path(args.data_root).expanduser().resolve()
    map_root = Path(args.map_root).expanduser().resolve()
    sys.path.insert(0, str(upstream_root))
    os.environ["OPENSCENE_DATA_ROOT"] = str(data_root)
    os.environ["NUPLAN_MAPS_ROOT"] = str(map_root)

    from navsim.common.dataclasses import SceneFilter, SensorConfig
    from navsim.common.dataloader import SceneLoader

    if args.camera_history == "none":
        sensor_config = SensorConfig.build_no_sensors()
    elif args.camera_history == "all":
        sensor_config = SensorConfig.build_all_sensors(True)
    else:
        sensor_config = SensorConfig.build_all_sensors([3])

    scene_filter = SceneFilter(
        num_history_frames=4,
        num_future_frames=10,
        max_scenes=1,
        tokens=[args.token] if args.token else None,
    )
    loader = SceneLoader(
        data_root / "navsim_logs/mini",
        data_root / "sensor_blobs/mini",
        scene_filter,
        sensor_config,
    )
    if not loader.tokens:
        raise RuntimeError("No NAVSIM scene matched the requested filter")

    token = args.token or loader.tokens[0]
    batch = NavsimSceneAdapter().convert(loader.get_scene_from_token(token))
    print(json.dumps(describe_driving_batch(batch), indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
