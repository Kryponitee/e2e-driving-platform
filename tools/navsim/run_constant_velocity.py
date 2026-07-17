#!/usr/bin/env python3
"""Run the platform ConstantVelocityPlanner on one real NAVSIM scene."""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np

REPOSITORY_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPOSITORY_ROOT))
sys.path.insert(0, str(REPOSITORY_ROOT / "src"))

from e2e.core import (  # noqa: E402
    build_planner_input,
    describe_planner_input,
    describe_trajectory_set,
)
from e2e.models.planners import ConstantVelocityPlanner, run_planner  # noqa: E402
from e2e.visualization import render_scene_overview  # noqa: E402
from integrations.navsim import NavsimSceneAdapter  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--upstream-root", required=True)
    parser.add_argument("--data-root", required=True)
    parser.add_argument("--map-root", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--token")
    parser.add_argument("--future-steps", type=int)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    upstream_root = Path(args.upstream_root).expanduser().resolve()
    data_root = Path(args.data_root).expanduser().resolve()
    map_root = Path(args.map_root).expanduser().resolve()
    output_dir = Path(args.output_dir).expanduser().resolve()
    sys.path.insert(0, str(upstream_root))
    os.environ["OPENSCENE_DATA_ROOT"] = str(data_root)
    os.environ["NUPLAN_MAPS_ROOT"] = str(map_root)

    from navsim.common.dataclasses import SceneFilter, SensorConfig
    from navsim.common.dataloader import SceneLoader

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
        SensorConfig.build_all_sensors([3]),
    )
    if not loader.tokens:
        raise RuntimeError("No NAVSIM scene matched the requested filter")

    token = args.token or loader.tokens[0]
    scene = loader.get_scene_from_token(token)
    batch = NavsimSceneAdapter().convert(scene)
    planner_input = build_planner_input(batch, future_steps=args.future_steps)
    output = run_planner(ConstantVelocityPlanner(), planner_input)

    output_dir.mkdir(parents=True, exist_ok=True)
    prediction_path = output_dir / f"{token}.prediction.npy"
    summary_path = output_dir / f"{token}.trajectory_set.json"
    image_path = output_dir / f"{token}.png"
    np.save(prediction_path, output.selected_trajectories()[0])
    render_scene_overview(
        batch,
        image_path,
        prediction=output.selected_trajectories()[0],
        prediction_label=output.metadata[0]["planner_name"],
        title=f"NAVSIM · {token}",
    )
    summary = {
        "planner_input": describe_planner_input(planner_input),
        "trajectory_set": describe_trajectory_set(output),
        "artifacts": {
            "prediction": str(prediction_path),
            "trajectory_set": str(summary_path),
            "visualization": str(image_path),
            "visualization_data": str(image_path.with_suffix(".json")),
        },
    }
    summary_path.write_text(
        json.dumps(summary, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
