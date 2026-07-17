#!/usr/bin/env python3
"""Run both BaseEncoder V1 reference implementations on one real NAVSIM scene."""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

REPOSITORY_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPOSITORY_ROOT))
sys.path.insert(0, str(REPOSITORY_ROOT / "src"))

from e2e.core import (  # noqa: E402
    build_encoder_input,
    describe_encoder_input,
    describe_scene_representation,
)
from e2e.models.encoders import (  # noqa: E402
    CameraStatisticsEncoder,
    EgoHistoryEncoder,
    run_encoder,
)
from integrations.navsim import NavsimSceneAdapter  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--upstream-root", required=True)
    parser.add_argument("--data-root", required=True)
    parser.add_argument("--map-root", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--token")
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
    batch = NavsimSceneAdapter().convert(loader.get_scene_from_token(token))
    inputs = build_encoder_input(batch)
    outputs = {
        encoder.name: describe_scene_representation(run_encoder(encoder, inputs))
        for encoder in (EgoHistoryEncoder(), CameraStatisticsEncoder())
    }
    summary = {
        "token": token,
        "encoder_input": describe_encoder_input(inputs),
        "encoders": outputs,
        "switching_proof": {
            "shared_input_type": type(inputs).__name__,
            "shared_runner": "e2e.models.encoders.run_encoder",
            "encoder_names": list(outputs),
        },
    }

    output_dir.mkdir(parents=True, exist_ok=True)
    summary_path = output_dir / f"{token}.base_encoder_v1.json"
    summary_path.write_text(
        json.dumps(summary, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    summary["artifact"] = str(summary_path)
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
