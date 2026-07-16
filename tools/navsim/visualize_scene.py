#!/usr/bin/env python3
"""Render one NAVSIM scene with history, ground truth, and optional prediction."""

from __future__ import annotations

import argparse
import csv
import json
import os
import random
import sys
from pathlib import Path

import numpy as np

REPOSITORY_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPOSITORY_ROOT))
sys.path.insert(0, str(REPOSITORY_ROOT / "src"))

from e2e.visualization import render_scene_overview  # noqa: E402
from integrations.navsim import NavsimSceneAdapter  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--upstream-root", required=True)
    parser.add_argument("--data-root", required=True)
    parser.add_argument("--map-root", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--token")
    parser.add_argument("--prediction-npy")
    parser.add_argument("--prediction-label")
    parser.add_argument("--diffusiondrive-checkpoint")
    parser.add_argument("--diffusiondrive-anchors")
    parser.add_argument("--diffusiondrive-backbone")
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--gpu-id", default="0")
    parser.add_argument("--metrics-json")
    parser.add_argument(
        "--pdm-csv",
        help="Optional NAVSIM PDM result CSV; numeric values for the token are shown.",
    )
    return parser.parse_args()


def _seed_runtime(seed: int) -> None:
    os.environ["PYTHONHASHSEED"] = str(seed)
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    random.seed(seed)
    np.random.seed(seed)

    import torch

    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.use_deterministic_algorithms(True, warn_only=True)


def _compute_diffusiondrive_prediction(
    *,
    checkpoint: Path,
    anchors: Path,
    backbone: Path,
    agent_input: object,
    seed: int,
) -> np.ndarray:
    _seed_runtime(seed)

    from navsim.agents.diffusiondrive.transfuser_agent import TransfuserAgent
    from navsim.agents.diffusiondrive.transfuser_config import TransfuserConfig

    config = TransfuserConfig(
        bkb_path=str(backbone),
        plan_anchor_path=str(anchors),
    )
    agent = TransfuserAgent(
        config=config,
        lr=6e-4,
        checkpoint_path=str(checkpoint),
    )
    agent.initialize()
    return np.asarray(agent.compute_trajectory(agent_input).poses, dtype=np.float32)


def _load_pdm_metrics(csv_path: Path, token: str) -> dict[str, float]:
    with csv_path.expanduser().open(encoding="utf-8", newline="") as csv_file:
        for row in csv.DictReader(csv_file):
            row_token = row.get("token") or row.get("scene_token")
            if row_token != token:
                continue
            metrics: dict[str, float] = {}
            for name, value in row.items():
                if (
                    not name
                    or name in {"token", "scene_token"}
                    or value in {None, ""}
                ):
                    continue
                try:
                    metrics[name] = float(value)
                except ValueError:
                    continue
            return metrics
    raise ValueError(f"Token {token!r} was not found in {csv_path}")


def main() -> int:
    args = parse_args()
    os.environ["CUDA_VISIBLE_DEVICES"] = str(args.gpu_id)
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

    prediction: np.ndarray | None = None
    prediction_label = "Prediction"
    if args.prediction_npy:
        prediction = np.load(Path(args.prediction_npy).expanduser())
        prediction_label = args.prediction_label or Path(args.prediction_npy).stem
    elif any(
        (
            args.diffusiondrive_checkpoint,
            args.diffusiondrive_anchors,
            args.diffusiondrive_backbone,
        )
    ):
        required = {
            "--diffusiondrive-checkpoint": args.diffusiondrive_checkpoint,
            "--diffusiondrive-anchors": args.diffusiondrive_anchors,
            "--diffusiondrive-backbone": args.diffusiondrive_backbone,
        }
        missing = [name for name, value in required.items() if not value]
        if missing:
            raise ValueError("Missing prediction arguments: " + ", ".join(missing))
        prediction = _compute_diffusiondrive_prediction(
            checkpoint=Path(args.diffusiondrive_checkpoint).expanduser(),
            anchors=Path(args.diffusiondrive_anchors).expanduser(),
            backbone=Path(args.diffusiondrive_backbone).expanduser(),
            agent_input=scene.get_agent_input(),
            seed=args.seed,
        )
        prediction_label = args.prediction_label or f"DiffusionDrive seed={args.seed}"

    metrics: dict[str, float] = {}
    if args.pdm_csv:
        metrics.update(_load_pdm_metrics(Path(args.pdm_csv), token))
    if args.metrics_json:
        metrics.update(
            json.loads(
                Path(args.metrics_json).expanduser().read_text(encoding="utf-8")
            )
        )
    output_dir.mkdir(parents=True, exist_ok=True)
    if prediction is not None:
        np.save(output_dir / f"{token}.prediction.npy", prediction)
    payload = render_scene_overview(
        batch,
        output_dir / f"{token}.png",
        prediction=prediction,
        prediction_label=prediction_label,
        metrics=metrics or None,
        title=f"NAVSIM · {token}",
    )
    print(json.dumps(payload, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
