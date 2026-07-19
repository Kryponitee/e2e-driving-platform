#!/usr/bin/env python3
"""Run a CPU-only, one-scene NAVSIM research onboarding smoke test."""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any

import numpy as np

REPOSITORY_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPOSITORY_ROOT))
sys.path.insert(0, str(REPOSITORY_ROOT / "src"))

from e2e.core import (  # noqa: E402
    build_encoder_input,
    build_planner_input,
    describe_driving_batch,
    describe_encoder_input,
    describe_planner_input,
    describe_scene_representation,
    describe_trajectory_set,
)
from e2e.data import check_navsim_dataset  # noqa: E402
from e2e.models.encoders import (  # noqa: E402
    CameraStatisticsEncoder,
    EgoHistoryEncoder,
    run_encoder,
)
from e2e.models.planners import ConstantVelocityPlanner, run_planner  # noqa: E402
from e2e.visualization import render_scene_overview  # noqa: E402
from integrations.navsim import NavsimSceneAdapter  # noqa: E402


class ResearchQuickstartError(RuntimeError):
    """Raised when the newcomer smoke test cannot finish safely."""


def _log(message: str) -> None:
    print(f"[research-quickstart] {message}", file=sys.stderr, flush=True)


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )


def prepare_output_directory(path: Path) -> Path:
    """Create a new output directory or accept an existing empty one."""

    path = path.expanduser().resolve()
    if path.exists():
        if not path.is_dir():
            raise ResearchQuickstartError(f"output path is not a directory: {path}")
        if any(path.iterdir()):
            raise ResearchQuickstartError(
                f"output directory is not empty: {path}; choose a new run name"
            )
    else:
        path.mkdir(parents=True)
    return path


def _required_path(
    parser: argparse.ArgumentParser,
    value: str | None,
    *,
    argument: str,
    environment_variable: str,
) -> str:
    if value:
        return value
    parser.error(f"{argument} or {environment_variable} is required")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--upstream-root",
        default=os.environ.get(
            "NAVSIM_UPSTREAM_ROOT",
            os.environ.get(
                "DIFFUSIONDRIVE_ROOT",
                str(REPOSITORY_ROOT / "third_party/checkouts/DiffusionDrive-official"),
            ),
        ),
        help="Repository-owned pinned checkout that provides the NAVSIM v1 loader",
    )
    parser.add_argument(
        "--data-root",
        default=os.environ.get("NAVSIM_DATA_ROOT"),
        help="NAVSIM mini root",
    )
    parser.add_argument(
        "--map-root",
        default=os.environ.get("NUPLAN_MAP_ROOT"),
        help="nuPlan map root",
    )
    parser.add_argument(
        "--output-dir",
        default=os.environ.get("E2E_RESEARCH_QUICKSTART_OUTPUT"),
        help="A new or empty external artifact directory",
    )
    parser.add_argument("--token", help="Optional NAVSIM token; defaults to the first scene")
    parser.add_argument("--expected-logs", type=int, default=64)
    parser.add_argument("--expected-sensor-scenarios", type=int, default=64)
    args = parser.parse_args()
    args.upstream_root = str(args.upstream_root)
    args.data_root = _required_path(
        parser,
        args.data_root,
        argument="--data-root",
        environment_variable="NAVSIM_DATA_ROOT",
    )
    args.map_root = _required_path(
        parser,
        args.map_root,
        argument="--map-root",
        environment_variable="NUPLAN_MAP_ROOT",
    )
    args.output_dir = _required_path(
        parser,
        args.output_dir,
        argument="--output-dir",
        environment_variable="E2E_RESEARCH_QUICKSTART_OUTPUT",
    )
    return args


def main() -> int:
    args = parse_args()
    try:
        upstream_root = Path(args.upstream_root).expanduser().resolve()
        data_root = Path(args.data_root).expanduser().resolve()
        map_root = Path(args.map_root).expanduser().resolve()
        if not (upstream_root / "navsim").is_dir():
            raise ResearchQuickstartError(
                "upstream root does not contain the pinned NAVSIM package: "
                f"{upstream_root}"
            )
        output_dir = prepare_output_directory(Path(args.output_dir))

        _log("step 1/5: checking NAVSIM mini and nuPlan map integrity")
        integrity = check_navsim_dataset(
            data_root=data_root,
            map_root=map_root,
            split="mini",
            expected_logs=args.expected_logs,
            expected_sensor_scenarios=args.expected_sensor_scenarios,
        )
        integrity_payload = integrity.to_dict()
        _write_json(output_dir / "data_report.json", integrity_payload)
        if not integrity.passed:
            raise ResearchQuickstartError(
                "NAVSIM integrity check failed; inspect data_report.json"
            )

        _log("step 2/5: loading one real scene into DrivingBatch V1")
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
            raise ResearchQuickstartError("no NAVSIM scene matched the requested filter")
        token = args.token or loader.tokens[0]
        batch = NavsimSceneAdapter().convert(loader.get_scene_from_token(token))
        driving_batch_payload = describe_driving_batch(batch)
        _write_json(output_dir / "driving_batch.json", driving_batch_payload)

        _log("step 3/5: exercising two interchangeable reference encoders")
        encoder_input = build_encoder_input(batch)
        encoder_outputs = {
            encoder.name: run_encoder(encoder, encoder_input)
            for encoder in (EgoHistoryEncoder(), CameraStatisticsEncoder())
        }
        encoder_payload = {
            "token": token,
            "encoder_input": describe_encoder_input(encoder_input),
            "encoders": {
                name: describe_scene_representation(output)
                for name, output in encoder_outputs.items()
            },
            "note": "Reference encoders validate interfaces; they are not learned backbones.",
        }
        _write_json(output_dir / "encoder_report.json", encoder_payload)

        _log("step 4/5: running the CPU ConstantVelocity reference planner")
        scene_representation = encoder_outputs[CameraStatisticsEncoder().name]
        planner_input = build_planner_input(batch, scene=scene_representation)
        trajectory_set = run_planner(ConstantVelocityPlanner(), planner_input)
        prediction = trajectory_set.selected_trajectories()[0]
        prediction_path = output_dir / f"{token}.prediction.npy"
        trajectory_path = output_dir / f"{token}.trajectory_set.json"
        np.save(prediction_path, prediction)
        _write_json(
            trajectory_path,
            {
                "planner_input": describe_planner_input(planner_input),
                "trajectory_set": describe_trajectory_set(trajectory_set),
            },
        )

        _log("step 5/5: rendering camera context, ground truth, and prediction")
        image_path = output_dir / f"{token}.png"
        render_scene_overview(
            batch,
            image_path,
            prediction=prediction,
            prediction_label="ConstantVelocity (reference)",
            title=f"NAVSIM research quickstart · {token}",
        )
        summary = {
            "status": "passed",
            "token": token,
            "scope": {
                "real_navsim_scene": True,
                "gpu_used": False,
                "learned_checkpoint_used": False,
                "paper_baseline": False,
            },
            "contracts": {
                "driving_batch": driving_batch_payload["contract_version"],
                "encoder_input": encoder_payload["encoder_input"]["encoder_input_version"],
                "scene_representation": encoder_payload["encoders"][
                    CameraStatisticsEncoder().name
                ]["contract_version"],
                "trajectory_set": describe_trajectory_set(trajectory_set)[
                    "contract_version"
                ],
            },
            "artifacts": {
                "data_report": str(output_dir / "data_report.json"),
                "driving_batch": str(output_dir / "driving_batch.json"),
                "encoder_report": str(output_dir / "encoder_report.json"),
                "prediction": str(prediction_path),
                "trajectory_set": str(trajectory_path),
                "visualization": str(image_path),
                "visualization_data": str(image_path.with_suffix(".json")),
            },
            "next_step": (
                "Inspect the PNG and JSON before running a learned baseline or training."
            ),
        }
        _write_json(output_dir / "summary.json", summary)
        _log(f"PASSED: research onboarding artifacts are ready in {output_dir}")
        print(json.dumps(summary, indent=2, ensure_ascii=False))
        return 0
    except (ImportError, OSError, ResearchQuickstartError, ValueError) as error:
        print(f"[research-quickstart] FAILED: {error}", file=sys.stderr, flush=True)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
