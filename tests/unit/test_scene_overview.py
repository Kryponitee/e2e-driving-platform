import json
from pathlib import Path

import matplotlib.image as mpimg
import numpy as np

from e2e.core import DRIVING_BATCH_VERSION, DrivingBatch
from e2e.visualization import render_scene_overview


def _batch() -> DrivingBatch:
    camera_names = ("cam_l0", "cam_f0", "cam_r0")
    images = [
        [
            [None, None, None],
            [None, None, None],
            [None, None, None],
            [
                np.full((20, 30, 3), 32, dtype=np.uint8),
                np.full((20, 30, 3), 128, dtype=np.uint8),
                np.full((20, 30, 3), 224, dtype=np.uint8),
            ],
        ]
    ]
    return DrivingBatch(
        images=images,
        camera_mask=np.asarray(
            [[[False] * 3, [False] * 3, [False] * 3, [True] * 3]],
            dtype=np.bool_,
        ),
        intrinsics=np.zeros((1, 4, 3, 3, 3), dtype=np.float32),
        extrinsics=np.zeros((1, 4, 3, 4, 4), dtype=np.float32),
        camera_names=camera_names,
        ego_history=np.asarray(
            [
                [
                    [-3.0, 0.2, 0.0, 2.0, 0.0, 0.0, 0.0],
                    [-2.0, 0.1, 0.0, 2.0, 0.0, 0.0, 0.0],
                    [-1.0, 0.0, 0.0, 2.0, 0.0, 0.0, 0.0],
                    [0.0, 0.0, 0.0, 2.0, 0.0, 0.0, 0.0],
                ]
            ],
            dtype=np.float32,
        ),
        ego_history_mask=np.ones((1, 4), dtype=np.bool_),
        route=[["rb-1", "rb-2"]],
        timestamps=np.asarray([[-1.5, -1.0, -0.5, 0.0]], dtype=np.float32),
        target_trajectory=np.asarray(
            [[[1.0, 0.0, 0.0], [2.0, 0.2, 0.05], [3.0, 0.5, 0.1]]],
            dtype=np.float32,
        ),
        target_mask=np.ones((1, 3), dtype=np.bool_),
        target_timestamps=np.asarray([[0.5, 1.0, 1.5]], dtype=np.float32),
        metadata=[
            {
                "contract_version": DRIVING_BATCH_VERSION,
                "dataset": "fixture",
                "token": "token-a",
                "scene_token": "scene-a",
                "log_name": "log-a",
                "map_name": "map-a",
            }
        ],
    )


def test_scene_overview_writes_png_and_json(tmp_path: Path) -> None:
    output_path = tmp_path / "scene.png"
    prediction = np.asarray(
        [[1.0, 0.1, 0.0], [2.0, 0.3, 0.05], [3.0, 0.7, 0.1]],
        dtype=np.float32,
    )

    payload = render_scene_overview(
        _batch(),
        output_path,
        prediction=prediction,
        prediction_label="mock planner",
        metrics={"pdm_score": 0.9},
    )

    assert output_path.is_file()
    assert output_path.with_suffix(".json").is_file()
    assert mpimg.imread(output_path).shape[0] > 500
    saved = json.loads(output_path.with_suffix(".json").read_text(encoding="utf-8"))
    assert saved["metadata"]["token"] == "token-a"
    assert saved["prediction_label"] == "mock planner"
    assert saved["prediction_trajectory"] == prediction.tolist()
    assert saved["plot_axes"]["equal_scale"] is False
    assert payload["metrics"]["pdm_score"] == 0.9
