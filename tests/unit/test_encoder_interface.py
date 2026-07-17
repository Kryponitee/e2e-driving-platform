from __future__ import annotations

import numpy as np
import pytest

from e2e.core import (
    DRIVING_BATCH_VERSION,
    SCENE_REPRESENTATION_VERSION,
    DrivingBatch,
    EncoderInput,
    SceneRepresentation,
    build_encoder_input,
    describe_encoder_input,
    validate_scene_representation,
)
from e2e.models.encoders import (
    BaseEncoder,
    CameraStatisticsEncoder,
    EgoHistoryEncoder,
    run_encoder,
)


def _batch() -> DrivingBatch:
    image_a = np.full((4, 6, 3), (255, 0, 127), dtype=np.uint8)
    image_b = np.full((4, 6, 3), (0, 255, 63), dtype=np.uint8)
    return DrivingBatch(
        images=[[[None, None], [image_a, image_b]]],
        camera_mask=np.asarray([[[False, False], [True, True]]], dtype=np.bool_),
        intrinsics=np.tile(np.eye(3, dtype=np.float32), (1, 2, 2, 1, 1)),
        extrinsics=np.tile(np.eye(4, dtype=np.float32), (1, 2, 2, 1, 1)),
        camera_names=("front", "rear"),
        ego_history=np.asarray(
            [
                [
                    [-1.0, 0.0, 0.0, 2.0, 0.0, 0.1, 0.0],
                    [0.0, 0.0, 0.0, 2.0, 0.0, 0.1, 0.0],
                ]
            ],
            dtype=np.float32,
        ),
        ego_history_mask=np.ones((1, 2), dtype=np.bool_),
        route=[["roadblock-1"]],
        timestamps=np.asarray([[-0.5, 0.0]], dtype=np.float32),
        target_trajectory=np.zeros((1, 3, 3), dtype=np.float32),
        target_mask=np.ones((1, 3), dtype=np.bool_),
        target_timestamps=np.asarray([[0.5, 1.0, 1.5]], dtype=np.float32),
        metadata=[
            {
                "contract_version": DRIVING_BATCH_VERSION,
                "dataset": "fixture",
                "token": "token-a",
            }
        ],
    )


def test_build_encoder_input_excludes_future_ground_truth() -> None:
    batch = _batch()

    inputs = build_encoder_input(batch)
    summary = describe_encoder_input(inputs)

    assert not hasattr(inputs, "target_trajectory")
    assert not hasattr(inputs, "target_mask")
    assert not hasattr(inputs, "target_timestamps")
    assert summary["contains_future_ground_truth"] is False
    assert inputs.ego_history is not batch.ego_history
    assert inputs.images[0][1][0] is batch.images[0][1][0]


@pytest.mark.parametrize("encoder", [EgoHistoryEncoder(), CameraStatisticsEncoder()])
def test_reference_encoders_share_one_contract(encoder: BaseEncoder) -> None:
    inputs = build_encoder_input(_batch())

    assert isinstance(encoder, BaseEncoder)
    output = run_encoder(encoder, inputs)

    assert output.tokens.shape[0] == 1
    assert output.valid_mask.shape == output.tokens.shape[:2]
    assert output.metadata[0]["contract_version"] == SCENE_REPRESENTATION_VERSION
    assert output.metadata[0]["encoder_name"] == encoder.name
    assert output.diagnostics["encoder_name"] == encoder.name
    assert output.diagnostics["latency_ms"] >= 0.0


def test_camera_statistics_encoder_reads_camera_pixels_and_mask() -> None:
    output = run_encoder(CameraStatisticsEncoder(), build_encoder_input(_batch()))

    assert output.tokens.shape == (1, 4, 6)
    assert output.valid_mask.tolist() == [[False, False, True, True]]
    assert np.allclose(output.tokens[0, 2, :3], [1.0, 0.0, 127 / 255])
    assert np.allclose(output.tokens[0, 2, 3:], 0.0)


class _ArrayEncoder:
    name = "array_encoder"

    def encode(self, inputs: EncoderInput) -> np.ndarray:
        return np.zeros((1, 2, 3), dtype=np.float32)


def test_runner_rejects_non_scene_representation_output() -> None:
    with pytest.raises(TypeError, match="must return SceneRepresentation"):
        run_encoder(_ArrayEncoder(), build_encoder_input(_batch()))  # type: ignore[arg-type]


def test_scene_representation_requires_matching_token_mask() -> None:
    scene = SceneRepresentation(
        tokens=np.zeros((1, 3, 4), dtype=np.float32),
        valid_mask=np.ones((1, 2), dtype=np.bool_),
        metadata=[
            {
                "contract_version": SCENE_REPRESENTATION_VERSION,
                "encoder_name": "broken",
                "feature_frame": "current_ego_rear_axle",
            }
        ],
    )

    with pytest.raises(ValueError, match="valid_mask shape"):
        validate_scene_representation(scene)


def test_scene_representation_accepts_bev_without_flattening() -> None:
    scene = SceneRepresentation(
        bev_features=np.zeros((2, 64, 32, 32), dtype=np.float32),
        metadata=[
            {
                "contract_version": SCENE_REPRESENTATION_VERSION,
                "encoder_name": "bev_fixture",
                "feature_frame": "current_ego_rear_axle",
            }
            for _ in range(2)
        ],
    )

    validate_scene_representation(scene, expected_batch_size=2)
