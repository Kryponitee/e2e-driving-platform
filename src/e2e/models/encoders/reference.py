"""Small deterministic encoders that exercise the platform boundary."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from e2e.core import (
    SCENE_REPRESENTATION_VERSION,
    EncoderInput,
    SceneRepresentation,
)


def _metadata(inputs: EncoderInput, encoder_name: str, **extra: object) -> list[dict]:
    result = []
    for item in inputs.metadata:
        output_item = dict(item)
        output_item.update(
            {
                "contract_version": SCENE_REPRESENTATION_VERSION,
                "encoder_name": encoder_name,
                "feature_frame": "current_ego_rear_axle",
                **extra,
            }
        )
        result.append(output_item)
    return result


@dataclass(frozen=True)
class EgoHistoryEncoder:
    """Expose valid ego-history states as canonical tokens for interface testing."""

    name: str = "ego_history_reference"

    def encode(self, inputs: EncoderInput) -> SceneRepresentation:
        return SceneRepresentation(
            tokens=inputs.ego_history.copy(),
            valid_mask=inputs.ego_history_mask.copy(),
            metadata=_metadata(
                inputs,
                self.name,
                feature_layout="history_tokens",
                token_features=(
                    "x_m",
                    "y_m",
                    "yaw_rad",
                    "velocity_x_mps",
                    "velocity_y_mps",
                    "acceleration_x_mps2",
                    "acceleration_y_mps2",
                ),
            ),
            auxiliary={"history_timestamps": inputs.history_timestamps.copy()},
        )


@dataclass(frozen=True)
class CameraStatisticsEncoder:
    """Encode each camera-time image as normalized RGB mean/std reference tokens.

    This is deliberately not a learned visual backbone. It proves that real camera
    payloads, masks, feature metadata, and encoder switching use the same boundary.
    """

    name: str = "camera_statistics_reference"

    def encode(self, inputs: EncoderInput) -> SceneRepresentation:
        batch_size, history_frames, camera_count = inputs.camera_mask.shape
        tokens = np.zeros(
            (batch_size, history_frames * camera_count, 6),
            dtype=np.float32,
        )
        valid_mask = inputs.camera_mask.reshape(batch_size, -1).copy()

        for batch_index, history in enumerate(inputs.images):
            for history_index, cameras in enumerate(history):
                for camera_index, image in enumerate(cameras):
                    if image is None:
                        continue
                    pixels = image.astype(np.float32, copy=False)
                    if image.dtype == np.uint8:
                        pixels = pixels / np.float32(255.0)
                    token_index = history_index * camera_count + camera_index
                    tokens[batch_index, token_index, :3] = pixels.mean(axis=(0, 1))
                    tokens[batch_index, token_index, 3:] = pixels.std(axis=(0, 1))

        return SceneRepresentation(
            tokens=tokens,
            valid_mask=valid_mask,
            metadata=_metadata(
                inputs,
                self.name,
                feature_layout="camera_time_tokens",
                token_features=(
                    "mean_r",
                    "mean_g",
                    "mean_b",
                    "std_r",
                    "std_g",
                    "std_b",
                ),
                camera_names=inputs.camera_names,
            ),
            auxiliary={
                "camera_mask": inputs.camera_mask.copy(),
                "history_timestamps": inputs.history_timestamps.copy(),
            },
        )
