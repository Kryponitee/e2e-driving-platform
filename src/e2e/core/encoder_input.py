"""Safe construction of observable-only encoder inputs."""

from __future__ import annotations

import numpy as np

from .contracts import (
    ENCODER_INPUT_VERSION,
    TRAJECTORY_COORDINATE_FRAME,
    DrivingBatch,
    EncoderInput,
)
from .validation import validate_driving_batch, validate_encoder_input


def build_encoder_input(batch: DrivingBatch) -> EncoderInput:
    """Copy observable fields from ``DrivingBatch`` without exposing future labels."""

    validate_driving_batch(batch)
    batch_size, history_frames, _ = batch.ego_history.shape
    camera_count = len(batch.camera_names)
    camera_mask = (
        batch.camera_mask.copy()
        if batch.camera_mask is not None
        else np.zeros((batch_size, history_frames, camera_count), dtype=np.bool_)
    )
    history_mask = (
        batch.ego_history_mask.copy()
        if batch.ego_history_mask is not None
        else np.ones((batch_size, history_frames), dtype=np.bool_)
    )
    route = (
        [list(item) for item in batch.route]
        if batch.route
        else [[] for _ in range(batch_size)]
    )
    metadata = []
    for item in batch.metadata:
        copied = dict(item)
        copied["encoder_input_version"] = ENCODER_INPUT_VERSION
        copied["coordinate_frame"] = TRAJECTORY_COORDINATE_FRAME
        metadata.append(copied)

    inputs = EncoderInput(
        images=[[list(cameras) for cameras in history] for history in batch.images],
        camera_mask=camera_mask,
        intrinsics=None if batch.intrinsics is None else batch.intrinsics.copy(),
        extrinsics=None if batch.extrinsics is None else batch.extrinsics.copy(),
        camera_names=tuple(batch.camera_names),
        ego_history=batch.ego_history.copy(),
        ego_history_mask=history_mask,
        history_timestamps=batch.timestamps.copy(),
        route=route,
        metadata=metadata,
        sensors=dict(batch.sensors),
    )
    validate_encoder_input(inputs)
    return inputs
