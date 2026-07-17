"""Safe construction of inference-only planner inputs."""

from __future__ import annotations

import numpy as np

from .contracts import (
    PLANNER_INPUT_VERSION,
    TRAJECTORY_COORDINATE_FRAME,
    DrivingBatch,
    PlannerInput,
    SceneRepresentation,
)
from .validation import validate_driving_batch, validate_planner_input


def build_planner_input(
    batch: DrivingBatch,
    scene: SceneRepresentation | None = None,
    *,
    future_steps: int | None = None,
) -> PlannerInput:
    """Copy observable fields from DrivingBatch without exposing future labels."""

    validate_driving_batch(batch)
    available_steps = batch.target_timestamps.shape[1]
    requested_steps = available_steps if future_steps is None else future_steps
    if requested_steps <= 0 or requested_steps > available_steps:
        raise ValueError(
            f"future_steps must be in [1, {available_steps}], got {requested_steps}"
        )

    metadata = []
    for item in batch.metadata:
        copied = dict(item)
        copied["planner_input_version"] = PLANNER_INPUT_VERSION
        copied["coordinate_frame"] = TRAJECTORY_COORDINATE_FRAME
        metadata.append(copied)

    history_mask = (
        batch.ego_history_mask.copy()
        if batch.ego_history_mask is not None
        else np.ones(batch.ego_history.shape[:2], dtype=np.bool_)
    )
    batch_size = batch.ego_history.shape[0]
    route = (
        [list(item) for item in batch.route]
        if batch.route
        else [[] for _ in range(batch_size)]
    )
    inputs = PlannerInput(
        scene=scene or SceneRepresentation(),
        ego_history=batch.ego_history.copy(),
        ego_history_mask=history_mask,
        history_timestamps=batch.timestamps.copy(),
        route=route,
        future_timestamps=batch.target_timestamps[:, :requested_steps].copy(),
        metadata=metadata,
    )
    validate_planner_input(inputs)
    return inputs
