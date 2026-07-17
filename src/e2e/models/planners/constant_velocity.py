"""Non-learned reference planner used to validate the platform pipeline."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from e2e.core import (
    TRAJECTORY_COORDINATE_FRAME,
    TRAJECTORY_SET_VERSION,
    PlannerInput,
    TrajectorySet,
)


@dataclass(frozen=True)
class ConstantVelocityPlanner:
    """Extrapolate the latest ego-frame velocity at requested future times."""

    name: str = "constant_velocity"
    stationary_speed_threshold_mps: float = 1e-3

    def predict(self, inputs: PlannerInput) -> TrajectorySet:
        batch_size = inputs.ego_history.shape[0]
        future_frames = inputs.future_timestamps.shape[1]
        velocity = inputs.ego_history[:, -1, 3:5]
        speed = np.linalg.norm(velocity, axis=1)
        yaw = np.where(
            speed > self.stationary_speed_threshold_mps,
            np.arctan2(velocity[:, 1], velocity[:, 0]),
            0.0,
        ).astype(np.float32)

        trajectories = np.zeros(
            (batch_size, 1, future_frames, 3),
            dtype=np.float32,
        )
        trajectories[:, 0, :, 0] = velocity[:, 0, None] * inputs.future_timestamps
        trajectories[:, 0, :, 1] = velocity[:, 1, None] * inputs.future_timestamps
        trajectories[:, 0, :, 2] = yaw[:, None]

        metadata = []
        for item in inputs.metadata:
            output_item = dict(item)
            output_item.update(
                {
                    "contract_version": TRAJECTORY_SET_VERSION,
                    "planner_name": self.name,
                    "coordinate_frame": TRAJECTORY_COORDINATE_FRAME,
                    "score_type": "single_candidate",
                }
            )
            metadata.append(output_item)

        return TrajectorySet(
            trajectories=trajectories,
            scores=np.ones((batch_size, 1), dtype=np.float32),
            selected_index=np.zeros((batch_size,), dtype=np.int64),
            timestamps=inputs.future_timestamps.copy(),
            valid_mask=np.ones(
                (batch_size, 1, future_frames),
                dtype=np.bool_,
            ),
            metadata=metadata,
            diagnostics={
                "assumption": "constant_ego_frame_velocity",
                "stationary_speed_threshold_mps": self.stationary_speed_threshold_mps,
            },
        )
