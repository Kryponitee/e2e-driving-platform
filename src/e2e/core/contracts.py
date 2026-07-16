"""Framework-agnostic contracts between E2E platform components."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
import numpy.typing as npt

DRIVING_BATCH_VERSION = "1.0"
EGO_HISTORY_FEATURES = (
    "x_m",
    "y_m",
    "yaw_rad",
    "velocity_x_mps",
    "velocity_y_mps",
    "acceleration_x_mps2",
    "acceleration_y_mps2",
)
TRAJECTORY_FEATURES = ("x_m", "y_m", "yaw_rad")


@dataclass
class DrivingBatch:
    """Canonical dataset/runtime adapter output.

    All dense arrays include a leading batch dimension. Coordinates are expressed
    in the current ego rear-axle frame: x forward, y left, yaw counter-clockwise.
    See ``docs/data_contract.md`` for the complete V1 convention.
    """

    images: list[list[list[npt.NDArray[Any] | None]]] = field(default_factory=list)
    camera_mask: npt.NDArray[np.bool_] | None = None
    intrinsics: npt.NDArray[np.float32] | None = None
    extrinsics: npt.NDArray[np.float32] | None = None
    camera_names: tuple[str, ...] = ()
    ego_history: npt.NDArray[np.float32] | None = None
    ego_history_mask: npt.NDArray[np.bool_] | None = None
    route: list[list[str]] = field(default_factory=list)
    timestamps: npt.NDArray[np.float32] | None = None
    target_trajectory: npt.NDArray[np.float32] | None = None
    target_mask: npt.NDArray[np.bool_] | None = None
    target_timestamps: npt.NDArray[np.float32] | None = None
    metadata: list[dict[str, Any]] = field(default_factory=list)
    sensors: dict[str, Any] = field(default_factory=dict)


@dataclass
class SceneRepresentation:
    """Encoder output consumed by interchangeable planners and critics."""

    bev_features: Any | None = None
    image_features: Any | None = None
    tokens: Any | None = None
    valid_mask: Any | None = None
    auxiliary: dict[str, Any] = field(default_factory=dict)


@dataclass
class TrajectorySet:
    """Canonical planner output.

    The final tensor convention will be ``[batch, candidates, time, state]``.
    Coordinate frame, state dimensions, units, and sampling interval must be
    recorded in ``docs/data_contract.md`` before the first planner integration.
    """

    trajectories: Any
    scores: Any
    uncertainty: Any | None = None
    valid_mask: Any | None = None
    diagnostics: dict[str, Any] = field(default_factory=dict)


@dataclass
class ControlCommand:
    """Canonical output of a trajectory tracking controller."""

    steering: Any
    throttle: Any
    brake: Any
    target_speed: Any | None = None
    emergency_stop: Any | None = None


@dataclass
class EvaluationReport:
    """Unified summary emitted by open-loop, closed-loop, or replay evaluation."""

    metrics: dict[str, float]
    per_scenario: list[dict[str, Any]] = field(default_factory=list)
    latency: dict[str, float] = field(default_factory=dict)
    failures: list[dict[str, Any]] = field(default_factory=list)
    artifacts: dict[str, str] = field(default_factory=dict)
