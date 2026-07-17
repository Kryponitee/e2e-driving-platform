"""Framework-agnostic contracts between E2E platform components."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
import numpy.typing as npt

DRIVING_BATCH_VERSION = "1.0"
ENCODER_INPUT_VERSION = "1.0"
PLANNER_INPUT_VERSION = "1.0"
SCENE_REPRESENTATION_VERSION = "1.0"
TRAJECTORY_SET_VERSION = "1.0"
TRAJECTORY_COORDINATE_FRAME = "current_ego_rear_axle"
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
class EncoderInput:
    """Observable-only input exposed to interchangeable scene encoders.

    Image arrays are passed by reference to avoid duplicating multi-camera payloads.
    Encoders must treat them as read-only. All other dense arrays are defensive copies
    produced by :func:`build_encoder_input`.
    """

    images: list[list[list[npt.NDArray[Any] | None]]]
    camera_mask: npt.NDArray[np.bool_]
    intrinsics: npt.NDArray[np.float32] | None
    extrinsics: npt.NDArray[np.float32] | None
    camera_names: tuple[str, ...]
    ego_history: npt.NDArray[np.float32]
    ego_history_mask: npt.NDArray[np.bool_]
    history_timestamps: npt.NDArray[np.float32]
    route: list[list[str]]
    metadata: list[dict[str, Any]]
    sensors: dict[str, Any] = field(default_factory=dict)


@dataclass
class SceneRepresentation:
    """Framework-neutral encoder output consumed by planners and critics.

    V1 supports three complementary feature layouts. An encoder must populate at
    least one when returned through ``run_encoder``:

    - ``tokens``: ``[B, N, D]`` canonical tokens;
    - ``bev_features``: ``[B, C, H, W]`` spatial BEV feature maps;
    - ``image_features``: ``[B, T, C, D]`` pooled camera-time features.

    Feature objects deliberately use ``Any`` so adapters can preserve PyTorch/JAX
    tensors and their gradients instead of converting them to NumPy at the boundary.
    """

    bev_features: Any | None = None
    image_features: Any | None = None
    tokens: Any | None = None
    valid_mask: Any | None = None
    metadata: list[dict[str, Any]] = field(default_factory=list)
    auxiliary: dict[str, Any] = field(default_factory=dict)
    diagnostics: dict[str, Any] = field(default_factory=dict)


@dataclass
class PlannerInput:
    """Inference-only input exposed to planners without future ground truth."""

    scene: SceneRepresentation
    ego_history: npt.NDArray[np.float32]
    ego_history_mask: npt.NDArray[np.bool_]
    history_timestamps: npt.NDArray[np.float32]
    route: list[list[str]]
    future_timestamps: npt.NDArray[np.float32]
    metadata: list[dict[str, Any]]


@dataclass
class TrajectorySet:
    """Canonical V1 output shared by all planners and safety selectors.

    Trajectories use the current ego rear-axle frame and the dense convention
    ``[batch, candidates, future, (x_m, y_m, yaw_rad)]``. Scores are always
    ordered so that larger values indicate better candidates.
    """

    trajectories: npt.NDArray[np.float32]
    scores: npt.NDArray[np.float32]
    selected_index: npt.NDArray[np.int64]
    timestamps: npt.NDArray[np.float32]
    valid_mask: npt.NDArray[np.bool_]
    metadata: list[dict[str, Any]] = field(default_factory=list)
    diagnostics: dict[str, Any] = field(default_factory=dict)

    def selected_trajectories(self) -> npt.NDArray[np.float32]:
        """Return the selected candidate for every batch item as ``[B, F, 3]``."""

        batch_indices = np.arange(self.trajectories.shape[0])
        return self.trajectories[batch_indices, self.selected_index]

    def selected_valid_mask(self) -> npt.NDArray[np.bool_]:
        """Return the validity mask of each selected candidate as ``[B, F]``."""

        batch_indices = np.arange(self.valid_mask.shape[0])
        return self.valid_mask[batch_indices, self.selected_index]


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
