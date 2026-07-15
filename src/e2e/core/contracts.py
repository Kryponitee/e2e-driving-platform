"""Framework-agnostic contracts between E2E platform components.

Fields intentionally use ``Any`` at the repository-bootstrap stage so the core
package does not require PyTorch. Tensor types and validation will be tightened
when the first dataset and planner are integrated.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass(slots=True)
class DrivingBatch:
    """Canonical input produced by every dataset or runtime adapter."""

    images: Any | None = None
    camera_mask: Any | None = None
    intrinsics: Any | None = None
    extrinsics: Any | None = None
    ego_history: Any | None = None
    route: Any | None = None
    timestamps: Any | None = None
    target_trajectory: Any | None = None
    metadata: list[dict[str, Any]] = field(default_factory=list)
    sensors: dict[str, Any] = field(default_factory=dict)


@dataclass(slots=True)
class SceneRepresentation:
    """Encoder output consumed by interchangeable planners and critics."""

    bev_features: Any | None = None
    image_features: Any | None = None
    tokens: Any | None = None
    valid_mask: Any | None = None
    auxiliary: dict[str, Any] = field(default_factory=dict)


@dataclass(slots=True)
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


@dataclass(slots=True)
class ControlCommand:
    """Canonical output of a trajectory tracking controller."""

    steering: Any
    throttle: Any
    brake: Any
    target_speed: Any | None = None
    emergency_stop: Any | None = None


@dataclass(slots=True)
class EvaluationReport:
    """Unified summary emitted by open-loop, closed-loop, or replay evaluation."""

    metrics: dict[str, float]
    per_scenario: list[dict[str, Any]] = field(default_factory=list)
    latency: dict[str, float] = field(default_factory=dict)
    failures: list[dict[str, Any]] = field(default_factory=list)
    artifacts: dict[str, str] = field(default_factory=dict)

