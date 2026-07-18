"""Masked position and periodic-heading losses for trajectory regression."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

try:
    import torch
    from torch.nn import functional as functional
except ModuleNotFoundError:  # Keep lightweight installs importable without PyTorch.
    torch = None
    functional = None


@dataclass(frozen=True)
class TrajectoryLossResult:
    """Differentiable loss components plus a scalar accounting value."""

    total: Any
    position: Any
    heading: Any
    valid_pose_count: int


def _require_torch() -> None:
    if torch is None or functional is None:
        raise ModuleNotFoundError(
            "trajectory_regression_loss requires the pinned PyTorch environment; "
            "see docs/environment_baseline.md"
        )


def _validate_inputs(predictions: Any, targets: Any, valid_mask: Any) -> None:
    _require_torch()
    for name, value in (
        ("predictions", predictions),
        ("targets", targets),
        ("valid_mask", valid_mask),
    ):
        if not isinstance(value, torch.Tensor):
            raise TypeError(f"{name} must be a torch.Tensor")

    if predictions.ndim != 3 or predictions.shape[-1] != 3:
        raise ValueError("predictions must have shape [B, F, 3]")
    if targets.shape != predictions.shape:
        raise ValueError("targets shape must match predictions [B, F, 3]")
    if valid_mask.shape != predictions.shape[:2]:
        raise ValueError("valid_mask must have shape [B, F]")
    if not predictions.is_floating_point() or not targets.is_floating_point():
        raise ValueError("predictions and targets must use floating-point dtypes")
    if targets.dtype != predictions.dtype:
        raise ValueError("targets dtype must match predictions dtype")
    if valid_mask.dtype != torch.bool:
        raise ValueError("valid_mask must use torch.bool")
    if targets.device != predictions.device or valid_mask.device != predictions.device:
        raise ValueError("predictions, targets, and valid_mask must use the same device")
    if predictions.shape[0] == 0 or predictions.shape[1] == 0:
        raise ValueError("trajectory batch and future axes must be non-empty")
    if torch.any(valid_mask.sum(dim=1) == 0):
        raise ValueError("every batch item must contain at least one valid target pose")


def trajectory_regression_loss(
    predictions: Any,
    targets: Any,
    valid_mask: Any,
    *,
    heading_weight: float = 1.0,
    position_beta: float = 1.0,
    heading_beta: float = 0.1,
) -> TrajectoryLossResult:
    """Compute Smooth L1 position and wrapped-heading losses over valid poses.

    Args:
        predictions: Differentiable trajectory tensor ``[B, F, (x, y, yaw)]``.
        targets: Ground-truth trajectory tensor with the same shape and device.
        valid_mask: Boolean tensor ``[B, F]``. Invalid poses are never indexed, so
            padding values may be non-finite without contaminating the loss.
        heading_weight: Multiplier applied to the heading component.
        position_beta: Smooth L1 transition in metres.
        heading_beta: Smooth L1 transition in radians.
    """

    _validate_inputs(predictions, targets, valid_mask)
    if heading_weight < 0:
        raise ValueError("heading_weight must be non-negative")
    if position_beta <= 0 or heading_beta <= 0:
        raise ValueError("Smooth L1 beta values must be positive")

    valid_predictions = predictions[valid_mask]
    valid_targets = targets[valid_mask]
    if not torch.all(torch.isfinite(valid_predictions)):
        raise ValueError("valid predicted poses must be finite")
    if not torch.all(torch.isfinite(valid_targets)):
        raise ValueError("valid target poses must be finite")

    position = functional.smooth_l1_loss(
        valid_predictions[:, :2],
        valid_targets[:, :2],
        reduction="mean",
        beta=position_beta,
    )
    heading_delta = valid_predictions[:, 2] - valid_targets[:, 2]
    wrapped_heading_delta = torch.atan2(
        torch.sin(heading_delta),
        torch.cos(heading_delta),
    )
    heading = functional.smooth_l1_loss(
        wrapped_heading_delta,
        torch.zeros_like(wrapped_heading_delta),
        reduction="mean",
        beta=heading_beta,
    )
    total = position + heading_weight * heading
    return TrajectoryLossResult(
        total=total,
        position=position,
        heading=heading,
        valid_pose_count=int(valid_mask.sum().item()),
    )
