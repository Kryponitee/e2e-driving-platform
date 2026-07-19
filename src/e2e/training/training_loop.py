"""Small, explicit training and validation loops for trajectory planners."""

from __future__ import annotations

from collections.abc import Callable, Iterable
from contextlib import nullcontext
from dataclasses import dataclass
from typing import Any

import numpy as np

from e2e.core import (
    DrivingBatch,
    PlannerInput,
    SceneRepresentation,
    build_planner_input,
)

from .trajectory_loss import TrajectoryLossResult, trajectory_regression_loss

try:
    import torch
except ModuleNotFoundError:  # Keep lightweight installs importable without PyTorch.
    torch = None


@dataclass(frozen=True)
class TrajectoryTrainingBatch:
    """Observable planner inputs paired with training-only trajectory targets."""

    inputs: PlannerInput
    targets: Any
    valid_mask: Any


@dataclass(frozen=True)
class StepLog:
    """Scalar values recorded after one train or validation step."""

    epoch: int
    split: str
    step: int
    total_loss: float
    position_loss: float
    heading_loss: float
    learning_rates: tuple[float, ...]
    valid_pose_count: int


@dataclass(frozen=True)
class EpochLog:
    """Valid-pose-weighted metrics aggregated over one data split."""

    epoch: int
    split: str
    steps: int
    total_loss: float
    position_loss: float
    heading_loss: float
    valid_pose_count: int


@dataclass(frozen=True)
class TrainingHistory:
    """In-memory logs returned by a completed fit call."""

    step_logs: tuple[StepLog, ...]
    epoch_logs: tuple[EpochLog, ...]
    final_epoch: int
    global_step: int


LossFunction = Callable[[Any, Any, Any], TrajectoryLossResult]
BatchSource = Iterable[TrajectoryTrainingBatch] | Callable[[], Iterable[TrajectoryTrainingBatch]]
EpochCallback = Callable[[EpochLog, EpochLog], None]


def _require_torch() -> None:
    if torch is None:
        raise ModuleNotFoundError(
            "trajectory training requires the pinned PyTorch environment; "
            "see docs/environment_baseline.md"
        )


def _learning_rates(optimizer: Any) -> tuple[float, ...]:
    return tuple(float(group["lr"]) for group in optimizer.param_groups)


def build_trajectory_training_batch(
    batch: DrivingBatch,
    scene: SceneRepresentation,
    *,
    future_steps: int | None = None,
) -> TrajectoryTrainingBatch:
    """Safely separate observable planner input from training-only labels."""

    inputs = build_planner_input(batch, scene, future_steps=future_steps)
    selected_steps = inputs.future_timestamps.shape[1]
    targets = batch.target_trajectory[:, :selected_steps, :].copy()
    valid_mask = (
        batch.target_mask[:, :selected_steps].copy()
        if batch.target_mask is not None
        else np.ones(targets.shape[:2], dtype=np.bool_)
    )
    return TrajectoryTrainingBatch(
        inputs=inputs,
        targets=targets,
        valid_mask=valid_mask,
    )


def _prepare_supervision(batch: TrajectoryTrainingBatch, predictions: Any) -> tuple[Any, Any]:
    targets = torch.as_tensor(
        batch.targets,
        device=predictions.device,
        dtype=predictions.dtype,
    )
    valid_mask = torch.as_tensor(
        batch.valid_mask,
        device=predictions.device,
        dtype=torch.bool,
    )
    return targets, valid_mask


def _run_epoch(
    planner: Any,
    batches: Iterable[TrajectoryTrainingBatch],
    *,
    epoch: int,
    split: str,
    optimizer: Any | None,
    loss_function: LossFunction,
) -> tuple[tuple[StepLog, ...], EpochLog]:
    _require_torch()
    if epoch <= 0:
        raise ValueError("epoch must be positive")
    if split not in {"train", "validation"}:
        raise ValueError("split must be train or validation")
    is_training = split == "train"
    if is_training and optimizer is None:
        raise ValueError("optimizer is required for training")

    was_training = bool(planner.training)
    planner.train(is_training)
    step_logs: list[StepLog] = []
    weighted_total = 0.0
    weighted_position = 0.0
    weighted_heading = 0.0
    valid_pose_count = 0

    gradient_context = nullcontext() if is_training else torch.no_grad()
    try:
        with gradient_context:
            for step, batch in enumerate(batches, start=1):
                if not isinstance(batch, TrajectoryTrainingBatch):
                    raise TypeError("batches must yield TrajectoryTrainingBatch")
                if is_training:
                    optimizer.zero_grad(set_to_none=True)

                predictions = planner(batch.inputs)
                targets, valid_mask = _prepare_supervision(batch, predictions)
                result = loss_function(predictions, targets, valid_mask)
                if not bool(torch.isfinite(result.total).item()):
                    raise ValueError("trajectory loss must be finite")

                if is_training:
                    result.total.backward()
                    optimizer.step()

                count = result.valid_pose_count
                total_value = float(result.total.detach().item())
                position_value = float(result.position.detach().item())
                heading_value = float(result.heading.detach().item())
                weighted_total += total_value * count
                weighted_position += position_value * count
                weighted_heading += heading_value * count
                valid_pose_count += count
                step_logs.append(
                    StepLog(
                        epoch=epoch,
                        split=split,
                        step=step,
                        total_loss=total_value,
                        position_loss=position_value,
                        heading_loss=heading_value,
                        learning_rates=(
                            _learning_rates(optimizer) if optimizer is not None else ()
                        ),
                        valid_pose_count=count,
                    )
                )
    finally:
        planner.train(was_training)

    if not step_logs:
        raise ValueError(f"{split} batches must contain at least one batch")

    epoch_log = EpochLog(
        epoch=epoch,
        split=split,
        steps=len(step_logs),
        total_loss=weighted_total / valid_pose_count,
        position_loss=weighted_position / valid_pose_count,
        heading_loss=weighted_heading / valid_pose_count,
        valid_pose_count=valid_pose_count,
    )
    return tuple(step_logs), epoch_log


def run_training_epoch(
    planner: Any,
    batches: Iterable[TrajectoryTrainingBatch],
    optimizer: Any,
    *,
    epoch: int,
    loss_function: LossFunction = trajectory_regression_loss,
) -> tuple[tuple[StepLog, ...], EpochLog]:
    """Update planner parameters for one epoch and return step plus epoch logs."""

    return _run_epoch(
        planner,
        batches,
        epoch=epoch,
        split="train",
        optimizer=optimizer,
        loss_function=loss_function,
    )


def run_validation_epoch(
    planner: Any,
    batches: Iterable[TrajectoryTrainingBatch],
    *,
    epoch: int,
    loss_function: LossFunction = trajectory_regression_loss,
) -> tuple[tuple[StepLog, ...], EpochLog]:
    """Evaluate one epoch without gradients or parameter updates."""

    return _run_epoch(
        planner,
        batches,
        epoch=epoch,
        split="validation",
        optimizer=None,
        loss_function=loss_function,
    )


def _open_batch_source(source: BatchSource) -> Iterable[TrajectoryTrainingBatch]:
    return source() if callable(source) else source


def fit_trajectory_planner(
    planner: Any,
    optimizer: Any,
    train_batches: BatchSource,
    validation_batches: BatchSource,
    *,
    epochs: int,
    start_epoch: int = 0,
    global_step: int = 0,
    checkpoint_manager: Any | None = None,
    loss_function: LossFunction = trajectory_regression_loss,
    epoch_callback: EpochCallback | None = None,
) -> TrainingHistory:
    """Run train then validation for each epoch and return all scalar logs.

    Re-iterable containers are accepted directly. For generators or data loaders that
    must be rebuilt each epoch, pass a zero-argument callable returning a fresh iterable.
    """

    if epochs <= 0:
        raise ValueError("epochs must be positive")
    if start_epoch < 0:
        raise ValueError("start_epoch must be non-negative")
    if global_step < 0:
        raise ValueError("global_step must be non-negative")

    all_step_logs: list[StepLog] = []
    all_epoch_logs: list[EpochLog] = []
    final_epoch = start_epoch
    for epoch in range(start_epoch + 1, start_epoch + epochs + 1):
        train_steps, train_epoch = run_training_epoch(
            planner,
            _open_batch_source(train_batches),
            optimizer,
            epoch=epoch,
            loss_function=loss_function,
        )
        validation_steps, validation_epoch = run_validation_epoch(
            planner,
            _open_batch_source(validation_batches),
            epoch=epoch,
            loss_function=loss_function,
        )
        all_step_logs.extend(train_steps)
        all_step_logs.extend(validation_steps)
        all_epoch_logs.extend((train_epoch, validation_epoch))
        global_step += train_epoch.steps
        final_epoch = epoch
        if checkpoint_manager is not None:
            checkpoint_manager.save(
                planner,
                optimizer,
                epoch=epoch,
                global_step=global_step,
                validation_metric=validation_epoch.total_loss,
                metadata={
                    "train_total_loss": train_epoch.total_loss,
                    "validation_total_loss": validation_epoch.total_loss,
                },
            )
        if epoch_callback is not None:
            epoch_callback(train_epoch, validation_epoch)

    return TrainingHistory(
        step_logs=tuple(all_step_logs),
        epoch_logs=tuple(all_epoch_logs),
        final_epoch=final_epoch,
        global_step=global_step,
    )
