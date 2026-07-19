"""Deterministic synthetic tiny-overfit acceptance task."""

from __future__ import annotations

import math
import random
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Callable

import numpy as np

from e2e.core import (
    DRIVING_BATCH_VERSION,
    SCENE_REPRESENTATION_VERSION,
    DrivingBatch,
    SceneRepresentation,
)
from e2e.models.planners import RegressionPlanner

from .checkpoint import CheckpointManager, load_checkpoint
from .training_loop import (
    TrajectoryTrainingBatch,
    build_trajectory_training_batch,
    fit_trajectory_planner,
    run_validation_epoch,
)

try:
    import torch
except ModuleNotFoundError:  # Keep lightweight installs importable without PyTorch.
    torch = None


@dataclass(frozen=True)
class TinyOverfitResult:
    """Machine-readable acceptance result for the synthetic training smoke test."""

    status: str
    seed: int
    samples: int
    epochs: int
    device: str
    initial_validation_loss: float
    final_validation_loss: float
    best_validation_loss: float
    loss_ratio: float
    loss_ratio_threshold: float
    reload_max_abs_error: float
    final_epoch: int
    global_step: int
    checkpoint_directory: str
    recent_epoch_files: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-serializable result mapping."""

        return asdict(self)


def _require_torch() -> None:
    if torch is None:
        raise ModuleNotFoundError(
            "tiny overfit requires the pinned PyTorch environment; "
            "see docs/environment_baseline.md"
        )


def _set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.use_deterministic_algorithms(True)


def build_tiny_overfit_batch(
    *,
    seed: int = 7,
    samples: int = 8,
    scene_feature_dim: int = 4,
    future_frames: int = 4,
) -> TrajectoryTrainingBatch:
    """Create fixed observable inputs and analytically generated future trajectories."""

    if samples <= 0:
        raise ValueError("samples must be positive")
    if scene_feature_dim != 4:
        raise ValueError("tiny-overfit V1 uses scene_feature_dim=4")
    if future_frames <= 0:
        raise ValueError("future_frames must be positive")

    rng = np.random.default_rng(seed)
    scene_values = rng.uniform(-1.0, 1.0, size=(samples, scene_feature_dim)).astype(
        np.float32
    )
    speeds = rng.uniform(0.5, 2.0, size=(samples,)).astype(np.float32)
    lateral_speeds = rng.uniform(-0.2, 0.2, size=(samples,)).astype(np.float32)
    future_times = np.arange(1, future_frames + 1, dtype=np.float32) * 0.5

    ego_history = np.zeros((samples, 2, 7), dtype=np.float32)
    ego_history[:, 0, 0] = -0.5 * speeds
    ego_history[:, :, 3] = speeds[:, None]
    ego_history[:, :, 4] = lateral_speeds[:, None]
    targets = np.zeros((samples, future_frames, 3), dtype=np.float32)
    targets[:, :, 0] = (
        speeds[:, None] * future_times[None, :]
        + 0.25 * scene_values[:, 0, None]
        + 0.05 * future_times[None, :] ** 2
    )
    targets[:, :, 1] = (
        0.2 * scene_values[:, 1, None] * future_times[None, :]
        + 0.1 * scene_values[:, 3, None]
    )
    targets[:, :, 2] = 0.1 * scene_values[:, 2, None] * future_times[None, :]

    batch = DrivingBatch(
        ego_history=ego_history,
        ego_history_mask=np.ones((samples, 2), dtype=np.bool_),
        route=[[] for _ in range(samples)],
        timestamps=np.repeat(
            np.asarray([[-0.5, 0.0]], dtype=np.float32),
            samples,
            axis=0,
        ),
        target_trajectory=targets,
        target_mask=np.ones((samples, future_frames), dtype=np.bool_),
        target_timestamps=np.repeat(future_times[None, :], samples, axis=0),
        metadata=[
            {
                "contract_version": DRIVING_BATCH_VERSION,
                "dataset": "synthetic_tiny_overfit_v1",
                "token": f"tiny-{seed}-{index:02d}",
            }
            for index in range(samples)
        ],
    )
    scene = SceneRepresentation(
        tokens=np.repeat(scene_values[:, None, :], 2, axis=1),
        valid_mask=np.ones((samples, 2), dtype=np.bool_),
        metadata=[
            {
                "contract_version": SCENE_REPRESENTATION_VERSION,
                "encoder_name": "synthetic_tiny_overfit_v1",
                "feature_frame": "current_ego_rear_axle",
            }
            for _ in range(samples)
        ],
    )
    return build_trajectory_training_batch(batch, scene)


def _planner_predictions(planner: Any, batch: TrajectoryTrainingBatch) -> Any:
    was_training = bool(planner.training)
    try:
        planner.eval()
        with torch.no_grad():
            return planner(batch.inputs).detach().cpu()
    finally:
        planner.train(was_training)


def run_tiny_overfit(
    checkpoint_directory: str | Path,
    *,
    epochs: int = 120,
    seed: int = 7,
    samples: int = 8,
    learning_rate: float = 0.02,
    loss_ratio_threshold: float = 0.05,
    device: str = "cpu",
    progress_callback: Callable[[int, int, float], None] | None = None,
) -> TinyOverfitResult:
    """Train a tiny fixed task, reload ``last.pt``, and evaluate acceptance gates."""

    _require_torch()
    if epochs <= 0:
        raise ValueError("epochs must be positive")
    if learning_rate <= 0:
        raise ValueError("learning_rate must be positive")
    if not 0 < loss_ratio_threshold < 1:
        raise ValueError("loss_ratio_threshold must be between zero and one")
    if device.startswith("cuda") and not torch.cuda.is_available():
        raise ValueError("CUDA was requested but is unavailable")

    _set_seed(seed)
    torch_device = torch.device(device)
    batch = build_tiny_overfit_batch(seed=seed, samples=samples)
    planner = RegressionPlanner(scene_feature_dim=4, hidden_dim=32).to(torch_device)
    optimizer = torch.optim.Adam(planner.parameters(), lr=learning_rate)
    manager = CheckpointManager(checkpoint_directory, keep_recent=3, mode="min")

    def report_epoch(_train_log: Any, validation_log: Any) -> None:
        if progress_callback is not None:
            progress_callback(validation_log.epoch, epochs, validation_log.total_loss)

    _, initial_log = run_validation_epoch(planner, [batch], epoch=1)
    history = fit_trajectory_planner(
        planner,
        optimizer,
        [batch],
        [batch],
        epochs=epochs,
        checkpoint_manager=manager,
        epoch_callback=report_epoch,
    )
    validation_logs = [log for log in history.epoch_logs if log.split == "validation"]
    final_loss = validation_logs[-1].total_loss
    best_loss = min(log.total_loss for log in validation_logs)
    loss_ratio = final_loss / initial_log.total_loss

    predictions_before_reload = _planner_predictions(planner, batch)
    restored_planner = RegressionPlanner(scene_feature_dim=4, hidden_dim=32).to(torch_device)
    restored_optimizer = torch.optim.Adam(
        restored_planner.parameters(),
        lr=learning_rate,
    )
    restored = load_checkpoint(
        manager.last_path,
        restored_planner,
        restored_optimizer,
        map_location=torch_device,
    )
    predictions_after_reload = _planner_predictions(restored_planner, batch)
    reload_error = float(
        torch.max(torch.abs(predictions_before_reload - predictions_after_reload)).item()
    )

    passed = (
        math.isfinite(loss_ratio)
        and loss_ratio <= loss_ratio_threshold
        and reload_error <= 1e-7
        and restored.epoch == history.final_epoch
        and restored.global_step == history.global_step
    )
    recent_files = tuple(path.name for path in sorted(manager.run_directory.glob("epoch-*.pt")))
    return TinyOverfitResult(
        status="passed" if passed else "failed",
        seed=seed,
        samples=samples,
        epochs=epochs,
        device=str(torch_device),
        initial_validation_loss=initial_log.total_loss,
        final_validation_loss=final_loss,
        best_validation_loss=best_loss,
        loss_ratio=loss_ratio,
        loss_ratio_threshold=loss_ratio_threshold,
        reload_max_abs_error=reload_error,
        final_epoch=history.final_epoch,
        global_step=history.global_step,
        checkpoint_directory=str(manager.run_directory),
        recent_epoch_files=recent_files,
    )
