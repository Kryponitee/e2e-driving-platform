"""Framework-aware training utilities kept outside inference contracts."""

from .checkpoint import (
    CHECKPOINT_SCHEMA_VERSION,
    CheckpointManager,
    CheckpointSaveResult,
    LoadedCheckpoint,
    load_checkpoint,
)
from .tiny_overfit import TinyOverfitResult, build_tiny_overfit_batch, run_tiny_overfit
from .training_loop import (
    EpochLog,
    StepLog,
    TrainingHistory,
    TrajectoryTrainingBatch,
    build_trajectory_training_batch,
    fit_trajectory_planner,
    run_training_epoch,
    run_validation_epoch,
)
from .trajectory_loss import TrajectoryLossResult, trajectory_regression_loss

__all__ = [
    "CHECKPOINT_SCHEMA_VERSION",
    "CheckpointManager",
    "CheckpointSaveResult",
    "EpochLog",
    "LoadedCheckpoint",
    "StepLog",
    "TrainingHistory",
    "TinyOverfitResult",
    "TrajectoryLossResult",
    "TrajectoryTrainingBatch",
    "build_trajectory_training_batch",
    "build_tiny_overfit_batch",
    "fit_trajectory_planner",
    "load_checkpoint",
    "run_training_epoch",
    "run_tiny_overfit",
    "run_validation_epoch",
    "trajectory_regression_loss",
]
