"""Framework-aware training utilities kept outside inference contracts."""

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
    "EpochLog",
    "StepLog",
    "TrainingHistory",
    "TrajectoryLossResult",
    "TrajectoryTrainingBatch",
    "build_trajectory_training_batch",
    "fit_trajectory_planner",
    "run_training_epoch",
    "run_validation_epoch",
    "trajectory_regression_loss",
]
