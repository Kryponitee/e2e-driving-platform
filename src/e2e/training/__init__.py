"""Framework-aware training utilities kept outside inference contracts."""

from .trajectory_loss import TrajectoryLossResult, trajectory_regression_loss

__all__ = ["TrajectoryLossResult", "trajectory_regression_loss"]
