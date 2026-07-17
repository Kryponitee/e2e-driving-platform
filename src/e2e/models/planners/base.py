"""Structural interface implemented by every planner."""

from __future__ import annotations

from typing import Protocol, runtime_checkable

from e2e.core import PlannerInput, TrajectorySet


@runtime_checkable
class BasePlanner(Protocol):
    """Minimal inference contract compatible with Python and model wrappers."""

    @property
    def name(self) -> str:
        """Stable human-readable identifier stored in experiment outputs."""

        ...

    def predict(self, inputs: PlannerInput) -> TrajectorySet:
        """Generate candidate trajectories without accessing future labels."""

        ...
