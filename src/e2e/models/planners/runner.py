"""Validated and timed execution of interchangeable planners."""

from __future__ import annotations

from time import perf_counter

import numpy as np

from e2e.core import (
    PlannerInput,
    TrajectorySet,
    validate_planner_input,
    validate_trajectory_set,
)

from .base import BasePlanner


def run_planner(planner: BasePlanner, inputs: PlannerInput) -> TrajectorySet:
    """Run one planner and enforce all input/output boundary contracts."""

    validate_planner_input(inputs)
    if not isinstance(planner.name, str) or not planner.name:
        raise ValueError("planner.name must be a non-empty string")

    start_time = perf_counter()
    output = planner.predict(inputs)
    latency_ms = (perf_counter() - start_time) * 1000.0

    if not isinstance(output, TrajectorySet):
        raise TypeError("planner.predict must return TrajectorySet")
    validate_trajectory_set(output)

    batch_size = inputs.ego_history.shape[0]
    if output.trajectories.shape[0] != batch_size:
        raise ValueError("planner output batch size must match PlannerInput")
    if output.timestamps.shape != inputs.future_timestamps.shape or not np.allclose(
        output.timestamps,
        inputs.future_timestamps,
        rtol=0.0,
        atol=1e-6,
    ):
        raise ValueError("planner output timestamps must match requested future timestamps")
    for metadata in output.metadata:
        if metadata["planner_name"] != planner.name:
            raise ValueError("output metadata.planner_name must match planner.name")

    output.diagnostics = dict(output.diagnostics)
    output.diagnostics["planner_name"] = planner.name
    output.diagnostics["latency_ms"] = latency_ms
    return output
