import numpy as np
import pytest

from e2e.core import (
    DRIVING_BATCH_VERSION,
    DrivingBatch,
    PlannerInput,
    TrajectorySet,
    build_planner_input,
    describe_planner_input,
    validate_planner_input,
)
from e2e.models.planners import BasePlanner, ConstantVelocityPlanner, run_planner


def _batch() -> DrivingBatch:
    return DrivingBatch(
        ego_history=np.asarray(
            [
                [
                    [-2.0, 0.0, 0.0, 4.0, 0.5, 0.0, 0.0],
                    [-1.0, 0.0, 0.0, 4.0, 0.5, 0.0, 0.0],
                    [0.0, 0.0, 0.0, 4.0, 0.5, 0.0, 0.0],
                ]
            ],
            dtype=np.float32,
        ),
        ego_history_mask=np.ones((1, 3), dtype=np.bool_),
        route=[["roadblock-1"]],
        timestamps=np.asarray([[-1.0, -0.5, 0.0]], dtype=np.float32),
        target_trajectory=np.zeros((1, 3, 3), dtype=np.float32),
        target_mask=np.ones((1, 3), dtype=np.bool_),
        target_timestamps=np.asarray([[0.5, 1.0, 1.5]], dtype=np.float32),
        metadata=[
            {
                "contract_version": DRIVING_BATCH_VERSION,
                "dataset": "fixture",
                "token": "token-a",
            }
        ],
    )


def test_build_planner_input_excludes_future_ground_truth() -> None:
    batch = _batch()

    inputs = build_planner_input(batch, future_steps=2)
    summary = describe_planner_input(inputs)

    assert not hasattr(inputs, "target_trajectory")
    assert not hasattr(inputs, "target_mask")
    assert inputs.future_timestamps.shape == (1, 2)
    assert summary["contains_future_ground_truth"] is False
    assert inputs.ego_history is not batch.ego_history
    assert inputs.metadata is not batch.metadata


def test_constant_velocity_planner_uses_shared_runner() -> None:
    inputs = build_planner_input(_batch())
    planner = ConstantVelocityPlanner()

    assert isinstance(planner, BasePlanner)
    output = run_planner(planner, inputs)

    expected = np.asarray(
        [[2.0, 0.25], [4.0, 0.5], [6.0, 0.75]],
        dtype=np.float32,
    )
    assert output.trajectories.shape == (1, 1, 3, 3)
    assert np.allclose(output.trajectories[0, 0, :, :2], expected)
    assert output.metadata[0]["planner_name"] == "constant_velocity"
    assert output.diagnostics["planner_name"] == "constant_velocity"
    assert output.diagnostics["latency_ms"] >= 0.0


class _ArrayPlanner:
    name = "array_planner"

    def predict(self, inputs: PlannerInput) -> np.ndarray:
        return np.zeros((1, 1, 1, 3), dtype=np.float32)


def test_runner_rejects_non_trajectory_set_output() -> None:
    with pytest.raises(TypeError, match="must return TrajectorySet"):
        run_planner(_ArrayPlanner(), build_planner_input(_batch()))  # type: ignore[arg-type]


class _WrongTimestampPlanner:
    name = "wrong_timestamps"

    def predict(self, inputs: PlannerInput) -> TrajectorySet:
        output = ConstantVelocityPlanner(name=self.name).predict(inputs)
        output.timestamps = output.timestamps + np.float32(0.1)
        return output


def test_runner_rejects_unrequested_timestamps() -> None:
    with pytest.raises(ValueError, match="must match requested"):
        run_planner(_WrongTimestampPlanner(), build_planner_input(_batch()))


def test_planner_input_requires_latest_history_state() -> None:
    inputs = build_planner_input(_batch())
    inputs.ego_history_mask[0, -1] = False

    with pytest.raises(ValueError, match="latest ego state must be valid"):
        validate_planner_input(inputs)


def test_build_planner_input_rejects_unsupported_horizon() -> None:
    with pytest.raises(ValueError, match=r"future_steps must be in \[1, 3\]"):
        build_planner_input(_batch(), future_steps=4)
