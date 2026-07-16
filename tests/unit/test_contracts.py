import numpy as np
import pytest

from e2e.core import (
    DRIVING_BATCH_VERSION,
    DrivingBatch,
    EvaluationReport,
    TrajectorySet,
    validate_driving_batch,
)


def test_driving_batch_has_independent_mutable_defaults() -> None:
    first = DrivingBatch()
    second = DrivingBatch()

    first.metadata.append({"token": "sample"})

    assert second.metadata == []


def test_trajectory_set_keeps_diagnostics() -> None:
    output = TrajectorySet(
        trajectories=[[[[0.0, 0.0]]]],
        scores=[[1.0]],
        diagnostics={"planner": "smoke"},
    )

    assert output.diagnostics["planner"] == "smoke"


def test_evaluation_report_defaults() -> None:
    report = EvaluationReport(metrics={"collision_rate": 0.0})

    assert report.failures == []
    assert report.latency == {}


def test_driving_batch_validation_rejects_nonzero_current_origin() -> None:
    batch = DrivingBatch(
        ego_history=np.asarray(
            [[[1.0, 0.0, 0.0, 2.0, 0.0, 0.0, 0.0]]],
            dtype=np.float32,
        ),
        ego_history_mask=np.ones((1, 1), dtype=np.bool_),
        timestamps=np.zeros((1, 1), dtype=np.float32),
        target_trajectory=np.zeros((1, 1, 3), dtype=np.float32),
        target_mask=np.ones((1, 1), dtype=np.bool_),
        target_timestamps=np.asarray([[0.5]], dtype=np.float32),
        metadata=[{"contract_version": DRIVING_BATCH_VERSION}],
    )

    with pytest.raises(ValueError, match="local origin"):
        validate_driving_batch(batch)
