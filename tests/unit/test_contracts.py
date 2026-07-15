from e2e.core import DrivingBatch, EvaluationReport, TrajectorySet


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

