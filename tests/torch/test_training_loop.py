import numpy as np
import pytest

torch = pytest.importorskip("torch")

from e2e.core import (  # noqa: E402
    DRIVING_BATCH_VERSION,
    SCENE_REPRESENTATION_VERSION,
    DrivingBatch,
    SceneRepresentation,
)
from e2e.models.planners import RegressionPlanner  # noqa: E402
from e2e.training import (  # noqa: E402
    CheckpointManager,
    TrajectoryTrainingBatch,
    build_trajectory_training_batch,
    fit_trajectory_planner,
    load_checkpoint,
    run_validation_epoch,
)


def _training_batch(*, target_offset: float = 0.0) -> TrajectoryTrainingBatch:
    batch_size = 2
    future_times = np.asarray(
        [[0.5, 1.0, 1.5], [0.5, 1.0, 1.5]],
        dtype=np.float32,
    )
    targets = np.zeros((batch_size, 3, 3), dtype=np.float32)
    targets[:, :, 0] = future_times + target_offset
    target_mask = np.asarray(
        [[True, True, True], [True, True, False]],
        dtype=np.bool_,
    )
    targets[1, 2, :] = np.nan
    batch = DrivingBatch(
        ego_history=np.asarray(
            [
                [[-0.5, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0], [0.0] * 7],
                [[-0.5, 0.1, 0.0, 1.2, 0.0, 0.0, 0.0], [0.0] * 7],
            ],
            dtype=np.float32,
        ),
        ego_history_mask=np.ones((batch_size, 2), dtype=np.bool_),
        route=[[], []],
        timestamps=np.asarray([[-0.5, 0.0], [-0.5, 0.0]], dtype=np.float32),
        target_trajectory=targets,
        target_mask=target_mask,
        target_timestamps=future_times,
        metadata=[
            {
                "contract_version": DRIVING_BATCH_VERSION,
                "dataset": "synthetic_fixture",
                "token": f"sample-{index}",
            }
            for index in range(batch_size)
        ],
    )
    scene = SceneRepresentation(
        tokens=np.ones((batch_size, 2, 4), dtype=np.float32),
        valid_mask=np.ones((batch_size, 2), dtype=np.bool_),
        metadata=[
            {
                "contract_version": SCENE_REPRESENTATION_VERSION,
                "encoder_name": "synthetic_fixture",
                "feature_frame": "current_ego_rear_axle",
            }
            for _ in range(batch_size)
        ],
    )
    return build_trajectory_training_batch(batch, scene)


def test_training_batch_builder_keeps_labels_outside_planner_input() -> None:
    training_batch = _training_batch()

    assert isinstance(training_batch, TrajectoryTrainingBatch)
    assert training_batch.targets.shape == (2, 3, 3)
    assert training_batch.valid_mask.shape == (2, 3)
    assert not hasattr(training_batch.inputs, "target_trajectory")
    assert not hasattr(training_batch.inputs, "target_mask")


def test_fit_updates_parameters_and_records_required_metrics() -> None:
    torch.manual_seed(7)
    planner = RegressionPlanner(scene_feature_dim=4, hidden_dim=8)
    optimizer = torch.optim.SGD(planner.parameters(), lr=0.05)
    before = [parameter.detach().clone() for parameter in planner.parameters()]

    history = fit_trajectory_planner(
        planner,
        optimizer,
        [_training_batch(), _training_batch(target_offset=0.2)],
        [_training_batch(target_offset=0.1)],
        epochs=2,
    )

    assert any(
        not torch.equal(previous, current)
        for previous, current in zip(before, planner.parameters())
    )
    assert len(history.step_logs) == 6
    assert [(log.epoch, log.split) for log in history.epoch_logs] == [
        (1, "train"),
        (1, "validation"),
        (2, "train"),
        (2, "validation"),
    ]
    assert history.step_logs[0].step == 1
    assert history.step_logs[0].learning_rates == pytest.approx((0.05,))
    assert history.step_logs[2].learning_rates == ()
    assert all(np.isfinite(log.total_loss) for log in history.step_logs)
    assert all(log.valid_pose_count > 0 for log in history.epoch_logs)


def test_validation_does_not_update_parameters_and_restores_mode() -> None:
    planner = RegressionPlanner(scene_feature_dim=4, hidden_dim=8)
    planner.train()
    before = [parameter.detach().clone() for parameter in planner.parameters()]

    step_logs, epoch_log = run_validation_epoch(
        planner,
        [_training_batch()],
        epoch=3,
    )

    assert planner.training is True
    assert all(
        torch.equal(previous, current)
        for previous, current in zip(before, planner.parameters())
    )
    assert step_logs[0].split == "validation"
    assert epoch_log.epoch == 3
    assert epoch_log.steps == 1


def test_fit_calls_batch_factories_for_every_epoch() -> None:
    planner = RegressionPlanner(scene_feature_dim=4, hidden_dim=8)
    optimizer = torch.optim.Adam(planner.parameters(), lr=1e-3)
    calls = {"train": 0, "validation": 0}

    def train_batches():
        calls["train"] += 1
        return [_training_batch()]

    def validation_batches():
        calls["validation"] += 1
        return [_training_batch()]

    fit_trajectory_planner(
        planner,
        optimizer,
        train_batches,
        validation_batches,
        epochs=3,
    )

    assert calls == {"train": 3, "validation": 3}


def test_fit_reports_completed_epochs_to_callback() -> None:
    planner = RegressionPlanner(scene_feature_dim=4, hidden_dim=8)
    optimizer = torch.optim.Adam(planner.parameters(), lr=1e-3)
    callbacks = []

    fit_trajectory_planner(
        planner,
        optimizer,
        [_training_batch()],
        [_training_batch()],
        epochs=2,
        epoch_callback=lambda train, validation: callbacks.append((train, validation)),
    )

    assert [validation.epoch for _, validation in callbacks] == [1, 2]
    assert all(train.split == "train" for train, _ in callbacks)
    assert all(validation.split == "validation" for _, validation in callbacks)


def test_fit_rejects_empty_training_split() -> None:
    planner = RegressionPlanner(scene_feature_dim=4, hidden_dim=8)
    optimizer = torch.optim.SGD(planner.parameters(), lr=0.01)

    with pytest.raises(ValueError, match="train batches"):
        fit_trajectory_planner(
            planner,
            optimizer,
            [],
            [_training_batch()],
            epochs=1,
        )


def test_fit_can_resume_epoch_and_global_step_from_checkpoint(tmp_path) -> None:
    planner = RegressionPlanner(scene_feature_dim=4, hidden_dim=8)
    optimizer = torch.optim.Adam(planner.parameters(), lr=1e-3)
    manager = CheckpointManager(tmp_path, keep_recent=3)

    first_history = fit_trajectory_planner(
        planner,
        optimizer,
        [_training_batch()],
        [_training_batch()],
        epochs=2,
        checkpoint_manager=manager,
    )
    restored_planner = RegressionPlanner(scene_feature_dim=4, hidden_dim=8)
    restored_optimizer = torch.optim.Adam(restored_planner.parameters(), lr=1e-3)
    restored = load_checkpoint(tmp_path, restored_planner, restored_optimizer)
    resumed_history = fit_trajectory_planner(
        restored_planner,
        restored_optimizer,
        [_training_batch()],
        [_training_batch()],
        epochs=1,
        start_epoch=restored.epoch,
        global_step=restored.global_step,
        checkpoint_manager=manager,
    )

    assert first_history.final_epoch == 2
    assert first_history.global_step == 2
    assert restored.epoch == 2
    assert resumed_history.final_epoch == 3
    assert resumed_history.global_step == 3
    assert load_checkpoint(tmp_path, restored_planner).epoch == 3
