import json

import pytest

torch = pytest.importorskip("torch")

from e2e.training import CheckpointManager, load_checkpoint  # noqa: E402


def _model_and_optimizer():
    planner = torch.nn.Sequential(
        torch.nn.Linear(4, 8),
        torch.nn.ReLU(),
        torch.nn.Linear(8, 3),
    )
    optimizer = torch.optim.Adam(planner.parameters(), lr=0.01)
    return planner, optimizer


def _take_optimizer_step(planner, optimizer) -> None:
    optimizer.zero_grad(set_to_none=True)
    loss = planner(torch.ones((2, 4))).square().mean()
    loss.backward()
    optimizer.step()


def test_checkpoint_round_trip_restores_planner_and_optimizer(tmp_path) -> None:
    planner, optimizer = _model_and_optimizer()
    _take_optimizer_step(planner, optimizer)
    expected_parameters = [parameter.detach().clone() for parameter in planner.parameters()]
    manager = CheckpointManager(tmp_path, keep_recent=3)

    result = manager.save(
        planner,
        optimizer,
        epoch=2,
        global_step=17,
        validation_metric=0.75,
        metadata={"experiment": "round-trip", "seed": 7},
    )
    with torch.no_grad():
        for parameter in planner.parameters():
            parameter.add_(100.0)
    optimizer.param_groups[0]["lr"] = 0.5

    loaded = load_checkpoint(result.last_path, planner, optimizer)

    assert loaded.epoch == 2
    assert loaded.global_step == 17
    assert loaded.validation_metric == pytest.approx(0.75)
    assert loaded.metadata == {"experiment": "round-trip", "seed": 7}
    assert optimizer.param_groups[0]["lr"] == pytest.approx(0.01)
    assert all(
        torch.equal(expected, actual)
        for expected, actual in zip(expected_parameters, planner.parameters())
    )


def test_checkpoint_keeps_best_last_and_only_three_recent_epochs(tmp_path) -> None:
    planner, optimizer = _model_and_optimizer()
    manager = CheckpointManager(tmp_path, keep_recent=3, mode="min")
    (tmp_path / "milestone.pt").write_text("protected", encoding="utf-8")
    (tmp_path / "epoch-notes.pt").write_text("unrelated", encoding="utf-8")

    metrics = [5.0, 4.0, 6.0, 7.0, 8.0]
    for epoch, metric in enumerate(metrics, start=1):
        with torch.no_grad():
            next(planner.parameters()).fill_(float(epoch))
        manager.save(
            planner,
            optimizer,
            epoch=epoch,
            global_step=epoch * 10,
            validation_metric=metric,
        )

    assert sorted(path.name for path in tmp_path.glob("epoch-[0-9]*.pt")) == [
        "epoch-0003.pt",
        "epoch-0004.pt",
        "epoch-0005.pt",
    ]
    assert load_checkpoint(manager.best_path, planner).epoch == 2
    assert load_checkpoint(manager.last_path, planner).epoch == 5
    assert (tmp_path / "milestone.pt").read_text(encoding="utf-8") == "protected"
    assert (tmp_path / "epoch-notes.pt").read_text(encoding="utf-8") == "unrelated"
    assert list(tmp_path.glob("*.tmp")) == []

    metadata = json.loads(manager.metadata_path.read_text(encoding="utf-8"))
    assert metadata["best_metric"] == pytest.approx(4.0)
    assert metadata["files"]["recent_epochs"] == [
        "epoch-0003.pt",
        "epoch-0004.pt",
        "epoch-0005.pt",
    ]


def test_checkpoint_directory_load_defaults_to_last(tmp_path) -> None:
    planner, optimizer = _model_and_optimizer()
    manager = CheckpointManager(tmp_path)
    manager.save(
        planner,
        optimizer,
        epoch=4,
        global_step=40,
        validation_metric=1.0,
    )

    loaded = load_checkpoint(tmp_path, planner, optimizer)

    assert loaded.path == manager.last_path
    assert loaded.epoch == 4


def test_checkpoint_rejects_unknown_schema(tmp_path) -> None:
    planner, _ = _model_and_optimizer()
    checkpoint_path = tmp_path / "bad.pt"
    torch.save({"schema_version": 999}, checkpoint_path)

    with pytest.raises(ValueError, match="schema_version"):
        load_checkpoint(checkpoint_path, planner)


def test_checkpoint_rejects_unsafe_metadata(tmp_path) -> None:
    planner, optimizer = _model_and_optimizer()
    manager = CheckpointManager(tmp_path)

    with pytest.raises(ValueError, match="JSON-safe"):
        manager.save(
            planner,
            optimizer,
            epoch=1,
            global_step=1,
            validation_metric=1.0,
            metadata={"unsafe": object()},
        )


def test_checkpoint_refuses_unmanaged_non_empty_directory(tmp_path) -> None:
    (tmp_path / "raw-data.bin").write_bytes(b"must-not-touch")

    with pytest.raises(ValueError, match="refusing to manage"):
        CheckpointManager(tmp_path)

    assert (tmp_path / "raw-data.bin").read_bytes() == b"must-not-touch"
