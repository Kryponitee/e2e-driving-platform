from pathlib import Path

import pytest

from e2e.storage import check_storage, storage_spec_from_mapping


def _config(dataset_root: Path, artifact_root: Path) -> dict:
    return {
        "schema_version": 1,
        "paths": {
            "dataset_root": str(dataset_root),
            "artifact_root": str(artifact_root),
        },
        "storage": {
            "managed_directories": [
                "experiments",
                "checkpoints",
                "cache",
                "pretrained",
            ],
            "minimum_free_gib": 0,
        },
        "checkpoint_retention": {
            "keep_best": True,
            "keep_last": True,
            "keep_recent": 3,
            "require_confirmation_for": ["best", "whole_run", "milestone"],
        },
        "backup": {
            "critical_destination": "another_server_or_lab_storage",
            "record_checksum": True,
        },
    }


def test_check_storage_creates_only_managed_artifact_directories(tmp_path: Path) -> None:
    dataset_root = tmp_path / "datasets"
    dataset_root.mkdir()
    artifact_root = tmp_path / "artifacts"

    report = check_storage(
        storage_spec_from_mapping(_config(dataset_root, artifact_root)),
        create=True,
    )

    assert report["status"] == "passed"
    assert report["destructive_actions"] == "none"
    assert {path.name for path in artifact_root.iterdir()} == {
        "experiments",
        "checkpoints",
        "cache",
        "pretrained",
    }
    assert list(dataset_root.iterdir()) == []


def test_check_storage_fails_when_artifact_directories_are_missing(tmp_path: Path) -> None:
    dataset_root = tmp_path / "datasets"
    dataset_root.mkdir()

    report = check_storage(
        storage_spec_from_mapping(_config(dataset_root, tmp_path / "missing")),
        create=False,
    )

    assert report["status"] == "failed"
    assert report["checks"]["artifact_root"]["reason"] == "missing"


@pytest.mark.parametrize("unsafe_name", ["../escape", "nested/cache", "/absolute", ""])
def test_storage_config_rejects_unsafe_managed_directories(
    tmp_path: Path, unsafe_name: str
) -> None:
    config = _config(tmp_path / "datasets", tmp_path / "artifacts")
    config["storage"]["managed_directories"] = [unsafe_name]

    with pytest.raises(ValueError, match="unsafe managed directory"):
        storage_spec_from_mapping(config)


def test_storage_config_requires_manual_confirmation_for_best(tmp_path: Path) -> None:
    config = _config(tmp_path / "datasets", tmp_path / "artifacts")
    config["checkpoint_retention"]["require_confirmation_for"] = ["whole_run"]

    with pytest.raises(ValueError, match="must include 'best'"):
        storage_spec_from_mapping(config)
