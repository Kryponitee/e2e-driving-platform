"""Validation helpers for external datasets and experiment artifact storage."""

from __future__ import annotations

import os
import shutil
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any

DEFAULT_MANAGED_DIRECTORIES = ("experiments", "checkpoints", "cache", "pretrained")


@dataclass(frozen=True)
class StorageSpec:
    """Resolved machine-local storage settings."""

    dataset_root: Path
    artifact_root: Path
    managed_directories: tuple[str, ...] = DEFAULT_MANAGED_DIRECTORIES
    minimum_free_gib: float = 100.0
    checkpoint_retention: dict[str, Any] | None = None
    backup: dict[str, Any] | None = None


def _validate_managed_directory(name: str) -> None:
    path = Path(name)
    if not name or path.is_absolute() or len(path.parts) != 1 or name in {".", ".."}:
        raise ValueError(f"unsafe managed directory name: {name!r}")


def _validate_retention(policy: dict[str, Any]) -> None:
    if policy.get("keep_best") is not True:
        raise ValueError("checkpoint_retention.keep_best must be true")
    if policy.get("keep_last") is not True:
        raise ValueError("checkpoint_retention.keep_last must be true")
    keep_recent = policy.get("keep_recent")
    if not isinstance(keep_recent, int) or isinstance(keep_recent, bool) or keep_recent < 0:
        raise ValueError("checkpoint_retention.keep_recent must be a non-negative integer")
    confirmations = policy.get("require_confirmation_for", [])
    if not isinstance(confirmations, list) or "best" not in confirmations:
        raise ValueError(
            "checkpoint_retention.require_confirmation_for must include 'best'"
        )


def storage_spec_from_mapping(config: dict[str, Any]) -> StorageSpec:
    """Parse and validate a storage configuration mapping."""

    if config.get("schema_version") != 1:
        raise ValueError("storage config schema_version must be 1")

    paths = config.get("paths")
    storage = config.get("storage", {})
    retention = config.get("checkpoint_retention")
    backup = config.get("backup", {})
    if not isinstance(paths, dict):
        raise ValueError("storage config must contain a paths mapping")
    if not isinstance(storage, dict):
        raise ValueError("storage must be a mapping")
    if not isinstance(retention, dict):
        raise ValueError("checkpoint_retention must be a mapping")
    if not isinstance(backup, dict):
        raise ValueError("backup must be a mapping")

    dataset_root = paths.get("dataset_root")
    artifact_root = paths.get("artifact_root")
    if not isinstance(dataset_root, str) or not dataset_root.strip():
        raise ValueError("paths.dataset_root must be a non-empty string")
    if not isinstance(artifact_root, str) or not artifact_root.strip():
        raise ValueError("paths.artifact_root must be a non-empty string")
    if "<" in artifact_root or ">" in artifact_root:
        raise ValueError("replace the artifact_root placeholder in the local config")

    managed = storage.get("managed_directories", DEFAULT_MANAGED_DIRECTORIES)
    if not isinstance(managed, list) or not managed:
        raise ValueError("storage.managed_directories must be a non-empty list")
    if not all(isinstance(item, str) for item in managed):
        raise ValueError("all managed directory names must be strings")
    managed_directories = tuple(managed)
    if len(set(managed_directories)) != len(managed_directories):
        raise ValueError("managed directory names must be unique")
    for name in managed_directories:
        _validate_managed_directory(name)

    minimum_free_gib = storage.get("minimum_free_gib", 100)
    if (
        not isinstance(minimum_free_gib, (int, float))
        or isinstance(minimum_free_gib, bool)
        or minimum_free_gib < 0
    ):
        raise ValueError("storage.minimum_free_gib must be a non-negative number")

    _validate_retention(retention)
    return StorageSpec(
        dataset_root=Path(dataset_root).expanduser(),
        artifact_root=Path(artifact_root).expanduser(),
        managed_directories=managed_directories,
        minimum_free_gib=float(minimum_free_gib),
        checkpoint_retention=retention,
        backup=backup,
    )


def _directory_check(path: Path, *, writable: bool) -> dict[str, Any]:
    result: dict[str, Any] = {"path": str(path), "exists": path.exists()}
    if not path.exists():
        result.update(status="failed", reason="missing")
        return result
    if not path.is_dir():
        result.update(status="failed", reason="not_a_directory")
        return result
    try:
        next(path.iterdir(), None)
        result["readable"] = True
    except OSError as error:
        result.update(status="failed", readable=False, reason=f"read_error: {error}")
        return result

    if writable:
        try:
            descriptor, probe_name = tempfile.mkstemp(prefix=".e2e-storage-probe-", dir=path)
            os.close(descriptor)
            Path(probe_name).unlink()
            result["writable"] = True
        except OSError as error:
            result.update(status="failed", writable=False, reason=f"write_error: {error}")
            return result

    result["status"] = "passed"
    return result


def check_storage(spec: StorageSpec, *, create: bool = False) -> dict[str, Any]:
    """Validate storage paths, optionally creating only managed artifact directories."""

    dataset_root = spec.dataset_root.resolve()
    artifact_root = spec.artifact_root.resolve()
    if dataset_root == artifact_root:
        raise ValueError("artifact_root must not be the dataset_root itself")

    created: list[str] = []
    if create:
        candidates = (artifact_root,) + tuple(
            artifact_root / name for name in spec.managed_directories
        )
        for path in candidates:
            if not path.exists():
                path.mkdir(parents=True, exist_ok=True)
                created.append(str(path))

    checks = {
        "dataset_root": _directory_check(dataset_root, writable=False),
        "artifact_root": _directory_check(artifact_root, writable=True),
        "managed_directories": [
            _directory_check(artifact_root / name, writable=True)
            for name in spec.managed_directories
        ],
    }

    disk: dict[str, Any] = {
        "path": str(artifact_root),
        "minimum_free_gib": spec.minimum_free_gib,
    }
    if artifact_root.exists():
        usage = shutil.disk_usage(artifact_root)
        free_gib = usage.free / 1024**3
        disk.update(
            status="passed" if free_gib >= spec.minimum_free_gib else "failed",
            free_gib=round(free_gib, 2),
            total_gib=round(usage.total / 1024**3, 2),
        )
    else:
        disk.update(status="failed", reason="artifact_root_missing")
    checks["disk_space"] = disk

    statuses = [checks["dataset_root"]["status"], checks["artifact_root"]["status"]]
    statuses.extend(item["status"] for item in checks["managed_directories"])
    statuses.append(disk["status"])
    return {
        "schema_version": 1,
        "status": "passed" if all(status == "passed" for status in statuses) else "failed",
        "created": created,
        "checks": checks,
        "checkpoint_retention": spec.checkpoint_retention,
        "backup": spec.backup,
        "destructive_actions": "none",
    }
