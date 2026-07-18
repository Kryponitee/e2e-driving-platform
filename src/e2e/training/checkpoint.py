"""Atomic checkpoint save, retention, and resume helpers."""

from __future__ import annotations

import json
import math
import os
import re
import shutil
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any

try:
    import torch
except ModuleNotFoundError:  # Keep lightweight installs importable without PyTorch.
    torch = None


CHECKPOINT_SCHEMA_VERSION = 1
_EPOCH_FILE_PATTERN = re.compile(r"^epoch-(\d{4,})\.pt$")
_RUN_MARKER_NAME = ".e2e-checkpoint-run.json"


@dataclass(frozen=True)
class CheckpointSaveResult:
    """Paths and retention actions produced by one save."""

    epoch_path: Path
    last_path: Path
    best_path: Path
    is_best: bool
    best_metric: float
    removed_epoch_paths: tuple[Path, ...]


@dataclass(frozen=True)
class LoadedCheckpoint:
    """Training progress restored from a validated checkpoint."""

    path: Path
    epoch: int
    global_step: int
    validation_metric: float
    best_metric: float
    metadata: dict[str, Any]


def _require_torch() -> None:
    if torch is None:
        raise ModuleNotFoundError(
            "checkpoint management requires the pinned PyTorch environment; "
            "see docs/environment_baseline.md"
        )


def _safe_metadata_value(value: Any) -> bool:
    if value is None or isinstance(value, (str, bool, int)):
        return True
    if isinstance(value, float):
        return math.isfinite(value)
    if isinstance(value, (list, tuple)):
        return all(_safe_metadata_value(item) for item in value)
    if isinstance(value, dict):
        return all(
            isinstance(key, str) and _safe_metadata_value(item)
            for key, item in value.items()
        )
    return False


def _validate_metadata(metadata: dict[str, Any]) -> None:
    if not isinstance(metadata, dict) or not _safe_metadata_value(metadata):
        raise ValueError("checkpoint metadata must contain only JSON-safe finite values")


def _atomic_torch_save(payload: dict[str, Any], destination: Path) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w+b",
            prefix=f".{destination.name}.",
            suffix=".tmp",
            dir=destination.parent,
            delete=False,
        ) as handle:
            temporary_path = Path(handle.name)
            torch.save(payload, handle)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary_path, destination)
    finally:
        if temporary_path is not None:
            temporary_path.unlink(missing_ok=True)


def _atomic_copy(source: Path, destination: Path) -> None:
    temporary_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w+b",
            prefix=f".{destination.name}.",
            suffix=".tmp",
            dir=destination.parent,
            delete=False,
        ) as handle:
            temporary_path = Path(handle.name)
            with source.open("rb") as source_handle:
                shutil.copyfileobj(source_handle, handle)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary_path, destination)
    finally:
        if temporary_path is not None:
            temporary_path.unlink(missing_ok=True)


def _atomic_json_save(payload: dict[str, Any], destination: Path) -> None:
    temporary_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            newline="\n",
            prefix=f".{destination.name}.",
            suffix=".tmp",
            dir=destination.parent,
            delete=False,
        ) as handle:
            temporary_path = Path(handle.name)
            json.dump(payload, handle, ensure_ascii=False, indent=2, sort_keys=True)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary_path, destination)
    finally:
        if temporary_path is not None:
            temporary_path.unlink(missing_ok=True)


def _read_payload(path: Path, *, map_location: Any = "cpu") -> dict[str, Any]:
    _require_torch()
    if not path.is_file():
        raise FileNotFoundError(f"checkpoint does not exist: {path}")
    payload = torch.load(path, map_location=map_location, weights_only=True)
    if not isinstance(payload, dict):
        raise ValueError("checkpoint payload must be a mapping")
    if payload.get("schema_version") != CHECKPOINT_SCHEMA_VERSION:
        raise ValueError(
            f"checkpoint schema_version must be {CHECKPOINT_SCHEMA_VERSION}"
        )
    required = {
        "epoch",
        "global_step",
        "validation_metric",
        "best_metric",
        "planner_state_dict",
        "optimizer_state_dict",
        "metadata",
    }
    missing = sorted(required.difference(payload))
    if missing:
        raise ValueError(f"checkpoint is missing required fields: {missing}")
    if not isinstance(payload["epoch"], int) or payload["epoch"] <= 0:
        raise ValueError("checkpoint epoch must be a positive integer")
    if not isinstance(payload["global_step"], int) or payload["global_step"] < 0:
        raise ValueError("checkpoint global_step must be a non-negative integer")
    for name in ("validation_metric", "best_metric"):
        if (
            not isinstance(payload[name], (int, float))
            or isinstance(payload[name], bool)
            or not math.isfinite(payload[name])
        ):
            raise ValueError(f"checkpoint {name} must be finite")
    _validate_metadata(payload["metadata"])
    return payload


class CheckpointManager:
    """Manage one run directory without deleting protected checkpoint aliases."""

    def __init__(
        self,
        run_directory: str | Path,
        *,
        keep_recent: int = 3,
        mode: str = "min",
    ) -> None:
        _require_torch()
        if not isinstance(keep_recent, int) or isinstance(keep_recent, bool):
            raise ValueError("keep_recent must be a non-negative integer")
        if keep_recent < 0:
            raise ValueError("keep_recent must be a non-negative integer")
        if mode not in {"min", "max"}:
            raise ValueError("checkpoint mode must be min or max")
        self.run_directory = Path(run_directory).expanduser()
        self.keep_recent = keep_recent
        self.mode = mode
        self.run_directory.mkdir(parents=True, exist_ok=True)
        self._initialize_run_marker()

    @property
    def run_marker_path(self) -> Path:
        return self.run_directory / _RUN_MARKER_NAME

    def _initialize_run_marker(self) -> None:
        if self.run_marker_path.exists():
            try:
                marker = json.loads(self.run_marker_path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError) as error:
                raise ValueError("checkpoint run marker is unreadable") from error
            if marker.get("schema_version") != CHECKPOINT_SCHEMA_VERSION:
                raise ValueError("checkpoint run marker has an unsupported schema")
            if marker.get("mode") != self.mode:
                raise ValueError("checkpoint mode must match the existing run marker")
            return

        if any(self.run_directory.iterdir()):
            raise ValueError(
                "refusing to manage a non-empty directory without an E2E checkpoint marker"
            )
        _atomic_json_save(
            {
                "schema_version": CHECKPOINT_SCHEMA_VERSION,
                "managed_by": "e2e.training.CheckpointManager",
                "mode": self.mode,
            },
            self.run_marker_path,
        )

    @property
    def best_path(self) -> Path:
        return self.run_directory / "best.pt"

    @property
    def last_path(self) -> Path:
        return self.run_directory / "last.pt"

    @property
    def metadata_path(self) -> Path:
        return self.run_directory / "metadata.yaml"

    def _current_best_metric(self) -> float | None:
        if self.metadata_path.exists():
            try:
                metadata = json.loads(self.metadata_path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError) as error:
                raise ValueError("checkpoint metadata index is unreadable") from error
            if metadata.get("schema_version") != CHECKPOINT_SCHEMA_VERSION:
                raise ValueError("checkpoint metadata index has an unsupported schema")
            best_metric = metadata.get("best_metric")
            if (
                not isinstance(best_metric, (int, float))
                or isinstance(best_metric, bool)
                or not math.isfinite(best_metric)
            ):
                raise ValueError("checkpoint metadata best_metric must be finite")
            return float(best_metric)
        if not self.best_path.exists():
            return None
        return float(_read_payload(self.best_path)["best_metric"])

    def _is_better(self, candidate: float, current: float | None) -> bool:
        if current is None:
            return True
        return candidate < current if self.mode == "min" else candidate > current

    def _epoch_files(self) -> list[tuple[int, Path]]:
        matches = []
        for path in self.run_directory.iterdir():
            match = _EPOCH_FILE_PATTERN.fullmatch(path.name)
            if path.is_file() and match is not None:
                matches.append((int(match.group(1)), path))
        return sorted(matches)

    def _prune_epoch_files(self) -> tuple[Path, ...]:
        epoch_files = self._epoch_files()
        remove_count = max(0, len(epoch_files) - self.keep_recent)
        removed = []
        for _, path in epoch_files[:remove_count]:
            path.unlink()
            removed.append(path)
        return tuple(removed)

    def save(
        self,
        planner: Any,
        optimizer: Any,
        *,
        epoch: int,
        global_step: int,
        validation_metric: float,
        metadata: dict[str, Any] | None = None,
    ) -> CheckpointSaveResult:
        """Atomically save one epoch, update aliases, and prune ordinary epochs."""

        if not isinstance(epoch, int) or isinstance(epoch, bool) or epoch <= 0:
            raise ValueError("epoch must be a positive integer")
        if (
            not isinstance(global_step, int)
            or isinstance(global_step, bool)
            or global_step < 0
        ):
            raise ValueError("global_step must be a non-negative integer")
        if isinstance(validation_metric, bool):
            raise ValueError("validation_metric must be finite")
        metric = float(validation_metric)
        if not math.isfinite(metric):
            raise ValueError("validation_metric must be finite")
        safe_metadata = {} if metadata is None else dict(metadata)
        _validate_metadata(safe_metadata)

        previous_best = self._current_best_metric()
        is_best = self._is_better(metric, previous_best)
        best_metric = metric if is_best else float(previous_best)
        payload = {
            "schema_version": CHECKPOINT_SCHEMA_VERSION,
            "epoch": epoch,
            "global_step": global_step,
            "validation_metric": metric,
            "best_metric": best_metric,
            "planner_state_dict": planner.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "metadata": safe_metadata,
        }
        epoch_path = self.run_directory / f"epoch-{epoch:04d}.pt"
        _atomic_torch_save(payload, epoch_path)
        _atomic_copy(epoch_path, self.last_path)
        if is_best:
            _atomic_copy(epoch_path, self.best_path)
        removed = self._prune_epoch_files()
        recent_files = [path.name for _, path in self._epoch_files()]
        _atomic_json_save(
            {
                "schema_version": CHECKPOINT_SCHEMA_VERSION,
                "latest_epoch": epoch,
                "global_step": global_step,
                "best_metric": best_metric,
                "mode": self.mode,
                "keep_recent": self.keep_recent,
                "files": {
                    "best": self.best_path.name,
                    "last": self.last_path.name,
                    "recent_epochs": recent_files,
                },
            },
            self.metadata_path,
        )
        return CheckpointSaveResult(
            epoch_path=epoch_path,
            last_path=self.last_path,
            best_path=self.best_path,
            is_best=is_best,
            best_metric=best_metric,
            removed_epoch_paths=removed,
        )


def load_checkpoint(
    checkpoint: str | Path,
    planner: Any,
    optimizer: Any | None = None,
    *,
    map_location: Any = "cpu",
    strict: bool = True,
) -> LoadedCheckpoint:
    """Restore planner and optional optimizer state from a validated checkpoint."""

    path = Path(checkpoint).expanduser()
    if path.is_dir():
        path = path / "last.pt"
    payload = _read_payload(path, map_location=map_location)
    planner.load_state_dict(payload["planner_state_dict"], strict=strict)
    if optimizer is not None:
        optimizer.load_state_dict(payload["optimizer_state_dict"])
    return LoadedCheckpoint(
        path=path,
        epoch=int(payload["epoch"]),
        global_step=int(payload["global_step"]),
        validation_metric=float(payload["validation_metric"]),
        best_metric=float(payload["best_metric"]),
        metadata=dict(payload["metadata"]),
    )
