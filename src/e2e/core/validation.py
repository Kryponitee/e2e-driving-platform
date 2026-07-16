"""Validation and compact summaries for public data contracts."""

from __future__ import annotations

from typing import Any

import numpy as np

from .contracts import (
    DRIVING_BATCH_VERSION,
    EGO_HISTORY_FEATURES,
    TRAJECTORY_FEATURES,
    DrivingBatch,
)


def _require_shape(name: str, array: np.ndarray, expected: tuple[int | None, ...]) -> None:
    if array.ndim != len(expected):
        raise ValueError(f"{name} must have {len(expected)} dimensions, got {array.shape}")
    for axis, (actual, required) in enumerate(zip(array.shape, expected)):
        if required is not None and actual != required:
            raise ValueError(
                f"{name} axis {axis} must have size {required}, got {array.shape}"
            )


def validate_driving_batch(batch: DrivingBatch) -> None:
    """Raise ``ValueError`` when a DrivingBatch violates the V1 contract."""

    if batch.ego_history is None:
        raise ValueError("ego_history is required")
    if batch.timestamps is None:
        raise ValueError("timestamps is required")
    if batch.target_trajectory is None:
        raise ValueError("target_trajectory is required")
    if batch.target_timestamps is None:
        raise ValueError("target_timestamps is required")

    _require_shape(
        "ego_history",
        batch.ego_history,
        (None, None, len(EGO_HISTORY_FEATURES)),
    )
    batch_size, history_frames, _ = batch.ego_history.shape
    _require_shape("timestamps", batch.timestamps, (batch_size, history_frames))
    _require_shape(
        "target_trajectory",
        batch.target_trajectory,
        (batch_size, None, len(TRAJECTORY_FEATURES)),
    )
    future_frames = batch.target_trajectory.shape[1]
    _require_shape(
        "target_timestamps",
        batch.target_timestamps,
        (batch_size, future_frames),
    )

    for name, array in (
        ("ego_history", batch.ego_history),
        ("timestamps", batch.timestamps),
        ("target_trajectory", batch.target_trajectory),
        ("target_timestamps", batch.target_timestamps),
    ):
        if array.dtype != np.float32:
            raise ValueError(f"{name} must use float32, got {array.dtype}")

    if batch.ego_history_mask is not None:
        _require_shape(
            "ego_history_mask",
            batch.ego_history_mask,
            (batch_size, history_frames),
        )
        if batch.ego_history_mask.dtype != np.bool_:
            raise ValueError("ego_history_mask must use bool")

    if batch.target_mask is not None:
        _require_shape("target_mask", batch.target_mask, (batch_size, future_frames))
        if batch.target_mask.dtype != np.bool_:
            raise ValueError("target_mask must use bool")

    if not np.allclose(batch.ego_history[:, -1, :3], 0.0, atol=1e-4):
        raise ValueError("the latest ego pose must be the local origin [0, 0, 0]")
    if not np.allclose(batch.timestamps[:, -1], 0.0, atol=1e-6):
        raise ValueError("the latest history timestamp must be 0 seconds")
    if np.any(np.diff(batch.timestamps, axis=1) < 0):
        raise ValueError("history timestamps must be non-decreasing")
    if np.any(batch.target_timestamps <= 0):
        raise ValueError("future timestamps must be positive")
    if np.any(np.diff(batch.target_timestamps, axis=1) <= 0):
        raise ValueError("future timestamps must be strictly increasing")

    if batch.camera_mask is not None:
        _require_shape(
            "camera_mask",
            batch.camera_mask,
            (batch_size, history_frames, len(batch.camera_names)),
        )
        if batch.camera_mask.dtype != np.bool_:
            raise ValueError("camera_mask must use bool")

    if batch.images:
        if batch.camera_mask is None:
            raise ValueError("camera_mask is required when images are present")
        if len(batch.images) != batch_size:
            raise ValueError("images must contain one history sequence per batch item")
        for batch_index, history in enumerate(batch.images):
            if len(history) != history_frames:
                raise ValueError("each images history must match ego_history time steps")
            for history_index, cameras in enumerate(history):
                if len(cameras) != len(batch.camera_names):
                    raise ValueError("each images frame must follow camera_names order")
                for camera_index, image in enumerate(cameras):
                    is_valid = bool(batch.camera_mask[batch_index, history_index, camera_index])
                    if image is None:
                        if is_valid:
                            raise ValueError("camera_mask cannot be true for a missing image")
                        continue
                    if not is_valid:
                        raise ValueError("camera_mask cannot be false for a present image")
                    _require_shape("camera image", image, (None, None, 3))
                    if image.dtype not in (np.uint8, np.float32):
                        raise ValueError("camera images must use uint8 or float32")

    if batch.intrinsics is not None:
        _require_shape(
            "intrinsics",
            batch.intrinsics,
            (batch_size, history_frames, len(batch.camera_names), 3, 3),
        )
    if batch.extrinsics is not None:
        _require_shape(
            "extrinsics",
            batch.extrinsics,
            (batch_size, history_frames, len(batch.camera_names), 4, 4),
        )

    if batch.route and len(batch.route) != batch_size:
        raise ValueError("route must contain one roadblock-id list per batch item")
    if len(batch.metadata) != batch_size:
        raise ValueError("metadata must contain one dictionary per batch item")
    for metadata in batch.metadata:
        if metadata.get("contract_version") != DRIVING_BATCH_VERSION:
            raise ValueError(
                f"metadata.contract_version must be {DRIVING_BATCH_VERSION!r}"
            )


def _array_description(array: np.ndarray | None) -> dict[str, Any] | None:
    if array is None:
        return None
    return {"shape": list(array.shape), "dtype": str(array.dtype)}


def _image_description(
    images: list[list[list[np.ndarray | None]]],
) -> dict[str, Any] | None:
    if not images:
        return None
    valid_images = [
        image
        for history in images
        for frame in history
        for image in frame
        if image is not None
    ]
    return {
        "container": "[batch][time][camera]",
        "valid_count": len(valid_images),
        "unique_shapes": sorted({tuple(image.shape) for image in valid_images}),
        "dtypes": sorted({str(image.dtype) for image in valid_images}),
    }


def describe_driving_batch(batch: DrivingBatch) -> dict[str, Any]:
    """Return a JSON-serializable shape/dtype summary without dumping raw data."""

    return {
        "contract_version": DRIVING_BATCH_VERSION,
        "camera_names": list(batch.camera_names),
        "images": _image_description(batch.images),
        "camera_mask": _array_description(batch.camera_mask),
        "intrinsics": _array_description(batch.intrinsics),
        "extrinsics": _array_description(batch.extrinsics),
        "ego_history": _array_description(batch.ego_history),
        "ego_history_mask": _array_description(batch.ego_history_mask),
        "timestamps": _array_description(batch.timestamps),
        "target_trajectory": _array_description(batch.target_trajectory),
        "target_mask": _array_description(batch.target_mask),
        "target_timestamps": _array_description(batch.target_timestamps),
        "route_lengths": [len(route) for route in batch.route],
        "metadata": batch.metadata,
        "sensor_keys": sorted(batch.sensors),
    }
