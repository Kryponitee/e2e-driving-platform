"""Validation and compact summaries for public data contracts."""

from __future__ import annotations

from typing import Any

import numpy as np

from .contracts import (
    DRIVING_BATCH_VERSION,
    EGO_HISTORY_FEATURES,
    ENCODER_INPUT_VERSION,
    PLANNER_INPUT_VERSION,
    SCENE_REPRESENTATION_VERSION,
    TRAJECTORY_COORDINATE_FRAME,
    TRAJECTORY_FEATURES,
    TRAJECTORY_SET_VERSION,
    DrivingBatch,
    EncoderInput,
    PlannerInput,
    SceneRepresentation,
    TrajectorySet,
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


def validate_encoder_input(inputs: EncoderInput) -> None:
    """Raise ``ValueError`` when EncoderInput violates the observable-only V1 contract."""

    arrays = (
        ("camera_mask", inputs.camera_mask, np.bool_),
        ("ego_history", inputs.ego_history, np.float32),
        ("ego_history_mask", inputs.ego_history_mask, np.bool_),
        ("history_timestamps", inputs.history_timestamps, np.float32),
    )
    for name, array, dtype in arrays:
        if not isinstance(array, np.ndarray):
            raise ValueError(f"{name} must be a numpy array")
        if array.dtype != dtype:
            raise ValueError(f"{name} must use {dtype.__name__}, got {array.dtype}")

    _require_shape(
        "ego_history",
        inputs.ego_history,
        (None, None, len(EGO_HISTORY_FEATURES)),
    )
    batch_size, history_frames, _ = inputs.ego_history.shape
    if batch_size == 0 or history_frames == 0:
        raise ValueError("encoder input must have non-empty batch and history axes")
    _require_shape(
        "ego_history_mask",
        inputs.ego_history_mask,
        (batch_size, history_frames),
    )
    _require_shape(
        "history_timestamps",
        inputs.history_timestamps,
        (batch_size, history_frames),
    )
    _require_shape(
        "camera_mask",
        inputs.camera_mask,
        (batch_size, history_frames, len(inputs.camera_names)),
    )

    if not np.all(inputs.ego_history_mask[:, -1]):
        raise ValueError("the latest ego state must be valid")
    if not np.allclose(inputs.ego_history[:, -1, :3], 0.0, atol=1e-4):
        raise ValueError("the latest ego pose must be the local origin [0, 0, 0]")
    if not np.allclose(inputs.history_timestamps[:, -1], 0.0, atol=1e-6):
        raise ValueError("the latest history timestamp must be 0 seconds")
    if np.any(np.diff(inputs.history_timestamps, axis=1) < 0):
        raise ValueError("history timestamps must be non-decreasing")

    if inputs.images:
        if len(inputs.images) != batch_size:
            raise ValueError("images must contain one history sequence per batch item")
        for batch_index, history in enumerate(inputs.images):
            if len(history) != history_frames:
                raise ValueError("each images history must match ego_history time steps")
            for history_index, cameras in enumerate(history):
                if len(cameras) != len(inputs.camera_names):
                    raise ValueError("each images frame must follow camera_names order")
                for camera_index, image in enumerate(cameras):
                    is_valid = bool(
                        inputs.camera_mask[batch_index, history_index, camera_index]
                    )
                    if image is None:
                        if is_valid:
                            raise ValueError("camera_mask cannot be true for a missing image")
                        continue
                    if not is_valid:
                        raise ValueError("camera_mask cannot be false for a present image")
                    _require_shape("camera image", image, (None, None, 3))

    if inputs.intrinsics is not None:
        _require_shape(
            "intrinsics",
            inputs.intrinsics,
            (batch_size, history_frames, len(inputs.camera_names), 3, 3),
        )
    if inputs.extrinsics is not None:
        _require_shape(
            "extrinsics",
            inputs.extrinsics,
            (batch_size, history_frames, len(inputs.camera_names), 4, 4),
        )
    if len(inputs.route) != batch_size:
        raise ValueError("route must contain one roadblock-id list per batch item")
    if len(inputs.metadata) != batch_size:
        raise ValueError("metadata must contain one dictionary per batch item")
    for metadata in inputs.metadata:
        if not isinstance(metadata, dict):
            raise ValueError("each encoder input metadata item must be a dictionary")
        if metadata.get("encoder_input_version") != ENCODER_INPUT_VERSION:
            raise ValueError(
                f"metadata.encoder_input_version must be {ENCODER_INPUT_VERSION!r}"
            )
        if metadata.get("coordinate_frame") != TRAJECTORY_COORDINATE_FRAME:
            raise ValueError(
                f"metadata.coordinate_frame must be {TRAJECTORY_COORDINATE_FRAME!r}"
            )
    if not isinstance(inputs.sensors, dict):
        raise ValueError("sensors must be a dictionary")


def describe_encoder_input(inputs: EncoderInput) -> dict[str, Any]:
    """Return a compact summary proving the Encoder boundary excludes future labels."""

    return {
        "encoder_input_version": ENCODER_INPUT_VERSION,
        "camera_names": list(inputs.camera_names),
        "images": _image_description(inputs.images),
        "camera_mask": _array_description(inputs.camera_mask),
        "intrinsics": _array_description(inputs.intrinsics),
        "extrinsics": _array_description(inputs.extrinsics),
        "ego_history": _array_description(inputs.ego_history),
        "ego_history_mask": _array_description(inputs.ego_history_mask),
        "history_timestamps": _array_description(inputs.history_timestamps),
        "route_lengths": [len(route) for route in inputs.route],
        "metadata": inputs.metadata,
        "sensor_keys": sorted(inputs.sensors),
        "contains_future_ground_truth": False,
    }


def _feature_shape(name: str, feature: Any, dimensions: int) -> tuple[int, ...]:
    shape = getattr(feature, "shape", None)
    if shape is None:
        raise ValueError(f"{name} must expose a shape attribute")
    try:
        result = tuple(int(size) for size in shape)
    except (TypeError, ValueError) as error:
        raise ValueError(f"{name}.shape must contain concrete integers") from error
    if len(result) != dimensions:
        raise ValueError(f"{name} must have {dimensions} dimensions, got {result}")
    if any(size <= 0 for size in result):
        raise ValueError(f"{name} axes must be non-empty, got {result}")
    return result


def validate_scene_representation(
    scene: SceneRepresentation,
    *,
    expected_batch_size: int | None = None,
) -> None:
    """Validate a V1 encoder output without importing a tensor framework."""

    feature_shapes: dict[str, tuple[int, ...]] = {}
    if scene.tokens is not None:
        feature_shapes["tokens"] = _feature_shape("tokens", scene.tokens, 3)
    if scene.bev_features is not None:
        feature_shapes["bev_features"] = _feature_shape(
            "bev_features", scene.bev_features, 4
        )
    if scene.image_features is not None:
        feature_shapes["image_features"] = _feature_shape(
            "image_features", scene.image_features, 4
        )
    if not feature_shapes:
        raise ValueError("SceneRepresentation must contain at least one feature field")

    batch_sizes = {shape[0] for shape in feature_shapes.values()}
    if len(batch_sizes) != 1:
        raise ValueError("all scene feature fields must share the same batch size")
    batch_size = next(iter(batch_sizes))
    if expected_batch_size is not None and batch_size != expected_batch_size:
        raise ValueError(
            "scene output batch size must match EncoderInput: "
            f"expected {expected_batch_size}, got {batch_size}"
        )

    if scene.tokens is not None:
        if scene.valid_mask is None:
            raise ValueError("valid_mask is required when tokens are present")
        mask_shape = _feature_shape("valid_mask", scene.valid_mask, 2)
        if mask_shape != feature_shapes["tokens"][:2]:
            raise ValueError("valid_mask shape must match the token batch and token axes")
        if isinstance(scene.valid_mask, np.ndarray) and scene.valid_mask.dtype != np.bool_:
            raise ValueError("valid_mask numpy arrays must use bool")
    elif scene.valid_mask is not None:
        raise ValueError("valid_mask is only defined for canonical tokens in V1")

    if len(scene.metadata) != batch_size:
        raise ValueError("scene metadata must contain one dictionary per batch item")
    for metadata in scene.metadata:
        if not isinstance(metadata, dict):
            raise ValueError("each scene metadata item must be a dictionary")
        if metadata.get("contract_version") != SCENE_REPRESENTATION_VERSION:
            raise ValueError(
                "scene metadata.contract_version must be "
                f"{SCENE_REPRESENTATION_VERSION!r}"
            )
        if not isinstance(metadata.get("encoder_name"), str) or not metadata["encoder_name"]:
            raise ValueError("scene metadata.encoder_name must be a non-empty string")
        if not isinstance(metadata.get("feature_frame"), str) or not metadata["feature_frame"]:
            raise ValueError("scene metadata.feature_frame must be a non-empty string")
    if not isinstance(scene.auxiliary, dict):
        raise ValueError("scene auxiliary must be a dictionary")
    if not isinstance(scene.diagnostics, dict):
        raise ValueError("scene diagnostics must be a dictionary")


def _generic_feature_description(feature: Any | None) -> dict[str, Any] | None:
    if feature is None:
        return None
    description: dict[str, Any] = {
        "shape": [int(size) for size in feature.shape],
        "type": f"{type(feature).__module__}.{type(feature).__name__}",
    }
    dtype = getattr(feature, "dtype", None)
    if dtype is not None:
        description["dtype"] = str(dtype)
    return description


def describe_scene_representation(scene: SceneRepresentation) -> dict[str, Any]:
    """Return a JSON-serializable feature summary without copying feature tensors."""

    return {
        "contract_version": SCENE_REPRESENTATION_VERSION,
        "tokens": _generic_feature_description(scene.tokens),
        "valid_mask": _generic_feature_description(scene.valid_mask),
        "bev_features": _generic_feature_description(scene.bev_features),
        "image_features": _generic_feature_description(scene.image_features),
        "metadata": scene.metadata,
        "auxiliary_keys": sorted(scene.auxiliary),
        "diagnostic_keys": sorted(scene.diagnostics),
        "diagnostics": {
            key: value
            for key, value in scene.diagnostics.items()
            if value is None or isinstance(value, (str, int, float, bool))
        },
    }


def validate_trajectory_set(output: TrajectorySet) -> None:
    """Raise ``ValueError`` when a TrajectorySet violates the V1 contract."""

    arrays = (
        ("trajectories", output.trajectories, np.float32),
        ("scores", output.scores, np.float32),
        ("selected_index", output.selected_index, np.int64),
        ("timestamps", output.timestamps, np.float32),
        ("valid_mask", output.valid_mask, np.bool_),
    )
    for name, array, dtype in arrays:
        if not isinstance(array, np.ndarray):
            raise ValueError(f"{name} must be a numpy array")
        if array.dtype != dtype:
            raise ValueError(f"{name} must use {dtype.__name__}, got {array.dtype}")

    _require_shape(
        "trajectories",
        output.trajectories,
        (None, None, None, len(TRAJECTORY_FEATURES)),
    )
    batch_size, candidates, future_frames, _ = output.trajectories.shape
    if batch_size == 0 or candidates == 0 or future_frames == 0:
        raise ValueError("trajectories must have non-empty batch, candidate, and time axes")

    _require_shape("scores", output.scores, (batch_size, candidates))
    _require_shape("selected_index", output.selected_index, (batch_size,))
    _require_shape("timestamps", output.timestamps, (batch_size, future_frames))
    _require_shape(
        "valid_mask",
        output.valid_mask,
        (batch_size, candidates, future_frames),
    )

    if not np.all(np.isfinite(output.scores)):
        raise ValueError("scores must be finite")
    if not np.all(np.isfinite(output.timestamps)):
        raise ValueError("timestamps must be finite")
    if np.any(output.timestamps <= 0):
        raise ValueError("trajectory timestamps must be positive")
    if np.any(np.diff(output.timestamps, axis=1) <= 0):
        raise ValueError("trajectory timestamps must be strictly increasing")

    valid_poses = output.trajectories[output.valid_mask]
    if not np.all(np.isfinite(valid_poses)):
        raise ValueError("valid trajectory poses must be finite")
    if not np.all(np.any(output.valid_mask, axis=2)):
        raise ValueError("every trajectory candidate must contain a valid pose")
    if np.any(np.diff(output.valid_mask.astype(np.int8), axis=2) > 0):
        raise ValueError("valid trajectory poses must form a contiguous prefix")

    if np.any(output.selected_index < 0) or np.any(output.selected_index >= candidates):
        raise ValueError("selected_index is outside the candidate axis")

    if len(output.metadata) != batch_size:
        raise ValueError("metadata must contain one dictionary per batch item")
    if not isinstance(output.diagnostics, dict):
        raise ValueError("diagnostics must be a dictionary")
    required_metadata = {
        "contract_version",
        "planner_name",
        "coordinate_frame",
        "score_type",
    }
    for metadata in output.metadata:
        if not isinstance(metadata, dict):
            raise ValueError("each trajectory metadata item must be a dictionary")
        missing = sorted(required_metadata.difference(metadata))
        if missing:
            raise ValueError("trajectory metadata is missing: " + ", ".join(missing))
        if metadata["contract_version"] != TRAJECTORY_SET_VERSION:
            raise ValueError(
                f"metadata.contract_version must be {TRAJECTORY_SET_VERSION!r}"
            )
        if metadata["coordinate_frame"] != TRAJECTORY_COORDINATE_FRAME:
            raise ValueError(
                f"metadata.coordinate_frame must be {TRAJECTORY_COORDINATE_FRAME!r}"
            )
        if not isinstance(metadata["planner_name"], str) or not metadata["planner_name"]:
            raise ValueError("metadata.planner_name must be a non-empty string")
        if not isinstance(metadata["score_type"], str) or not metadata["score_type"]:
            raise ValueError("metadata.score_type must be a non-empty string")


def describe_trajectory_set(output: TrajectorySet) -> dict[str, Any]:
    """Return a JSON-serializable summary without dumping trajectory values."""

    scalar_diagnostics = {
        key: value.item() if isinstance(value, np.generic) else value
        for key, value in output.diagnostics.items()
        if isinstance(value, (str, int, float, bool, np.generic)) or value is None
    }
    return {
        "contract_version": TRAJECTORY_SET_VERSION,
        "coordinate_frame": TRAJECTORY_COORDINATE_FRAME,
        "trajectories": _array_description(output.trajectories),
        "scores": _array_description(output.scores),
        "selected_index": output.selected_index.tolist(),
        "timestamps": _array_description(output.timestamps),
        "valid_mask": _array_description(output.valid_mask),
        "valid_pose_counts": output.valid_mask.sum(axis=2).tolist(),
        "metadata": output.metadata,
        "diagnostic_keys": sorted(output.diagnostics),
        "diagnostics": scalar_diagnostics,
    }


def validate_planner_input(inputs: PlannerInput) -> None:
    """Raise ``ValueError`` when PlannerInput violates the inference V1 contract."""

    arrays = (
        ("ego_history", inputs.ego_history, np.float32),
        ("ego_history_mask", inputs.ego_history_mask, np.bool_),
        ("history_timestamps", inputs.history_timestamps, np.float32),
        ("future_timestamps", inputs.future_timestamps, np.float32),
    )
    for name, array, dtype in arrays:
        if not isinstance(array, np.ndarray):
            raise ValueError(f"{name} must be a numpy array")
        if array.dtype != dtype:
            raise ValueError(f"{name} must use {dtype.__name__}, got {array.dtype}")

    _require_shape(
        "ego_history",
        inputs.ego_history,
        (None, None, len(EGO_HISTORY_FEATURES)),
    )
    batch_size, history_frames, _ = inputs.ego_history.shape
    if batch_size == 0 or history_frames == 0:
        raise ValueError("planner input must have non-empty batch and history axes")
    _require_shape(
        "ego_history_mask",
        inputs.ego_history_mask,
        (batch_size, history_frames),
    )
    _require_shape(
        "history_timestamps",
        inputs.history_timestamps,
        (batch_size, history_frames),
    )
    _require_shape("future_timestamps", inputs.future_timestamps, (batch_size, None))
    if inputs.future_timestamps.shape[1] == 0:
        raise ValueError("planner input must request at least one future timestamp")

    if not np.all(inputs.ego_history_mask[:, -1]):
        raise ValueError("the latest ego state must be valid")
    valid_history = inputs.ego_history[inputs.ego_history_mask]
    if not np.all(np.isfinite(valid_history)):
        raise ValueError("valid ego history states must be finite")
    if not np.allclose(inputs.ego_history[:, -1, :3], 0.0, atol=1e-4):
        raise ValueError("the latest ego pose must be the local origin [0, 0, 0]")

    if not np.all(np.isfinite(inputs.history_timestamps)):
        raise ValueError("history timestamps must be finite")
    if not np.allclose(inputs.history_timestamps[:, -1], 0.0, atol=1e-6):
        raise ValueError("the latest history timestamp must be 0 seconds")
    if np.any(np.diff(inputs.history_timestamps, axis=1) < 0):
        raise ValueError("history timestamps must be non-decreasing")
    if not np.all(np.isfinite(inputs.future_timestamps)):
        raise ValueError("future timestamps must be finite")
    if np.any(inputs.future_timestamps <= 0):
        raise ValueError("future timestamps must be positive")
    if np.any(np.diff(inputs.future_timestamps, axis=1) <= 0):
        raise ValueError("future timestamps must be strictly increasing")

    if len(inputs.route) != batch_size:
        raise ValueError("route must contain one roadblock-id list per batch item")
    if len(inputs.metadata) != batch_size:
        raise ValueError("metadata must contain one dictionary per batch item")
    for metadata in inputs.metadata:
        if not isinstance(metadata, dict):
            raise ValueError("each planner input metadata item must be a dictionary")
        if metadata.get("planner_input_version") != PLANNER_INPUT_VERSION:
            raise ValueError(
                f"metadata.planner_input_version must be {PLANNER_INPUT_VERSION!r}"
            )
        if metadata.get("coordinate_frame") != TRAJECTORY_COORDINATE_FRAME:
            raise ValueError(
                f"metadata.coordinate_frame must be {TRAJECTORY_COORDINATE_FRAME!r}"
            )


def describe_planner_input(inputs: PlannerInput) -> dict[str, Any]:
    """Return a JSON-serializable summary proving labels are not exposed."""

    return {
        "planner_input_version": PLANNER_INPUT_VERSION,
        "scene_fields": {
            "bev_features": inputs.scene.bev_features is not None,
            "image_features": inputs.scene.image_features is not None,
            "tokens": inputs.scene.tokens is not None,
            "valid_mask": inputs.scene.valid_mask is not None,
            "auxiliary_keys": sorted(inputs.scene.auxiliary),
        },
        "ego_history": _array_description(inputs.ego_history),
        "ego_history_mask": _array_description(inputs.ego_history_mask),
        "history_timestamps": _array_description(inputs.history_timestamps),
        "future_timestamps": _array_description(inputs.future_timestamps),
        "route_lengths": [len(route) for route in inputs.route],
        "metadata": inputs.metadata,
        "contains_future_ground_truth": False,
    }
