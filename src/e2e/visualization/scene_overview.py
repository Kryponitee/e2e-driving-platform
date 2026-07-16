"""Render camera context, trajectories, and metadata for one DrivingBatch item."""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from e2e.core import DrivingBatch, validate_driving_batch

DEFAULT_CAMERA_NAMES = ("cam_l0", "cam_f0", "cam_r0")


def _camera_image(
    batch: DrivingBatch,
    *,
    batch_index: int,
    camera_name: str,
) -> tuple[np.ndarray | None, int | None]:
    if camera_name not in batch.camera_names or not batch.images:
        return None, None
    camera_index = batch.camera_names.index(camera_name)
    for history_index in range(len(batch.images[batch_index]) - 1, -1, -1):
        image = batch.images[batch_index][history_index][camera_index]
        if image is not None:
            return image, history_index
    return None, None


def _normalize_prediction(
    prediction: np.ndarray | None,
) -> tuple[np.ndarray | None, np.ndarray | None]:
    if prediction is None:
        return None, None
    prediction = np.asarray(prediction, dtype=np.float32)
    if prediction.ndim == 2 and prediction.shape[1] == 3:
        return prediction, prediction[None]
    if prediction.ndim == 3 and prediction.shape[2] == 3 and len(prediction):
        return prediction[0], prediction
    raise ValueError(
        "prediction must have shape [future, 3] or [candidates, future, 3]"
    )


def _plot_trajectory(
    axis: Any,
    trajectory: np.ndarray,
    *,
    label: str,
    color: str,
    linewidth: float,
    alpha: float = 1.0,
    marker: str | None = None,
) -> None:
    axis.plot(
        trajectory[:, 1],
        trajectory[:, 0],
        label=label,
        color=color,
        linewidth=linewidth,
        alpha=alpha,
        marker=marker,
        markersize=4,
    )


def _trajectory_payload(trajectory: np.ndarray | None) -> list[list[float]] | None:
    if trajectory is None:
        return None
    return np.asarray(trajectory, dtype=np.float32).tolist()


def _set_diagnostic_limits(
    axis: Any,
    trajectories: Sequence[np.ndarray | None],
) -> None:
    available = [trajectory for trajectory in trajectories if trajectory is not None]
    if not available:
        return
    points = np.concatenate(available, axis=0)
    lateral_min = float(points[:, 1].min())
    lateral_max = float(points[:, 1].max())
    forward_min = float(points[:, 0].min())
    forward_max = float(points[:, 0].max())

    lateral_span = max(lateral_max - lateral_min, 8.0)
    forward_span = max(forward_max - forward_min, 12.0)
    lateral_center = (lateral_min + lateral_max) / 2
    forward_center = (forward_min + forward_max) / 2
    axis.set_xlim(
        lateral_center - lateral_span * 0.6,
        lateral_center + lateral_span * 0.6,
    )
    axis.set_ylim(
        forward_center - forward_span * 0.6,
        forward_center + forward_span * 0.6,
    )


def render_scene_overview(
    batch: DrivingBatch,
    output_path: Path,
    *,
    batch_index: int = 0,
    prediction: np.ndarray | None = None,
    prediction_label: str = "Prediction",
    camera_names: Sequence[str] = DEFAULT_CAMERA_NAMES,
    metrics: Mapping[str, float] | None = None,
    title: str | None = None,
) -> dict[str, Any]:
    """Save one PNG overview and a JSON sidecar, then return the sidecar payload."""

    validate_driving_batch(batch)
    if batch_index < 0 or batch_index >= batch.ego_history.shape[0]:
        raise IndexError(f"batch_index is out of range: {batch_index}")

    output_path = Path(output_path).expanduser()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    json_path = output_path.with_suffix(".json")

    selected_prediction, prediction_candidates = _normalize_prediction(prediction)
    history = batch.ego_history[batch_index, :, :3]
    history_mask = (
        batch.ego_history_mask[batch_index]
        if batch.ego_history_mask is not None
        else np.ones(len(history), dtype=np.bool_)
    )
    target = batch.target_trajectory[batch_index]
    target_mask = (
        batch.target_mask[batch_index]
        if batch.target_mask is not None
        else np.ones(len(target), dtype=np.bool_)
    )
    history = history[history_mask]
    target = target[target_mask]
    metadata = batch.metadata[batch_index]

    figure = plt.figure(figsize=(15, 9), constrained_layout=True)
    grid = figure.add_gridspec(2, 3, height_ratios=(1.0, 1.35))
    camera_records: list[dict[str, Any]] = []
    for camera_index, camera_name in enumerate(camera_names[:3]):
        axis = figure.add_subplot(grid[0, camera_index])
        image, history_index = _camera_image(
            batch,
            batch_index=batch_index,
            camera_name=camera_name,
        )
        if image is None:
            axis.text(
                0.5,
                0.5,
                "No image",
                ha="center",
                va="center",
                transform=axis.transAxes,
                color="#666666",
            )
            axis.set_facecolor("#eeeeee")
            image_shape = None
        else:
            axis.imshow(image)
            image_shape = list(image.shape)
        timestamp_s = (
            float(batch.timestamps[batch_index, history_index])
            if history_index is not None
            else None
        )
        timestamp_label = f"t={timestamp_s:.2f}s" if timestamp_s is not None else "missing"
        axis.set_title(f"{camera_name} · {timestamp_label}")
        axis.axis("off")
        camera_records.append(
            {
                "name": camera_name,
                "history_index": history_index,
                "timestamp_s": timestamp_s,
                "image_shape": image_shape,
            }
        )

    bev_axis = figure.add_subplot(grid[1, :2])
    _plot_trajectory(
        bev_axis,
        history,
        label="Ego history",
        color="#2878B5",
        linewidth=2.5,
        marker="o",
    )
    _plot_trajectory(
        bev_axis,
        target,
        label="Ground truth",
        color="#2CA02C",
        linewidth=3.0,
        marker="o",
    )
    if prediction_candidates is not None and len(prediction_candidates) > 1:
        for candidate_index, candidate in enumerate(prediction_candidates):
            _plot_trajectory(
                bev_axis,
                candidate,
                label="Candidates" if candidate_index == 0 else "",
                color="#F5A623",
                linewidth=1.2,
                alpha=0.25,
            )
    if selected_prediction is not None:
        _plot_trajectory(
            bev_axis,
            selected_prediction,
            label=prediction_label,
            color="#E4572E",
            linewidth=3.0,
            marker="o",
        )

    bev_axis.scatter(
        [0.0],
        [0.0],
        marker="^",
        s=180,
        color="#333333",
        edgecolor="white",
        linewidth=1.0,
        zorder=5,
        label="Ego pose",
    )
    bev_axis.axhline(0.0, color="#cccccc", linewidth=0.8)
    bev_axis.axvline(0.0, color="#cccccc", linewidth=0.8)
    _set_diagnostic_limits(
        bev_axis,
        [history, target, selected_prediction],
    )
    bev_axis.set_aspect("auto")
    bev_axis.grid(True, linestyle="--", alpha=0.35)
    bev_axis.set_xlabel("y left [m] (magnified)")
    bev_axis.set_ylabel("x forward [m]")
    bev_axis.set_title("Ego-frame trajectory overview · axes not equal scale")
    handles, labels = bev_axis.get_legend_handles_labels()
    bev_axis.legend(
        [handle for handle, label in zip(handles, labels) if label],
        [label for label in labels if label],
        loc="best",
    )

    info_axis = figure.add_subplot(grid[1, 2])
    info_axis.axis("off")
    metric_values = dict(metrics or {})
    info_lines = [
        "Scene metadata",
        "",
        f"dataset: {metadata.get('dataset', 'unknown')}",
        f"token: {metadata.get('token', 'unknown')}",
        f"scene: {metadata.get('scene_token', 'unknown')}",
        f"log: {metadata.get('log_name', 'unknown')}",
        f"map: {metadata.get('map_name', 'unknown')}",
        f"contract: {metadata.get('contract_version', 'unknown')}",
        f"history: {len(history)} poses",
        f"ground truth: {len(target)} poses",
        f"prediction: {len(selected_prediction) if selected_prediction is not None else 0} poses",
        f"route roadblocks: {len(batch.route[batch_index]) if batch.route else 0}",
    ]
    if metric_values:
        info_lines.extend(["", "Metrics"])
        info_lines.extend(f"{key}: {value:.6g}" for key, value in metric_values.items())
    info_axis.text(
        0.0,
        1.0,
        "\n".join(info_lines),
        va="top",
        ha="left",
        family="monospace",
        fontsize=10,
    )

    figure.suptitle(
        title or f"Scene {metadata.get('token', batch_index)}",
        fontsize=16,
        fontweight="bold",
    )
    figure.savefig(output_path, dpi=150, facecolor="white")
    plt.close(figure)

    payload: dict[str, Any] = {
        "image": str(output_path),
        "metadata": metadata,
        "cameras": camera_records,
        "history_trajectory": _trajectory_payload(history),
        "ground_truth_trajectory": _trajectory_payload(target),
        "prediction_trajectory": _trajectory_payload(selected_prediction),
        "prediction_candidates": (
            prediction_candidates.tolist() if prediction_candidates is not None else None
        ),
        "prediction_label": prediction_label if selected_prediction is not None else None,
        "metrics": metric_values,
        "coordinate_frame": "current_ego_rear_axle",
        "plot_axes": {
            "horizontal": "y_left_m_magnified",
            "vertical": "x_forward_m",
            "equal_scale": False,
        },
    }
    json_path.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    return payload
