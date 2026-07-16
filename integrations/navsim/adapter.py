"""Convert a NAVSIM ``Scene`` into the platform ``DrivingBatch`` contract."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from e2e.core import DRIVING_BATCH_VERSION, DrivingBatch, validate_driving_batch

NAVSIM_CAMERA_NAMES = (
    "cam_f0",
    "cam_l0",
    "cam_l1",
    "cam_l2",
    "cam_r0",
    "cam_r1",
    "cam_r2",
    "cam_b0",
)


@dataclass(frozen=True)
class NavsimSceneAdapter:
    """Stateless converter for the pinned NAVSIM v1-compatible API."""

    camera_names: tuple[str, ...] = NAVSIM_CAMERA_NAMES

    def convert(self, scene: Any) -> DrivingBatch:
        """Convert one NAVSIM Scene and add a leading batch dimension."""

        history_frames = scene.scene_metadata.num_history_frames
        future_frames = scene.scene_metadata.num_future_frames
        current_frame_index = history_frames - 1
        agent_input = scene.get_agent_input()
        history_trajectory = scene.get_history_trajectory().poses
        future = scene.get_future_trajectory(num_trajectory_frames=future_frames)

        ego_history = np.stack(
            [
                np.concatenate(
                    (
                        history_trajectory[index],
                        agent_input.ego_statuses[index].ego_velocity,
                        agent_input.ego_statuses[index].ego_acceleration,
                    )
                )
                for index in range(history_frames)
            ]
        ).astype(np.float32)[None]

        timestamps_us = np.asarray(
            [scene.frames[index].timestamp for index in range(history_frames)],
            dtype=np.int64,
        )
        timestamps = ((timestamps_us - timestamps_us[-1]) / 1_000_000.0).astype(
            np.float32
        )[None]
        future_interval_s = float(future.trajectory_sampling.interval_length)
        target_timestamps = (
            np.arange(1, future_frames + 1, dtype=np.float32) * future_interval_s
        )[None]

        images, camera_mask, intrinsics, extrinsics = self._convert_cameras(
            agent_input.cameras
        )
        current_frame = scene.frames[current_frame_index]
        batch = DrivingBatch(
            images=images,
            camera_mask=camera_mask,
            intrinsics=intrinsics,
            extrinsics=extrinsics,
            camera_names=self.camera_names,
            ego_history=ego_history,
            ego_history_mask=np.ones((1, history_frames), dtype=np.bool_),
            route=[list(current_frame.roadblock_ids)],
            timestamps=timestamps,
            target_trajectory=np.asarray(future.poses, dtype=np.float32)[None],
            target_mask=np.ones((1, future_frames), dtype=np.bool_),
            target_timestamps=target_timestamps,
            metadata=[
                {
                    "contract_version": DRIVING_BATCH_VERSION,
                    "dataset": "NAVSIM",
                    "log_name": scene.scene_metadata.log_name,
                    "scene_token": scene.scene_metadata.scene_token,
                    "token": scene.scene_metadata.initial_token,
                    "map_name": scene.scene_metadata.map_name,
                    "coordinate_frame": "current_ego_rear_axle",
                    "axes": "x_forward_y_left_yaw_counter_clockwise",
                    "history_interval_s": self._history_interval(timestamps[0]),
                    "future_interval_s": future_interval_s,
                    "current_timestamp_us": int(current_frame.timestamp),
                    "camera_extrinsics": "camera_to_ego",
                    "sensor_alignment": "dataset_frame_bundle",
                }
            ],
            sensors={
                "driving_command": np.stack(
                    [status.driving_command for status in agent_input.ego_statuses]
                ).astype(np.int64)[None],
                "lidar_pc": [
                    [lidar.lidar_pc for lidar in agent_input.lidars],
                ],
            },
        )
        validate_driving_batch(batch)
        return batch

    @staticmethod
    def _history_interval(timestamps: np.ndarray) -> float | None:
        differences = np.diff(timestamps)
        if not len(differences):
            return None
        return float(np.median(differences))

    def _convert_cameras(
        self,
        camera_frames: list[Any],
    ) -> tuple[
        list[list[list[np.ndarray | None]]],
        np.ndarray,
        np.ndarray | None,
        np.ndarray | None,
    ]:
        history_frames = len(camera_frames)
        camera_count = len(self.camera_names)
        camera_mask = np.zeros((1, history_frames, camera_count), dtype=np.bool_)

        images: list[list[list[np.ndarray | None]]] = [[]]
        intrinsics = np.full(
            (1, history_frames, camera_count, 3, 3),
            np.nan,
            dtype=np.float32,
        )
        extrinsics = np.full(
            (1, history_frames, camera_count, 4, 4),
            np.nan,
            dtype=np.float32,
        )

        for history_index, frame in enumerate(camera_frames):
            camera_images: list[np.ndarray | None] = []
            for camera_index, camera_name in enumerate(self.camera_names):
                camera = getattr(frame, camera_name)
                if camera.image is None:
                    camera_images.append(None)
                    continue
                image = np.asarray(camera.image)
                if image.ndim != 3 or image.shape[-1] != 3:
                    raise ValueError(
                        f"NAVSIM camera image must be HWC RGB, got {image.shape}"
                    )
                camera_images.append(image)
                camera_mask[0, history_index, camera_index] = True
                intrinsics[0, history_index, camera_index] = np.asarray(
                    camera.intrinsics,
                    dtype=np.float32,
                )
                transform = np.eye(4, dtype=np.float32)
                transform[:3, :3] = np.asarray(
                    camera.sensor2lidar_rotation,
                    dtype=np.float32,
                )
                transform[:3, 3] = np.asarray(
                    camera.sensor2lidar_translation,
                    dtype=np.float32,
                )
                extrinsics[0, history_index, camera_index] = transform
            images[0].append(camera_images)

        if not camera_mask.any():
            return images, camera_mask, None, None
        return images, camera_mask, intrinsics, extrinsics
