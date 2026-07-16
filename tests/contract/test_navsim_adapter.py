from __future__ import annotations

from dataclasses import dataclass
from types import SimpleNamespace

import numpy as np

from e2e.core import EGO_HISTORY_FEATURES, TRAJECTORY_FEATURES, validate_driving_batch
from integrations.navsim import NAVSIM_CAMERA_NAMES, NavsimSceneAdapter


@dataclass
class _Trajectory:
    poses: np.ndarray
    trajectory_sampling: SimpleNamespace


def _camera(*, present: bool) -> SimpleNamespace:
    return SimpleNamespace(
        image=np.full((4, 6, 3), 127, dtype=np.uint8) if present else None,
        intrinsics=np.eye(3, dtype=np.float32) if present else None,
        sensor2lidar_rotation=np.eye(3, dtype=np.float32) if present else None,
        sensor2lidar_translation=np.zeros(3, dtype=np.float32) if present else None,
    )


def _camera_frame(*, present: bool) -> SimpleNamespace:
    return SimpleNamespace(
        **{camera_name: _camera(present=present) for camera_name in NAVSIM_CAMERA_NAMES}
    )


class _Scene:
    scene_metadata = SimpleNamespace(
        num_history_frames=4,
        num_future_frames=3,
        log_name="log-a",
        scene_token="scene-a",
        initial_token="token-a",
        map_name="map-a",
    )

    def __init__(self) -> None:
        self.frames = [
            SimpleNamespace(timestamp=1_000_000 + index * 500_000, roadblock_ids=["rb-1"])
            for index in range(7)
        ]
        self._history = np.asarray(
            [
                [-3.0, 0.1, -0.05],
                [-2.0, 0.1, -0.03],
                [-1.0, 0.0, -0.01],
                [0.0, 0.0, 0.0],
            ],
            dtype=np.float32,
        )
        self._future = np.asarray(
            [
                [1.0, 0.0, 0.01],
                [2.0, 0.1, 0.02],
                [3.0, 0.2, 0.03],
            ],
            dtype=np.float32,
        )

    def get_agent_input(self) -> SimpleNamespace:
        statuses = [
            SimpleNamespace(
                ego_velocity=np.asarray([2.0, 0.0], dtype=np.float32),
                ego_acceleration=np.asarray([0.1, 0.0], dtype=np.float32),
                driving_command=np.asarray([1, 0, 0, 0], dtype=np.int64),
            )
            for _ in range(4)
        ]
        return SimpleNamespace(
            ego_statuses=statuses,
            cameras=[
                _camera_frame(present=False),
                _camera_frame(present=False),
                _camera_frame(present=False),
                _camera_frame(present=True),
            ],
            lidars=[SimpleNamespace(lidar_pc=None) for _ in range(4)],
        )

    def get_history_trajectory(self) -> _Trajectory:
        return _Trajectory(self._history, SimpleNamespace(interval_length=0.5))

    def get_future_trajectory(self, num_trajectory_frames: int) -> _Trajectory:
        assert num_trajectory_frames == 3
        return _Trajectory(self._future, SimpleNamespace(interval_length=0.5))


def test_navsim_scene_adapter_produces_driving_batch_v1() -> None:
    batch = NavsimSceneAdapter().convert(_Scene())

    validate_driving_batch(batch)
    assert batch.ego_history.shape == (1, 4, len(EGO_HISTORY_FEATURES))
    assert batch.target_trajectory.shape == (1, 3, len(TRAJECTORY_FEATURES))
    assert len(batch.images) == 1
    assert len(batch.images[0]) == 4
    assert len(batch.images[0][0]) == 8
    assert batch.images[0][0][0] is None
    assert batch.images[0][3][0].shape == (4, 6, 3)
    assert batch.camera_mask.sum() == 8
    assert batch.timestamps.tolist() == [[-1.5, -1.0, -0.5, 0.0]]
    assert batch.target_timestamps.tolist() == [[0.5, 1.0, 1.5]]
    assert batch.metadata[0]["coordinate_frame"] == "current_ego_rear_axle"
    assert batch.route == [["rb-1"]]


def test_navsim_scene_adapter_supports_no_camera_payload() -> None:
    scene = _Scene()
    agent_input = scene.get_agent_input()
    agent_input.cameras = [_camera_frame(present=False) for _ in range(4)]
    scene.get_agent_input = lambda: agent_input

    batch = NavsimSceneAdapter().convert(scene)

    assert all(
        image is None
        for history in batch.images
        for frame in history
        for image in frame
    )
    assert batch.intrinsics is None
    assert batch.extrinsics is None
    assert not batch.camera_mask.any()
