import numpy as np
import pytest

from e2e.core import (
    TRAJECTORY_COORDINATE_FRAME,
    TRAJECTORY_SET_VERSION,
    TrajectorySet,
    describe_trajectory_set,
    validate_trajectory_set,
)


def _trajectory_set() -> TrajectorySet:
    trajectories = np.asarray(
        [
            [
                [[1.0, 0.0, 0.0], [2.0, 0.1, 0.05], [3.0, 0.2, 0.1]],
                [[1.0, 0.1, 0.02], [2.0, 0.3, 0.08], [3.0, 0.6, 0.15]],
            ],
            [
                [[0.8, 0.0, 0.0], [1.6, -0.1, -0.05], [2.4, -0.2, -0.1]],
                [[0.8, 0.1, 0.03], [1.6, 0.2, 0.08], [2.4, 0.3, 0.12]],
            ],
        ],
        dtype=np.float32,
    )
    return TrajectorySet(
        trajectories=trajectories,
        scores=np.asarray([[0.2, 0.8], [0.7, 0.3]], dtype=np.float32),
        selected_index=np.asarray([1, 0], dtype=np.int64),
        timestamps=np.asarray([[0.5, 1.0, 1.5], [0.5, 1.0, 1.5]], dtype=np.float32),
        valid_mask=np.ones((2, 2, 3), dtype=np.bool_),
        metadata=[
            {
                "contract_version": TRAJECTORY_SET_VERSION,
                "planner_name": "fixture",
                "coordinate_frame": TRAJECTORY_COORDINATE_FRAME,
                "score_type": "logit",
            },
            {
                "contract_version": TRAJECTORY_SET_VERSION,
                "planner_name": "fixture",
                "coordinate_frame": TRAJECTORY_COORDINATE_FRAME,
                "score_type": "logit",
            },
        ],
        diagnostics={"latency_ms": 5.0},
    )


def test_trajectory_set_v1_accepts_multi_candidate_batch() -> None:
    output = _trajectory_set()

    validate_trajectory_set(output)

    assert output.selected_trajectories().shape == (2, 3, 3)
    assert np.array_equal(output.selected_trajectories()[0], output.trajectories[0, 1])
    assert output.selected_valid_mask().shape == (2, 3)


def test_trajectory_set_description_does_not_dump_poses() -> None:
    summary = describe_trajectory_set(_trajectory_set())

    assert summary["trajectories"] == {"shape": [2, 2, 3, 3], "dtype": "float32"}
    assert summary["selected_index"] == [1, 0]
    assert summary["valid_pose_counts"] == [[3, 3], [3, 3]]
    assert summary["diagnostic_keys"] == ["latency_ms"]
    assert summary["diagnostics"] == {"latency_ms": 5.0}


def test_trajectory_set_rejects_wrong_dtype() -> None:
    output = _trajectory_set()
    output.trajectories = output.trajectories.astype(np.float64)

    with pytest.raises(ValueError, match="trajectories must use float32"):
        validate_trajectory_set(output)


def test_trajectory_set_rejects_invalid_selected_index() -> None:
    output = _trajectory_set()
    output.selected_index[0] = 2

    with pytest.raises(ValueError, match="outside the candidate axis"):
        validate_trajectory_set(output)


def test_trajectory_set_rejects_non_increasing_timestamps() -> None:
    output = _trajectory_set()
    output.timestamps[0] = np.asarray([0.5, 0.5, 1.0], dtype=np.float32)

    with pytest.raises(ValueError, match="strictly increasing"):
        validate_trajectory_set(output)


def test_trajectory_set_rejects_mask_gaps() -> None:
    output = _trajectory_set()
    output.valid_mask[0, 0] = np.asarray([True, False, True])

    with pytest.raises(ValueError, match="contiguous prefix"):
        validate_trajectory_set(output)


def test_trajectory_set_requires_metadata_semantics() -> None:
    output = _trajectory_set()
    del output.metadata[0]["score_type"]

    with pytest.raises(ValueError, match="score_type"):
        validate_trajectory_set(output)


def test_trajectory_set_rejects_non_dictionary_metadata() -> None:
    output = _trajectory_set()
    output.metadata[0] = []  # type: ignore[assignment]

    with pytest.raises(ValueError, match="metadata item must be a dictionary"):
        validate_trajectory_set(output)
