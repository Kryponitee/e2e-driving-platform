import os

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from e2e.core import (  # noqa: E402
    DRIVING_BATCH_VERSION,
    SCENE_REPRESENTATION_VERSION,
    DrivingBatch,
    SceneRepresentation,
    build_planner_input,
)
from e2e.models.planners import (  # noqa: E402
    BasePlanner,
    RegressionPlanner,
    run_planner,
)


def _test_device():
    requested = os.environ.get("E2E_TORCH_DEVICE", "cpu")
    if requested.startswith("cuda") and not torch.cuda.is_available():
        pytest.skip("E2E_TORCH_DEVICE requests CUDA but CUDA is unavailable")
    return torch.device(requested)


def _planner_input(*, device=None, all_tokens_invalid: bool = False):
    device = _test_device() if device is None else device
    batch_size = 2
    batch = DrivingBatch(
        ego_history=np.asarray(
            [
                [
                    [-1.0, 0.0, 0.0, 2.0, 0.0, 0.0, 0.0],
                    [0.0, 0.0, 0.0, 2.0, 0.0, 0.0, 0.0],
                ],
                [
                    [-1.0, 0.0, 0.0, 3.0, 0.1, 0.0, 0.0],
                    [0.0, 0.0, 0.0, 3.0, 0.1, 0.0, 0.0],
                ],
            ],
            dtype=np.float32,
        ),
        ego_history_mask=np.ones((batch_size, 2), dtype=np.bool_),
        route=[[], []],
        timestamps=np.asarray([[-0.5, 0.0], [-0.5, 0.0]], dtype=np.float32),
        target_trajectory=np.zeros((batch_size, 3, 3), dtype=np.float32),
        target_mask=np.ones((batch_size, 3), dtype=np.bool_),
        target_timestamps=np.asarray(
            [[0.5, 1.0, 1.5], [0.5, 1.0, 1.5]],
            dtype=np.float32,
        ),
        metadata=[
            {
                "contract_version": DRIVING_BATCH_VERSION,
                "dataset": "fixture",
                "token": f"token-{index}",
            }
            for index in range(batch_size)
        ],
    )
    tokens = torch.randn(batch_size, 4, 6, device=device, requires_grad=True)
    valid_mask = torch.zeros((batch_size, 4), dtype=torch.bool, device=device)
    if not all_tokens_invalid:
        valid_mask[:, :3] = True
    scene = SceneRepresentation(
        tokens=tokens,
        valid_mask=valid_mask,
        metadata=[
            {
                "contract_version": SCENE_REPRESENTATION_VERSION,
                "encoder_name": "torch_fixture",
                "feature_frame": "current_ego_rear_axle",
            }
            for _ in range(batch_size)
        ],
    )
    return build_planner_input(batch, scene), tokens


def test_regression_planner_forward_preserves_gradients() -> None:
    device = _test_device()
    inputs, scene_tokens = _planner_input(device=device)
    planner = RegressionPlanner(scene_feature_dim=6, hidden_dim=16).to(device)

    trajectories = planner(inputs)
    loss = trajectories.square().mean()
    loss.backward()

    assert trajectories.shape == (2, 3, 3)
    assert trajectories.dtype == torch.float32
    assert trajectories.requires_grad
    assert scene_tokens.grad is not None
    assert torch.all(torch.isfinite(scene_tokens.grad))
    parameter_gradients = [parameter.grad for parameter in planner.parameters()]
    assert all(gradient is not None for gradient in parameter_gradients)
    assert all(torch.all(torch.isfinite(gradient)) for gradient in parameter_gradients)


def test_regression_planner_predict_uses_trajectory_contract() -> None:
    device = _test_device()
    inputs, _ = _planner_input(device=device)
    planner = RegressionPlanner(scene_feature_dim=6, hidden_dim=16).to(device)
    planner.train()

    assert isinstance(planner, BasePlanner)
    output = run_planner(planner, inputs)

    assert planner.training is True
    assert output.trajectories.shape == (2, 1, 3, 3)
    assert output.trajectories.dtype == np.float32
    assert output.scores.shape == (2, 1)
    assert output.metadata[0]["planner_name"] == "regression_mlp"
    assert output.diagnostics["architecture"] == "time_conditioned_mlp"
    assert output.diagnostics["latency_ms"] >= 0.0


def test_regression_planner_supports_requested_horizon() -> None:
    device = _test_device()
    inputs, _ = _planner_input(device=device)
    inputs.future_timestamps = inputs.future_timestamps[:, :2].copy()
    planner = RegressionPlanner(scene_feature_dim=6, hidden_dim=16).to(device)

    assert planner(inputs).shape == (2, 2, 3)


def test_regression_planner_rejects_wrong_scene_feature_dimension() -> None:
    device = _test_device()
    inputs, _ = _planner_input(device=device)
    planner = RegressionPlanner(scene_feature_dim=7, hidden_dim=16).to(device)

    with pytest.raises(ValueError, match="must match scene_feature_dim"):
        planner(inputs)


def test_regression_planner_rejects_batch_without_valid_tokens() -> None:
    device = _test_device()
    inputs, _ = _planner_input(device=device, all_tokens_invalid=True)
    planner = RegressionPlanner(scene_feature_dim=6, hidden_dim=16).to(device)

    with pytest.raises(ValueError, match="at least one valid scene token"):
        planner(inputs)
