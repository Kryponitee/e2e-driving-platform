import math

import pytest

torch = pytest.importorskip("torch")

from e2e.training import trajectory_regression_loss  # noqa: E402


def test_trajectory_loss_is_zero_for_perfect_prediction() -> None:
    targets = torch.tensor(
        [[[1.0, 0.0, 0.1], [2.0, 0.5, 0.2]]],
        dtype=torch.float32,
    )
    predictions = targets.clone().requires_grad_(True)
    valid_mask = torch.ones((1, 2), dtype=torch.bool)

    result = trajectory_regression_loss(predictions, targets, valid_mask)

    assert result.total.item() == pytest.approx(0.0)
    assert result.position.item() == pytest.approx(0.0)
    assert result.heading.item() == pytest.approx(0.0)
    assert result.valid_pose_count == 2


def test_trajectory_loss_ignores_masked_padding_values() -> None:
    predictions = torch.zeros((1, 3, 3), dtype=torch.float32, requires_grad=True)
    targets = torch.tensor(
        [[[0.0, 0.0, 0.0], [float("nan"), float("nan"), float("nan")], [9.0, 9.0, 3.0]]],
        dtype=torch.float32,
    )
    valid_mask = torch.tensor([[True, False, False]])

    result = trajectory_regression_loss(predictions, targets, valid_mask)

    assert result.total.item() == pytest.approx(0.0)
    assert result.valid_pose_count == 1


def test_trajectory_loss_wraps_heading_across_pi_boundary() -> None:
    predictions = torch.tensor(
        [[[0.0, 0.0, math.radians(179.0)]]],
        dtype=torch.float32,
        requires_grad=True,
    )
    targets = torch.tensor(
        [[[0.0, 0.0, math.radians(-179.0)]]],
        dtype=torch.float32,
    )
    valid_mask = torch.ones((1, 1), dtype=torch.bool)

    result = trajectory_regression_loss(predictions, targets, valid_mask)

    assert 0.0 < result.heading.item() < 0.01


def test_trajectory_loss_backpropagates_finite_gradients() -> None:
    predictions = torch.randn((2, 4, 3), dtype=torch.float32, requires_grad=True)
    targets = torch.zeros_like(predictions)
    valid_mask = torch.tensor(
        [[True, True, True, False], [True, True, False, False]],
        dtype=torch.bool,
    )

    result = trajectory_regression_loss(
        predictions,
        targets,
        valid_mask,
        heading_weight=0.5,
    )
    result.total.backward()

    assert predictions.grad is not None
    assert torch.all(torch.isfinite(predictions.grad))
    assert result.valid_pose_count == 5


def test_trajectory_loss_rejects_sample_without_valid_target() -> None:
    predictions = torch.zeros((2, 2, 3), dtype=torch.float32)
    targets = torch.zeros_like(predictions)
    valid_mask = torch.tensor([[True, False], [False, False]], dtype=torch.bool)

    with pytest.raises(ValueError, match="every batch item"):
        trajectory_regression_loss(predictions, targets, valid_mask)


def test_trajectory_loss_requires_boolean_mask() -> None:
    predictions = torch.zeros((1, 1, 3), dtype=torch.float32)
    targets = torch.zeros_like(predictions)
    valid_mask = torch.ones((1, 1), dtype=torch.float32)

    with pytest.raises(ValueError, match="torch.bool"):
        trajectory_regression_loss(predictions, targets, valid_mask)
