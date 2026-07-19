import numpy as np
import pytest

pytest.importorskip("torch")

from e2e.training import build_tiny_overfit_batch, run_tiny_overfit  # noqa: E402


def test_tiny_overfit_batch_is_deterministic_and_keeps_labels_separate() -> None:
    first = build_tiny_overfit_batch(seed=11)
    second = build_tiny_overfit_batch(seed=11)

    np.testing.assert_array_equal(first.inputs.ego_history, second.inputs.ego_history)
    np.testing.assert_array_equal(first.inputs.scene.tokens, second.inputs.scene.tokens)
    np.testing.assert_array_equal(first.targets, second.targets)
    assert first.targets.shape == (8, 4, 3)
    assert not hasattr(first.inputs, "target_trajectory")
    assert not hasattr(first.inputs, "target_mask")


def test_tiny_overfit_reduces_loss_and_reloads_exact_prediction(tmp_path) -> None:
    progress = []
    result = run_tiny_overfit(
        tmp_path / "checkpoints",
        epochs=120,
        seed=7,
        progress_callback=lambda epoch, total, loss: progress.append((epoch, total, loss)),
    )

    assert result.status == "passed"
    assert result.loss_ratio <= 0.05
    assert result.reload_max_abs_error <= 1e-7
    assert result.final_epoch == 120
    assert result.global_step == 120
    assert result.recent_epoch_files == (
        "epoch-0118.pt",
        "epoch-0119.pt",
        "epoch-0120.pt",
    )
    assert (tmp_path / "checkpoints" / "best.pt").is_file()
    assert (tmp_path / "checkpoints" / "last.pt").is_file()
    assert len(progress) == 120
    assert progress[0][0:2] == (1, 120)
    assert progress[-1][0:2] == (120, 120)
    assert progress[-1][2] == result.final_validation_loss


def test_tiny_overfit_repeats_identically_for_one_seed(tmp_path) -> None:
    first = run_tiny_overfit(
        tmp_path / "first",
        epochs=20,
        seed=19,
        loss_ratio_threshold=0.99,
    )
    second = run_tiny_overfit(
        tmp_path / "second",
        epochs=20,
        seed=19,
        loss_ratio_threshold=0.99,
    )

    assert first.initial_validation_loss == second.initial_validation_loss
    assert first.final_validation_loss == second.final_validation_loss
    assert first.best_validation_loss == second.best_validation_loss
    assert first.reload_max_abs_error == second.reload_max_abs_error
