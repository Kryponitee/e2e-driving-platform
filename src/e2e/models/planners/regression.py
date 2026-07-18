"""Minimal trainable time-conditioned regression planner."""

from __future__ import annotations

from typing import Any

import numpy as np

from e2e.core import (
    TRAJECTORY_COORDINATE_FRAME,
    TRAJECTORY_SET_VERSION,
    PlannerInput,
    TrajectorySet,
    validate_planner_input,
    validate_scene_representation,
)

try:
    import torch
    from torch import nn
except ModuleNotFoundError:  # Keep the lightweight core importable without PyTorch.
    torch = None
    nn = None


def _missing_torch_error() -> ModuleNotFoundError:
    return ModuleNotFoundError(
        "RegressionPlanner requires the pinned PyTorch environment; "
        "see docs/environment_baseline.md"
    )


if nn is not None:

    class RegressionPlanner(nn.Module):
        """Predict one trajectory with a shared MLP evaluated at each future time.

        Training calls :meth:`forward` and receives a differentiable Torch tensor
        shaped ``[B, F, 3]``. Platform inference calls :meth:`predict`, which
        intentionally detaches that tensor and returns the NumPy ``TrajectorySet``
        contract used by evaluation and deployment.
        """

        def __init__(
            self,
            scene_feature_dim: int,
            hidden_dim: int = 128,
            *,
            name: str = "regression_mlp",
        ) -> None:
            super().__init__()
            if scene_feature_dim <= 0:
                raise ValueError("scene_feature_dim must be positive")
            if hidden_dim <= 0:
                raise ValueError("hidden_dim must be positive")
            if not name:
                raise ValueError("name must be non-empty")

            self.scene_feature_dim = scene_feature_dim
            self.hidden_dim = hidden_dim
            self._name = name
            decoder_input_dim = scene_feature_dim + 7 + 1
            self.decoder = nn.Sequential(
                nn.Linear(decoder_input_dim, hidden_dim),
                nn.ReLU(),
                nn.Linear(hidden_dim, hidden_dim),
                nn.ReLU(),
                nn.Linear(hidden_dim, 3),
            )

        @property
        def name(self) -> str:
            """Stable identifier stored in trajectory metadata."""

            return self._name

        def _device_and_dtype(self) -> tuple[Any, Any]:
            parameter = next(self.parameters())
            return parameter.device, parameter.dtype

        def _pool_scene_tokens(self, inputs: PlannerInput) -> Any:
            if inputs.scene.tokens is None:
                raise ValueError("RegressionPlanner V1 requires scene.tokens")
            if inputs.scene.valid_mask is None:
                raise ValueError("RegressionPlanner V1 requires scene.valid_mask")

            device, dtype = self._device_and_dtype()
            tokens = torch.as_tensor(inputs.scene.tokens, device=device, dtype=dtype)
            valid_mask = torch.as_tensor(
                inputs.scene.valid_mask,
                device=device,
                dtype=torch.bool,
            )
            if tokens.shape[-1] != self.scene_feature_dim:
                raise ValueError(
                    "scene token feature dimension must match scene_feature_dim: "
                    f"expected {self.scene_feature_dim}, got {tokens.shape[-1]}"
                )
            valid_counts = valid_mask.sum(dim=1)
            if torch.any(valid_counts == 0):
                raise ValueError("every batch item must contain at least one valid scene token")

            weights = valid_mask.unsqueeze(-1).to(dtype=dtype)
            return (tokens * weights).sum(dim=1) / valid_counts.unsqueeze(-1).to(dtype=dtype)

        def forward(self, inputs: PlannerInput) -> Any:
            """Return differentiable trajectory poses shaped ``[B, F, 3]``."""

            validate_planner_input(inputs)
            batch_size = inputs.ego_history.shape[0]
            validate_scene_representation(
                inputs.scene,
                expected_batch_size=batch_size,
            )

            device, dtype = self._device_and_dtype()
            scene_features = self._pool_scene_tokens(inputs)
            latest_ego = torch.as_tensor(
                inputs.ego_history[:, -1, :],
                device=device,
                dtype=dtype,
            )
            future_times = torch.as_tensor(
                inputs.future_timestamps,
                device=device,
                dtype=dtype,
            ).unsqueeze(-1)
            future_frames = future_times.shape[1]

            context = torch.cat((scene_features, latest_ego), dim=-1)
            context = context.unsqueeze(1).expand(-1, future_frames, -1)
            decoder_input = torch.cat((context, future_times), dim=-1)
            return self.decoder(decoder_input)

        def predict(self, inputs: PlannerInput) -> TrajectorySet:
            """Run inference and adapt the differentiable output to TrajectorySet V1."""

            was_training = self.training
            try:
                self.eval()
                with torch.inference_mode():
                    trajectories = self.forward(inputs).detach().cpu().numpy().astype(
                        np.float32,
                        copy=False,
                    )
            finally:
                self.train(was_training)

            batch_size, future_frames, _ = trajectories.shape
            metadata = []
            for item in inputs.metadata:
                output_item = dict(item)
                output_item.update(
                    {
                        "contract_version": TRAJECTORY_SET_VERSION,
                        "planner_name": self.name,
                        "coordinate_frame": TRAJECTORY_COORDINATE_FRAME,
                        "score_type": "single_candidate",
                    }
                )
                metadata.append(output_item)

            return TrajectorySet(
                trajectories=trajectories[:, None, :, :],
                scores=np.ones((batch_size, 1), dtype=np.float32),
                selected_index=np.zeros((batch_size,), dtype=np.int64),
                timestamps=inputs.future_timestamps.copy(),
                valid_mask=np.ones((batch_size, 1, future_frames), dtype=np.bool_),
                metadata=metadata,
                diagnostics={
                    "architecture": "time_conditioned_mlp",
                    "scene_feature_dim": self.scene_feature_dim,
                    "hidden_dim": self.hidden_dim,
                },
            )

else:

    class RegressionPlanner:  # type: ignore[no-redef]
        """Placeholder that explains how to enable the optional trainable planner."""

        def __init__(self, *args: Any, **kwargs: Any) -> None:
            raise _missing_torch_error()
