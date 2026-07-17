"""Validated and timed execution of interchangeable scene encoders."""

from __future__ import annotations

from time import perf_counter

from e2e.core import (
    EncoderInput,
    SceneRepresentation,
    validate_encoder_input,
    validate_scene_representation,
)

from .base import BaseEncoder


def run_encoder(encoder: BaseEncoder, inputs: EncoderInput) -> SceneRepresentation:
    """Run one encoder and enforce the observable-input and feature-output contracts."""

    validate_encoder_input(inputs)
    if not isinstance(encoder.name, str) or not encoder.name:
        raise ValueError("encoder.name must be a non-empty string")

    start_time = perf_counter()
    output = encoder.encode(inputs)
    latency_ms = (perf_counter() - start_time) * 1000.0

    if not isinstance(output, SceneRepresentation):
        raise TypeError("encoder.encode must return SceneRepresentation")
    batch_size = inputs.ego_history.shape[0]
    validate_scene_representation(output, expected_batch_size=batch_size)
    for metadata in output.metadata:
        if metadata["encoder_name"] != encoder.name:
            raise ValueError("scene metadata.encoder_name must match encoder.name")

    output.diagnostics = dict(output.diagnostics)
    output.diagnostics["encoder_name"] = encoder.name
    output.diagnostics["latency_ms"] = latency_ms
    return output
