"""Structural interface implemented by every scene encoder."""

from __future__ import annotations

from typing import Protocol, runtime_checkable

from e2e.core import EncoderInput, SceneRepresentation


@runtime_checkable
class BaseEncoder(Protocol):
    """Minimal inference contract compatible with model and repository adapters."""

    @property
    def name(self) -> str:
        """Stable human-readable identifier stored in experiment outputs."""

        ...

    def encode(self, inputs: EncoderInput) -> SceneRepresentation:
        """Encode observable sensor/history fields without accessing future labels."""

        ...
