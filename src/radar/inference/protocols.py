"""Public extension protocols for inference backends and signal extractors."""

from __future__ import annotations

from typing import Protocol, runtime_checkable

from radar.inference.types import GenerationConfig, InferenceOutput, InferenceRequest


@runtime_checkable
class InferenceBackend(Protocol):
    """Asynchronous backend contract implemented by built-in and custom adapters."""

    @property
    def name(self) -> str: ...

    async def generate(
        self,
        request: InferenceRequest,
        config: GenerationConfig,
    ) -> InferenceOutput: ...

    async def close(self) -> None: ...


@runtime_checkable
class ScoreExtractor(Protocol):
    """Convert one inference output into a bounded scalar confidence."""

    @property
    def name(self) -> str: ...

    def extract(self, output: InferenceOutput) -> float: ...


@runtime_checkable
class FeatureExtractor(Protocol):
    """Convert one inference output into fixed numeric audit/probe features."""

    @property
    def name(self) -> str: ...

    def extract(self, output: InferenceOutput) -> tuple[tuple[str, float], ...]: ...
