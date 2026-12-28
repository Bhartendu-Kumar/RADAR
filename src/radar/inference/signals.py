"""Built-in confidence and feature extraction from provider-neutral outputs."""

from __future__ import annotations

import json
from dataclasses import dataclass
from math import exp, isfinite, sqrt
from typing import Any

import numpy as np

from radar.errors import InferenceError, ValidationError
from radar.inference.types import InferenceOutput


@dataclass(frozen=True, slots=True)
class TokenProbabilityScore:
    """Length-normalized geometric mean probability of generated tokens."""

    @property
    def name(self) -> str:
        return "token_probability"

    def extract(self, output: InferenceOutput) -> float:
        if not output.token_logprobs:
            raise InferenceError("token probability requires generated-token log probabilities")
        score = exp(float(np.mean(output.token_logprobs)))
        return float(np.clip(score, 0.0, 1.0))


@dataclass(frozen=True, slots=True)
class VerbalizedConfidenceScore:
    """Read a bounded confidence from a strict JSON model response."""

    field: str = "confidence"

    def __post_init__(self) -> None:
        if not isinstance(self.field, str) or not self.field:
            raise ValidationError("verbalized confidence field must be nonempty")

    @property
    def name(self) -> str:
        return "verbalized_confidence"

    def extract(self, output: InferenceOutput) -> float:
        try:
            payload: Any = json.loads(output.text)
        except json.JSONDecodeError as exc:
            raise InferenceError("verbalized confidence requires a strict JSON response") from exc
        if not isinstance(payload, dict) or self.field not in payload:
            raise InferenceError(f"JSON response is missing confidence field {self.field!r}")
        value = payload[self.field]
        if (
            isinstance(value, bool)
            or not isinstance(value, (int, float))
            or not isfinite(float(value))
            or not 0.0 <= float(value) <= 1.0
        ):
            raise InferenceError(f"JSON field {self.field!r} must lie in [0, 1]")
        return float(value)


@dataclass(frozen=True, slots=True)
class TokenStatisticsFeatures:
    """Aggregate available token-level log-probability statistics."""

    @property
    def name(self) -> str:
        return "token_statistics"

    def extract(self, output: InferenceOutput) -> tuple[tuple[str, float], ...]:
        if not output.token_logprobs:
            raise InferenceError("token statistics require generated-token log probabilities")
        features: list[tuple[str, float]] = [
            ("mean_token_logprob", float(np.mean(output.token_logprobs))),
            ("min_token_logprob", float(np.min(output.token_logprobs))),
        ]
        if output.token_entropy_lower_bounds:
            entropy = float(np.mean(output.token_entropy_lower_bounds))
            entropy_available = 1.0
        else:
            entropy = 0.0
            entropy_available = 0.0
        if output.token_probability_margins:
            margin = float(np.mean(output.token_probability_margins))
            margin_available = 1.0
        else:
            margin = 0.0
            margin_available = 0.0
        features.extend(
            (
                ("mean_token_entropy_lower_bound", entropy),
                ("token_entropy_available", entropy_available),
                ("mean_token_probability_margin", margin),
                ("token_probability_margin_available", margin_available),
            )
        )
        return tuple(features)


@dataclass(frozen=True, slots=True)
class HiddenStateProjectionFeatures:
    """Deterministically project one pooled hidden state into fixed features."""

    dimensions: int = 64
    seed: int = 2027
    normalize: bool = True
    prefix: str = "hidden"

    def __post_init__(self) -> None:
        if (
            isinstance(self.dimensions, bool)
            or not isinstance(self.dimensions, int)
            or not 1 <= self.dimensions <= 1024
        ):
            raise ValidationError("hidden projection dimensions must lie between 1 and 1024")
        if isinstance(self.seed, bool) or not isinstance(self.seed, int) or self.seed < 0:
            raise ValidationError("hidden projection seed must be nonnegative")
        if not isinstance(self.prefix, str) or not self.prefix:
            raise ValidationError("hidden projection prefix must be nonempty")

    @property
    def name(self) -> str:
        return "hidden_state_projection"

    def extract(self, output: InferenceOutput) -> tuple[tuple[str, float], ...]:
        if output.hidden_state is None:
            raise InferenceError("hidden-state features require a captured hidden state")
        hidden = output.hidden_state
        if self.normalize:
            norm = float(np.linalg.norm(hidden))
            if norm <= np.finfo(np.float64).eps:
                raise InferenceError("cannot normalize a zero hidden-state vector")
            hidden = hidden / norm
        rng = np.random.default_rng(self.seed)
        projection = rng.normal(
            loc=0.0,
            scale=1.0 / sqrt(self.dimensions),
            size=(len(hidden), self.dimensions),
        )
        values = hidden @ projection
        width = max(3, len(str(self.dimensions - 1)))
        return tuple(
            (f"{self.prefix}_{index:0{width}d}", float(value)) for index, value in enumerate(values)
        )
