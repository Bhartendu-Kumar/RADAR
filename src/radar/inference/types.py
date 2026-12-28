"""Validated provider-neutral inference and collection records."""

from __future__ import annotations

from dataclasses import dataclass
from math import isfinite

import numpy as np
from numpy.typing import ArrayLike, NDArray

from radar.errors import ValidationError

FloatArray = NDArray[np.float64]
_RESERVED_FEATURE_NAMES = {
    "prompt_id",
    "answer_id",
    "score",
    "label",
    "probe",
    "response",
}


def _nonempty_text(value: object, name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValidationError(f"{name} must be a nonempty string")
    return value


def _finite_tuple(
    values: tuple[float, ...],
    name: str,
    *,
    minimum: float | None = None,
    maximum: float | None = None,
) -> tuple[float, ...]:
    if any(isinstance(value, bool) for value in values):
        raise ValidationError(f"{name} must contain numeric values, not Boolean")
    try:
        output = tuple(float(value) for value in values)
    except (TypeError, ValueError) as exc:
        raise ValidationError(f"{name} must contain numeric values") from exc
    if not all(isfinite(value) for value in output):
        raise ValidationError(f"{name} must contain only finite values")
    if minimum is not None and any(value < minimum for value in output):
        raise ValidationError(f"{name} must contain values of at least {minimum}")
    if maximum is not None and any(value > maximum for value in output):
        raise ValidationError(f"{name} must contain values of at most {maximum}")
    return output


@dataclass(frozen=True, slots=True)
class InferenceRequest:
    """One prompt presented to an inference backend."""

    prompt_id: str
    prompt: str
    system_prompt: str | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "prompt_id", _nonempty_text(self.prompt_id, "prompt_id"))
        object.__setattr__(self, "prompt", _nonempty_text(self.prompt, "prompt"))
        if self.system_prompt is not None:
            object.__setattr__(
                self,
                "system_prompt",
                _nonempty_text(self.system_prompt, "system_prompt"),
            )


@dataclass(frozen=True, slots=True)
class GenerationConfig:
    """Generation controls shared by local and hosted backends."""

    max_new_tokens: int = 128
    temperature: float = 0.0
    top_p: float = 1.0
    seed: int | None = None
    stop: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if (
            isinstance(self.max_new_tokens, bool)
            or not isinstance(self.max_new_tokens, int)
            or not 1 <= self.max_new_tokens <= 8192
        ):
            raise ValidationError("max_new_tokens must be an integer between 1 and 8192")
        if (
            isinstance(self.temperature, bool)
            or not isinstance(self.temperature, (int, float))
            or not isfinite(float(self.temperature))
            or not 0.0 <= float(self.temperature) <= 5.0
        ):
            raise ValidationError("temperature must be finite and lie in [0, 5]")
        if (
            isinstance(self.top_p, bool)
            or not isinstance(self.top_p, (int, float))
            or not isfinite(float(self.top_p))
            or not 0.0 < float(self.top_p) <= 1.0
        ):
            raise ValidationError("top_p must be finite and lie in (0, 1]")
        if self.seed is not None and (
            isinstance(self.seed, bool) or not isinstance(self.seed, int) or self.seed < 0
        ):
            raise ValidationError("seed must be a nonnegative integer or null")
        if len(self.stop) > 16 or any(
            not isinstance(value, str) or not value for value in self.stop
        ):
            raise ValidationError("stop must contain at most 16 nonempty strings")
        object.__setattr__(self, "temperature", float(self.temperature))
        object.__setattr__(self, "top_p", float(self.top_p))
        object.__setattr__(self, "stop", tuple(self.stop))


@dataclass(frozen=True, slots=True)
class InferenceOutput:
    """Raw provider-neutral output from one backend call."""

    text: str
    token_logprobs: tuple[float, ...] = ()
    token_entropy_lower_bounds: tuple[float, ...] = ()
    token_probability_margins: tuple[float, ...] = ()
    hidden_state: FloatArray | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.text, str):
            raise ValidationError("inference text must be a string")
        logprobs = _finite_tuple(self.token_logprobs, "token_logprobs", maximum=1e-8)
        entropies = _finite_tuple(
            self.token_entropy_lower_bounds,
            "token_entropy_lower_bounds",
            minimum=0.0,
        )
        margins = _finite_tuple(
            self.token_probability_margins,
            "token_probability_margins",
            minimum=0.0,
            maximum=1.0,
        )
        for name, values in (
            ("token_entropy_lower_bounds", entropies),
            ("token_probability_margins", margins),
        ):
            if values and len(values) != len(logprobs):
                raise ValidationError(f"{name} must align with token_logprobs")
        hidden = None
        if self.hidden_state is not None:
            hidden = np.asarray(self.hidden_state, dtype=np.float64)
            if hidden.ndim != 1 or hidden.size == 0 or not np.all(np.isfinite(hidden)):
                raise ValidationError("hidden_state must be a nonempty finite vector")
            hidden = hidden.copy()
            hidden.flags.writeable = False
        object.__setattr__(self, "token_logprobs", logprobs)
        object.__setattr__(self, "token_entropy_lower_bounds", entropies)
        object.__setattr__(self, "token_probability_margins", margins)
        object.__setattr__(self, "hidden_state", hidden)


@dataclass(frozen=True, slots=True)
class Observation:
    """One collected answer in the tabular RADAR contract."""

    prompt_id: str
    answer_id: str
    score: float
    features: tuple[tuple[str, float], ...] = ()
    response_text: str | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "prompt_id", _nonempty_text(self.prompt_id, "prompt_id"))
        object.__setattr__(self, "answer_id", _nonempty_text(self.answer_id, "answer_id"))
        if (
            isinstance(self.score, bool)
            or not isinstance(self.score, (int, float))
            or not isfinite(float(self.score))
            or not 0.0 <= float(self.score) <= 1.0
        ):
            raise ValidationError("observation score must be finite and lie in [0, 1]")
        normalized: list[tuple[str, float]] = []
        names: set[str] = set()
        for name, value in self.features:
            feature_name = _nonempty_text(name, "feature name")
            if feature_name in _RESERVED_FEATURE_NAMES:
                raise ValidationError(
                    f"feature name {feature_name!r} is reserved by the RADAR table contract"
                )
            if isinstance(value, bool):
                raise ValidationError(f"feature {feature_name!r} must be numeric, not Boolean")
            try:
                feature_value = float(value)
            except (TypeError, ValueError) as exc:
                raise ValidationError(f"feature {feature_name!r} must be numeric") from exc
            if feature_name in names:
                raise ValidationError(f"duplicate observation feature: {feature_name}")
            if not isfinite(feature_value):
                raise ValidationError(f"feature {feature_name!r} must be finite")
            names.add(feature_name)
            normalized.append((feature_name, feature_value))
        if self.response_text is not None and not isinstance(self.response_text, str):
            raise ValidationError("response_text must be a string or null")
        object.__setattr__(self, "score", float(self.score))
        object.__setattr__(self, "features", tuple(normalized))

    @property
    def feature_dict(self) -> dict[str, float]:
        return dict(self.features)


def readonly_hidden_state(values: ArrayLike) -> FloatArray:
    """Validate a hidden-state vector for custom adapter implementations."""

    output = np.asarray(values, dtype=np.float64)
    if output.ndim != 1 or output.size == 0 or not np.all(np.isfinite(output)):
        raise ValidationError("hidden state must be a nonempty finite vector")
    output = output.copy()
    output.flags.writeable = False
    return output
