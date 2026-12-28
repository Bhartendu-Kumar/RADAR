"""Strict configuration and factories for the opt-in collection workflow."""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from radar.config_utils import integer, mapping, number, read_yaml, resolve_path
from radar.errors import ConfigurationError, ValidationError
from radar.inference.backends import (
    OpenAICompatibleBackend,
    OpenAICompatibleConfig,
    TransformersBackend,
    TransformersConfig,
)
from radar.inference.protocols import FeatureExtractor, InferenceBackend, ScoreExtractor
from radar.inference.runner import CollectionSettings
from radar.inference.signals import (
    HiddenStateProjectionFeatures,
    TokenProbabilityScore,
    TokenStatisticsFeatures,
    VerbalizedConfidenceScore,
)
from radar.inference.types import GenerationConfig

BackendConfig = OpenAICompatibleConfig | TransformersConfig
_ENVIRONMENT_NAME = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")


@dataclass(frozen=True, slots=True)
class SignalConfig:
    score: Literal["token_probability", "verbalized_confidence"]
    verbalized_field: str
    token_statistics: bool
    hidden_projection: HiddenStateProjectionFeatures | None


@dataclass(frozen=True, slots=True)
class CollectionConfig:
    source_path: Path
    source_sha256: str
    input_path: Path
    output_path: Path
    backend: BackendConfig
    generation: GenerationConfig
    signals: SignalConfig
    collection: CollectionSettings


def _boolean(value: object, name: str) -> bool:
    if not isinstance(value, bool):
        raise ConfigurationError(f"{name} must be Boolean")
    return value


def _optional_environment_name(value: object, name: str) -> str | None:
    if value is None:
        return None
    if not isinstance(value, str) or _ENVIRONMENT_NAME.fullmatch(value) is None:
        raise ConfigurationError(f"{name} must be an environment variable name or null")
    return value


def _openai_backend(raw: dict[str, object]) -> OpenAICompatibleConfig:
    values = mapping(
        raw,
        "backend",
        allowed={
            "type",
            "model",
            "base_url",
            "api_key_env",
            "organization_env",
            "timeout_seconds",
            "max_retries",
            "retry_backoff_seconds",
            "request_logprobs",
            "top_logprobs",
        },
        required={"type", "model"},
    )
    try:
        return OpenAICompatibleConfig(
            model=values["model"],
            base_url=values.get("base_url", "https://api.openai.com/v1"),
            api_key_env=_optional_environment_name(
                values.get("api_key_env", "OPENAI_API_KEY"),
                "backend.api_key_env",
            ),
            organization_env=_optional_environment_name(
                values.get("organization_env"),
                "backend.organization_env",
            ),
            timeout_seconds=number(
                values.get("timeout_seconds", 60.0),
                "backend.timeout_seconds",
                low=0.1,
                high=3600.0,
                inclusive=True,
            ),
            max_retries=integer(
                values.get("max_retries", 3),
                "backend.max_retries",
                minimum=0,
                maximum=10,
            ),
            retry_backoff_seconds=number(
                values.get("retry_backoff_seconds", 1.0),
                "backend.retry_backoff_seconds",
                low=0.0,
                high=60.0,
                inclusive=True,
            ),
            request_logprobs=_boolean(
                values.get("request_logprobs", True),
                "backend.request_logprobs",
            ),
            top_logprobs=integer(
                values.get("top_logprobs", 5),
                "backend.top_logprobs",
                minimum=2,
                maximum=20,
            ),
        )
    except ValidationError as exc:
        raise ConfigurationError(str(exc)) from exc


def _transformers_backend(raw: dict[str, object]) -> TransformersConfig:
    values = mapping(
        raw,
        "backend",
        allowed={
            "type",
            "model",
            "revision",
            "device",
            "dtype",
            "local_files_only",
            "use_chat_template",
            "capture_hidden_state",
            "hidden_state_layer",
            "hidden_state_pooling",
        },
        required={"type", "model"},
    )
    try:
        return TransformersConfig(
            model=values["model"],
            revision=values.get("revision"),
            device=values.get("device", "auto"),
            dtype=values.get("dtype", "auto"),
            local_files_only=_boolean(
                values.get("local_files_only", True),
                "backend.local_files_only",
            ),
            use_chat_template=_boolean(
                values.get("use_chat_template", True),
                "backend.use_chat_template",
            ),
            capture_hidden_state=_boolean(
                values.get("capture_hidden_state", False),
                "backend.capture_hidden_state",
            ),
            hidden_state_layer=integer(
                values.get("hidden_state_layer", -1),
                "backend.hidden_state_layer",
                minimum=-10_000,
                maximum=10_000,
            ),
            hidden_state_pooling=values.get(
                "hidden_state_pooling",
                "mean_generated",
            ),
        )
    except ValidationError as exc:
        raise ConfigurationError(str(exc)) from exc


def load_collection_config(path: str | Path) -> CollectionConfig:
    source, payload, raw = read_yaml(path)
    root = mapping(
        raw,
        "configuration",
        allowed={
            "version",
            "input",
            "output",
            "backend",
            "generation",
            "signals",
            "collection",
        },
        required={"version", "input", "output", "backend"},
    )
    if isinstance(root["version"], bool) or not isinstance(root["version"], int):
        raise ConfigurationError("configuration.version must equal integer 1")
    if root["version"] != 1:
        raise ConfigurationError("configuration.version must equal 1")
    base = source.parent
    input_path = resolve_path(root["input"], "input", base)
    output_path = resolve_path(root["output"], "output", base)

    backend_raw = mapping(
        root["backend"],
        "backend",
        allowed=set(root["backend"]) if isinstance(root["backend"], dict) else set(),
        required={"type"},
    )
    backend_type = backend_raw["type"]
    if backend_type == "openai_compatible":
        backend: BackendConfig = _openai_backend(backend_raw)
    elif backend_type == "transformers":
        backend = _transformers_backend(backend_raw)
    else:
        raise ConfigurationError("backend.type must be openai_compatible or transformers")

    generation_raw = mapping(
        root.get("generation"),
        "generation",
        allowed={"max_new_tokens", "temperature", "top_p", "seed", "stop"},
    )
    stop_value = generation_raw.get("stop", [])
    if not isinstance(stop_value, list) or not all(isinstance(value, str) for value in stop_value):
        raise ConfigurationError("generation.stop must be a list of strings")
    seed = generation_raw.get("seed")
    if seed is not None:
        seed = integer(seed, "generation.seed", minimum=0)
    try:
        generation = GenerationConfig(
            max_new_tokens=integer(
                generation_raw.get("max_new_tokens", 128),
                "generation.max_new_tokens",
                minimum=1,
                maximum=8192,
            ),
            temperature=number(
                generation_raw.get("temperature", 0.0),
                "generation.temperature",
                low=0.0,
                high=5.0,
                inclusive=True,
            ),
            top_p=number(
                generation_raw.get("top_p", 1.0),
                "generation.top_p",
                low=0.0,
                high=1.0,
                inclusive=True,
            ),
            seed=seed,
            stop=tuple(stop_value),
        )
    except ValidationError as exc:
        raise ConfigurationError(str(exc)) from exc

    signals_raw = mapping(
        root.get("signals"),
        "signals",
        allowed={
            "score",
            "verbalized_field",
            "token_statistics",
            "hidden_projection",
        },
    )
    score = signals_raw.get("score", "token_probability")
    if score not in {"token_probability", "verbalized_confidence"}:
        raise ConfigurationError("signals.score must be token_probability or verbalized_confidence")
    verbalized_field = signals_raw.get("verbalized_field", "confidence")
    if not isinstance(verbalized_field, str) or not verbalized_field:
        raise ConfigurationError("signals.verbalized_field must be nonempty")
    token_statistics = _boolean(
        signals_raw.get("token_statistics", True),
        "signals.token_statistics",
    )
    hidden_raw = signals_raw.get("hidden_projection")
    hidden_projection = None
    if hidden_raw is not None:
        hidden_values = mapping(
            hidden_raw,
            "signals.hidden_projection",
            allowed={"dimensions", "seed", "normalize", "prefix"},
        )
        try:
            hidden_projection = HiddenStateProjectionFeatures(
                dimensions=integer(
                    hidden_values.get("dimensions", 64),
                    "signals.hidden_projection.dimensions",
                    minimum=1,
                    maximum=1024,
                ),
                seed=integer(
                    hidden_values.get("seed", 2027),
                    "signals.hidden_projection.seed",
                    minimum=0,
                ),
                normalize=_boolean(
                    hidden_values.get("normalize", True),
                    "signals.hidden_projection.normalize",
                ),
                prefix=hidden_values.get("prefix", "hidden"),
            )
        except ValidationError as exc:
            raise ConfigurationError(str(exc)) from exc
    if isinstance(backend, OpenAICompatibleConfig):
        if hidden_projection is not None:
            raise ConfigurationError(
                "hidden_projection is available only for the Transformers backend"
            )
        if (score == "token_probability" or token_statistics) and not backend.request_logprobs:
            raise ConfigurationError("token signals require backend.request_logprobs to be true")
    if isinstance(backend, TransformersConfig):
        if hidden_projection is not None and not backend.capture_hidden_state:
            raise ConfigurationError(
                "hidden_projection requires backend.capture_hidden_state to be true"
            )
        if generation.stop:
            raise ConfigurationError("generation.stop is not supported by the Transformers backend")
    if not token_statistics and hidden_projection is None:
        raise ConfigurationError("at least one feature signal must be enabled")
    signals = SignalConfig(
        score=score,
        verbalized_field=verbalized_field,
        token_statistics=token_statistics,
        hidden_projection=hidden_projection,
    )

    collection_raw = mapping(
        root.get("collection"),
        "collection",
        allowed={"samples_per_prompt", "max_concurrency", "include_response_text"},
    )
    try:
        collection = CollectionSettings(
            samples_per_prompt=integer(
                collection_raw.get("samples_per_prompt", 1),
                "collection.samples_per_prompt",
                minimum=1,
                maximum=128,
            ),
            max_concurrency=integer(
                collection_raw.get("max_concurrency", 4),
                "collection.max_concurrency",
                minimum=1,
                maximum=1024,
            ),
            include_response_text=_boolean(
                collection_raw.get("include_response_text", True),
                "collection.include_response_text",
            ),
        )
    except ValidationError as exc:
        raise ConfigurationError(str(exc)) from exc
    if input_path == output_path:
        raise ConfigurationError("input and output paths must be distinct")
    if output_path.suffix.lower() != ".csv":
        raise ConfigurationError("output must use the .csv extension")
    return CollectionConfig(
        source_path=source,
        source_sha256=hashlib.sha256(payload).hexdigest(),
        input_path=input_path,
        output_path=output_path,
        backend=backend,
        generation=generation,
        signals=signals,
        collection=collection,
    )


def build_backend(config: BackendConfig) -> InferenceBackend:
    if isinstance(config, OpenAICompatibleConfig):
        return OpenAICompatibleBackend(config)
    return TransformersBackend(config)


def build_score_extractor(config: SignalConfig) -> ScoreExtractor:
    if config.score == "token_probability":
        return TokenProbabilityScore()
    return VerbalizedConfidenceScore(field=config.verbalized_field)


def build_feature_extractors(
    config: SignalConfig,
) -> tuple[FeatureExtractor, ...]:
    output: list[FeatureExtractor] = []
    if config.token_statistics:
        output.append(TokenStatisticsFeatures())
    if config.hidden_projection is not None:
        output.append(config.hidden_projection)
    return tuple(output)
