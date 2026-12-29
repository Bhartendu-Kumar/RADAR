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
    AnthropicBackend,
    AnthropicConfig,
    AzureMLBackend,
    AzureMLConfig,
    AzureOpenAIBackend,
    AzureOpenAIConfig,
    BedrockBackend,
    BedrockConfig,
    GoogleBackend,
    GoogleConfig,
    OpenAICompatibleBackend,
    OpenAICompatibleConfig,
    SageMakerBackend,
    SageMakerConfig,
    TransformersBackend,
    TransformersConfig,
    VertexEndpointBackend,
    VertexEndpointConfig,
)
from radar.inference.protocols import FeatureExtractor, InferenceBackend, ScoreExtractor
from radar.inference.providers import OPENAI_COMPATIBLE_PRESETS
from radar.inference.runner import CollectionSettings
from radar.inference.signals import (
    HiddenStateProjectionFeatures,
    TokenProbabilityScore,
    TokenStatisticsFeatures,
    VerbalizedConfidenceScore,
)
from radar.inference.types import GenerationConfig

BackendConfig = (
    OpenAICompatibleConfig
    | AzureOpenAIConfig
    | AnthropicConfig
    | GoogleConfig
    | BedrockConfig
    | SageMakerConfig
    | AzureMLConfig
    | VertexEndpointConfig
    | TransformersConfig
)
_ENVIRONMENT_NAME = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")


def backend_identity(config: BackendConfig) -> tuple[str, str]:
    """Return stable backend and provider identifiers without initializing a client."""

    if isinstance(config, OpenAICompatibleConfig):
        return "openai_compatible", config.provider
    if isinstance(config, GoogleConfig):
        return config.provider, config.provider
    if isinstance(config, AzureOpenAIConfig):
        name = "azure_openai"
    elif isinstance(config, AnthropicConfig):
        name = "anthropic"
    elif isinstance(config, BedrockConfig):
        name = "bedrock"
    elif isinstance(config, SageMakerConfig):
        name = "sagemaker"
    elif isinstance(config, AzureMLConfig):
        name = "azure_ml"
    elif isinstance(config, VertexEndpointConfig):
        name = "vertex_endpoint"
    elif isinstance(config, TransformersConfig):
        name = "transformers"
    else:
        raise ConfigurationError("unsupported collection backend configuration")
    return name, name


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


def _required_environment_name(value: object, name: str) -> str:
    output = _optional_environment_name(value, name)
    if output is None:
        raise ConfigurationError(f"{name} must be an environment variable name")
    return output


def _environment_headers(
    value: object,
    name: str,
) -> tuple[tuple[str, str], ...]:
    if value is None:
        return ()
    if not isinstance(value, dict) or not all(
        isinstance(header, str) and isinstance(environment, str)
        for header, environment in value.items()
    ):
        raise ConfigurationError(f"{name} must map HTTP header names to environment variable names")
    return tuple(
        (
            header,
            _required_environment_name(environment, f"{name}.{header}"),
        )
        for header, environment in value.items()
    )


def _openai_backend(
    raw: dict[str, object],
    provider_type: str,
) -> OpenAICompatibleConfig:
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
            "max_tokens_field",
            "logprob_format",
            "send_temperature",
            "extra_headers_env",
            "allow_insecure_http",
        },
        required={"type", "model"},
    )
    preset = OPENAI_COMPATIBLE_PRESETS.get(provider_type)
    default_base_url = "https://api.openai.com/v1" if preset is None else preset.default_base_url
    base_url = values.get("base_url", default_base_url)
    if base_url is None:
        raise ConfigurationError(f"provider {provider_type} requires backend.base_url")
    default_api_key_env = (
        "OPENAI_API_KEY"
        if preset is None
        else (None if preset.credential == "none" else preset.credential)
    )
    default_logprobs = True if preset is None else preset.default_request_logprobs
    request_logprobs = _boolean(
        values.get("request_logprobs", default_logprobs),
        "backend.request_logprobs",
    )
    if (
        preset is not None
        and preset.token_logprobs == "no"  # noqa: S105
        and request_logprobs
    ):
        raise ConfigurationError(f"{provider_type} does not expose token log probabilities")
    try:
        return OpenAICompatibleConfig(
            model=values["model"],
            provider=provider_type,
            base_url=base_url,
            api_key_env=_optional_environment_name(
                values.get("api_key_env", default_api_key_env),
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
            request_logprobs=request_logprobs,
            top_logprobs=integer(
                values.get("top_logprobs", 5),
                "backend.top_logprobs",
                minimum=1,
                maximum=20,
            ),
            max_tokens_field=values.get(
                "max_tokens_field",
                "max_tokens" if preset is None else preset.max_tokens_field,
            ),
            logprob_format=values.get(
                "logprob_format",
                "openai" if preset is None else preset.logprob_format,
            ),
            seed_supported=True if preset is None else preset.seed_supported,
            send_temperature=_boolean(
                values.get("send_temperature", True),
                "backend.send_temperature",
            ),
            extra_headers_env=_environment_headers(
                values.get("extra_headers_env"),
                "backend.extra_headers_env",
            ),
            allow_insecure_http=_boolean(
                values.get("allow_insecure_http", False),
                "backend.allow_insecure_http",
            ),
        )
    except ValidationError as exc:
        raise ConfigurationError(str(exc)) from exc


def _azure_backend(raw: dict[str, object]) -> AzureOpenAIConfig:
    values = mapping(
        raw,
        "backend",
        allowed={
            "type",
            "deployment",
            "endpoint",
            "api_version",
            "api_key_env",
            "bearer_token_env",
            "timeout_seconds",
            "max_retries",
            "retry_backoff_seconds",
            "request_logprobs",
            "top_logprobs",
            "max_tokens_field",
            "send_temperature",
        },
        required={"type", "deployment", "endpoint"},
    )
    try:
        return AzureOpenAIConfig(
            deployment=values["deployment"],
            endpoint=values["endpoint"],
            api_version=values.get("api_version", "2024-10-21"),
            api_key_env=_optional_environment_name(
                values.get("api_key_env", "AZURE_OPENAI_API_KEY"),
                "backend.api_key_env",
            ),
            bearer_token_env=_optional_environment_name(
                values.get("bearer_token_env"),
                "backend.bearer_token_env",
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
                minimum=1,
                maximum=20,
            ),
            max_tokens_field=values.get("max_tokens_field", "max_tokens"),
            send_temperature=_boolean(
                values.get("send_temperature", True),
                "backend.send_temperature",
            ),
        )
    except ValidationError as exc:
        raise ConfigurationError(str(exc)) from exc


def _anthropic_backend(raw: dict[str, object]) -> AnthropicConfig:
    values = mapping(
        raw,
        "backend",
        allowed={
            "type",
            "model",
            "base_url",
            "api_key_env",
            "anthropic_version",
            "timeout_seconds",
            "max_retries",
            "retry_backoff_seconds",
        },
        required={"type", "model"},
    )
    try:
        return AnthropicConfig(
            model=values["model"],
            base_url=values.get("base_url", "https://api.anthropic.com/v1"),
            api_key_env=_required_environment_name(
                values.get("api_key_env", "ANTHROPIC_API_KEY"),
                "backend.api_key_env",
            ),
            anthropic_version=values.get("anthropic_version", "2023-06-01"),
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
        )
    except ValidationError as exc:
        raise ConfigurationError(str(exc)) from exc


def _google_backend(raw: dict[str, object], provider_type: str) -> GoogleConfig:
    provider: Literal["gemini", "vertex_ai"] = (
        "gemini" if provider_type == "gemini" else "vertex_ai"
    )
    provider_fields = (
        {"base_url", "api_key_env"}
        if provider_type == "gemini"
        else {"project", "location", "vertex_endpoint", "access_token_env"}
    )
    values = mapping(
        raw,
        "backend",
        allowed={
            "type",
            "model",
            "timeout_seconds",
            "max_retries",
            "retry_backoff_seconds",
            "request_logprobs",
            "top_logprobs",
        }
        | provider_fields,
        required={"type", "model"},
    )
    try:
        return GoogleConfig(
            model=values["model"],
            provider=provider,
            project=values.get("project"),
            location=values.get("location", "us-central1"),
            base_url=values.get(
                "base_url",
                "https://generativelanguage.googleapis.com/v1beta",
            ),
            vertex_endpoint=values.get("vertex_endpoint"),
            api_key_env=_required_environment_name(
                values.get("api_key_env", "GEMINI_API_KEY"),
                "backend.api_key_env",
            ),
            access_token_env=_required_environment_name(
                values.get("access_token_env", "GOOGLE_OAUTH_ACCESS_TOKEN"),
                "backend.access_token_env",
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
                minimum=1,
                maximum=20,
            ),
        )
    except ValidationError as exc:
        raise ConfigurationError(str(exc)) from exc


def _bedrock_backend(raw: dict[str, object]) -> BedrockConfig:
    values = mapping(
        raw,
        "backend",
        allowed={"type", "model", "region", "profile"},
        required={"type", "model"},
    )
    try:
        return BedrockConfig(
            model=values["model"],
            region=values.get("region"),
            profile=values.get("profile"),
        )
    except ValidationError as exc:
        raise ConfigurationError(str(exc)) from exc


def _sagemaker_backend(raw: dict[str, object]) -> SageMakerConfig:
    values = mapping(
        raw,
        "backend",
        allowed={
            "type",
            "endpoint_name",
            "model",
            "region",
            "profile",
            "target_model",
            "inference_component",
            "request_logprobs",
            "top_logprobs",
            "max_tokens_field",
            "send_temperature",
            "seed_supported",
        },
        required={"type", "endpoint_name", "model"},
    )
    try:
        return SageMakerConfig(
            endpoint_name=values["endpoint_name"],
            model=values["model"],
            region=values.get("region"),
            profile=values.get("profile"),
            target_model=values.get("target_model"),
            inference_component=values.get("inference_component"),
            request_logprobs=_boolean(
                values.get("request_logprobs", False),
                "backend.request_logprobs",
            ),
            top_logprobs=integer(
                values.get("top_logprobs", 5),
                "backend.top_logprobs",
                minimum=1,
                maximum=20,
            ),
            max_tokens_field=values.get("max_tokens_field", "max_tokens"),
            send_temperature=_boolean(
                values.get("send_temperature", True),
                "backend.send_temperature",
            ),
            seed_supported=_boolean(
                values.get("seed_supported", True),
                "backend.seed_supported",
            ),
        )
    except ValidationError as exc:
        raise ConfigurationError(str(exc)) from exc


def _azure_ml_backend(raw: dict[str, object]) -> AzureMLConfig:
    values = mapping(
        raw,
        "backend",
        allowed={
            "type",
            "model",
            "endpoint_url",
            "credential_env",
            "deployment",
            "timeout_seconds",
            "max_retries",
            "retry_backoff_seconds",
            "request_logprobs",
            "top_logprobs",
            "max_tokens_field",
            "send_temperature",
            "seed_supported",
        },
        required={"type", "model", "endpoint_url"},
    )
    try:
        return AzureMLConfig(
            model=values["model"],
            endpoint_url=values["endpoint_url"],
            credential_env=_required_environment_name(
                values.get("credential_env", "AZUREML_ENDPOINT_CREDENTIAL"),
                "backend.credential_env",
            ),
            deployment=values.get("deployment"),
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
                values.get("request_logprobs", False),
                "backend.request_logprobs",
            ),
            top_logprobs=integer(
                values.get("top_logprobs", 5),
                "backend.top_logprobs",
                minimum=1,
                maximum=20,
            ),
            max_tokens_field=values.get("max_tokens_field", "max_tokens"),
            send_temperature=_boolean(
                values.get("send_temperature", True),
                "backend.send_temperature",
            ),
            seed_supported=_boolean(
                values.get("seed_supported", True),
                "backend.seed_supported",
            ),
        )
    except ValidationError as exc:
        raise ConfigurationError(str(exc)) from exc


def _vertex_endpoint_backend(raw: dict[str, object]) -> VertexEndpointConfig:
    values = mapping(
        raw,
        "backend",
        allowed={
            "type",
            "model",
            "project",
            "location",
            "endpoint_id",
            "mode",
            "endpoint_url",
            "access_token_env",
            "timeout_seconds",
            "max_retries",
            "retry_backoff_seconds",
            "request_logprobs",
            "top_logprobs",
            "max_tokens_field",
            "send_temperature",
            "seed_supported",
        },
        required={"type", "model"},
    )
    try:
        return VertexEndpointConfig(
            model=values["model"],
            project=values.get("project"),
            location=values.get("location", "us-central1"),
            endpoint_id=values.get("endpoint_id"),
            mode=values.get("mode", "raw_predict"),
            endpoint_url=values.get("endpoint_url"),
            access_token_env=_required_environment_name(
                values.get("access_token_env", "GOOGLE_OAUTH_ACCESS_TOKEN"),
                "backend.access_token_env",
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
                values.get("request_logprobs", False),
                "backend.request_logprobs",
            ),
            top_logprobs=integer(
                values.get("top_logprobs", 5),
                "backend.top_logprobs",
                minimum=1,
                maximum=20,
            ),
            max_tokens_field=values.get("max_tokens_field", "max_tokens"),
            send_temperature=_boolean(
                values.get("send_temperature", True),
                "backend.send_temperature",
            ),
            seed_supported=_boolean(
                values.get("seed_supported", True),
                "backend.seed_supported",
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
    if not isinstance(backend_type, str):
        raise ConfigurationError("backend.type must be a string")
    if backend_type == "openai_compatible" or backend_type in OPENAI_COMPATIBLE_PRESETS:
        backend: BackendConfig = _openai_backend(backend_raw, backend_type)
    elif backend_type == "azure_openai":
        backend = _azure_backend(backend_raw)
    elif backend_type == "anthropic":
        backend = _anthropic_backend(backend_raw)
    elif backend_type in {"gemini", "vertex_ai"}:
        backend = _google_backend(backend_raw, backend_type)
    elif backend_type == "bedrock":
        backend = _bedrock_backend(backend_raw)
    elif backend_type == "sagemaker":
        backend = _sagemaker_backend(backend_raw)
    elif backend_type == "azure_ml":
        backend = _azure_ml_backend(backend_raw)
    elif backend_type == "vertex_endpoint":
        backend = _vertex_endpoint_backend(backend_raw)
    elif backend_type == "transformers":
        backend = _transformers_backend(backend_raw)
    else:
        supported = sorted(
            {
                "anthropic",
                "azure_openai",
                "bedrock",
                "sagemaker",
                "azure_ml",
                "gemini",
                "openai_compatible",
                "transformers",
                "vertex_ai",
                "vertex_endpoint",
                *OPENAI_COMPATIBLE_PRESETS,
            }
        )
        raise ConfigurationError(f"backend.type must be one of: {', '.join(supported)}")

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
    if (
        isinstance(
            backend,
            (
                OpenAICompatibleConfig,
                SageMakerConfig,
                AzureMLConfig,
                VertexEndpointConfig,
            ),
        )
        and generation.seed is not None
        and not backend.seed_supported
    ):
        raise ConfigurationError(f"generation.seed is not supported by {backend_type}")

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
    if isinstance(
        backend,
        (
            OpenAICompatibleConfig,
            AzureOpenAIConfig,
            GoogleConfig,
            SageMakerConfig,
            AzureMLConfig,
            VertexEndpointConfig,
        ),
    ):
        if hidden_projection is not None:
            raise ConfigurationError(
                "hidden_projection is available only for the Transformers backend"
            )
        if (score == "token_probability" or token_statistics) and not backend.request_logprobs:
            raise ConfigurationError("token signals require backend.request_logprobs to be true")
    if isinstance(backend, (AnthropicConfig, BedrockConfig)):
        if score == "token_probability" or token_statistics:
            raise ConfigurationError(
                f"{backend_type} does not expose portable token log probabilities; "
                "use verbalized_confidence with token_statistics disabled"
            )
        if hidden_projection is not None:
            raise ConfigurationError(
                "hidden_projection is available only for the Transformers backend"
            )
        if generation.seed is not None:
            raise ConfigurationError(f"generation.seed is not supported by {backend_type}")
        if generation.temperature > 1.0:
            raise ConfigurationError(f"generation.temperature must not exceed 1 for {backend_type}")
    if isinstance(backend, TransformersConfig):
        if hidden_projection is not None and not backend.capture_hidden_state:
            raise ConfigurationError(
                "hidden_projection requires backend.capture_hidden_state to be true"
            )
        if generation.stop:
            raise ConfigurationError("generation.stop is not supported by the Transformers backend")
    signals = SignalConfig(
        score=score,
        verbalized_field=verbalized_field,
        token_statistics=token_statistics,
        hidden_projection=hidden_projection,
    )

    collection_raw = mapping(
        root.get("collection"),
        "collection",
        allowed={
            "samples_per_prompt",
            "max_concurrency",
            "include_response_text",
            "checkpoint_interval",
        },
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
                collection_raw.get("include_response_text", False),
                "collection.include_response_text",
            ),
            checkpoint_interval=integer(
                collection_raw.get("checkpoint_interval", 16),
                "collection.checkpoint_interval",
                minimum=1,
                maximum=1024,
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
    if isinstance(config, AzureOpenAIConfig):
        return AzureOpenAIBackend(config)
    if isinstance(config, AnthropicConfig):
        return AnthropicBackend(config)
    if isinstance(config, GoogleConfig):
        return GoogleBackend(config)
    if isinstance(config, BedrockConfig):
        return BedrockBackend(config)
    if isinstance(config, SageMakerConfig):
        return SageMakerBackend(config)
    if isinstance(config, AzureMLConfig):
        return AzureMLBackend(config)
    if isinstance(config, VertexEndpointConfig):
        return VertexEndpointBackend(config)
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
