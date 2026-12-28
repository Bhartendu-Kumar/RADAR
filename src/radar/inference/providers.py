"""Maintained provider catalogue and OpenAI-compatible endpoint presets."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Literal


@dataclass(frozen=True, slots=True)
class ProviderInfo:
    type: str
    display_name: str
    protocol: Literal[
        "openai_compatible",
        "azure_openai",
        "anthropic",
        "google",
        "bedrock",
        "transformers",
    ]
    default_base_url: str | None
    credential: str
    token_logprobs: Literal["yes", "no", "model_dependent"]
    hidden_states: bool
    self_hosted: bool = False
    default_request_logprobs: bool = False
    max_tokens_field: Literal["max_tokens", "max_completion_tokens"] = "max_tokens"
    logprob_format: Literal["openai", "legacy"] = "openai"
    seed_supported: bool = True


_OPENAI_COMPATIBLE = (
    ProviderInfo(
        "openai",
        "OpenAI",
        "openai_compatible",
        "https://api.openai.com/v1",
        "OPENAI_API_KEY",
        "model_dependent",
        False,
        default_request_logprobs=True,
    ),
    ProviderInfo(
        "openrouter",
        "OpenRouter",
        "openai_compatible",
        "https://openrouter.ai/api/v1",
        "OPENROUTER_API_KEY",
        "model_dependent",
        False,
    ),
    ProviderInfo(
        "together",
        "Together AI",
        "openai_compatible",
        "https://api.together.ai/v1",
        "TOGETHER_API_KEY",
        "yes",
        False,
        default_request_logprobs=True,
        logprob_format="legacy",
    ),
    ProviderInfo(
        "fireworks",
        "Fireworks AI",
        "openai_compatible",
        "https://api.fireworks.ai/inference/v1",
        "FIREWORKS_API_KEY",
        "yes",
        False,
        default_request_logprobs=True,
    ),
    ProviderInfo(
        "groq",
        "Groq",
        "openai_compatible",
        "https://api.groq.com/openai/v1",
        "GROQ_API_KEY",
        "no",
        False,
    ),
    ProviderInfo(
        "deepseek",
        "DeepSeek",
        "openai_compatible",
        "https://api.deepseek.com/v1",
        "DEEPSEEK_API_KEY",
        "yes",
        False,
        default_request_logprobs=True,
    ),
    ProviderInfo(
        "mistral",
        "Mistral AI",
        "openai_compatible",
        "https://api.mistral.ai/v1",
        "MISTRAL_API_KEY",
        "model_dependent",
        False,
    ),
    ProviderInfo(
        "xai",
        "xAI",
        "openai_compatible",
        "https://api.x.ai/v1",
        "XAI_API_KEY",
        "model_dependent",
        False,
    ),
    ProviderInfo(
        "cerebras",
        "Cerebras",
        "openai_compatible",
        "https://api.cerebras.ai/v1",
        "CEREBRAS_API_KEY",
        "yes",
        False,
        default_request_logprobs=True,
    ),
    ProviderInfo(
        "sambanova",
        "SambaNova",
        "openai_compatible",
        "https://api.sambanova.ai/v1",
        "SAMBANOVA_API_KEY",
        "yes",
        False,
        default_request_logprobs=True,
    ),
    ProviderInfo(
        "nvidia_nim",
        "NVIDIA NIM",
        "openai_compatible",
        "https://integrate.api.nvidia.com/v1",
        "NVIDIA_API_KEY",
        "model_dependent",
        False,
    ),
    ProviderInfo(
        "huggingface",
        "Hugging Face Inference Providers",
        "openai_compatible",
        "https://router.huggingface.co/v1",
        "HF_TOKEN",
        "model_dependent",
        False,
    ),
    ProviderInfo(
        "perplexity",
        "Perplexity",
        "openai_compatible",
        "https://api.perplexity.ai",
        "PERPLEXITY_API_KEY",
        "no",
        False,
        seed_supported=False,
    ),
    ProviderInfo(
        "cohere",
        "Cohere Compatibility API",
        "openai_compatible",
        "https://api.cohere.ai/compatibility/v1",
        "COHERE_API_KEY",
        "no",
        False,
    ),
    ProviderInfo(
        "vllm",
        "vLLM",
        "openai_compatible",
        "http://localhost:8000/v1",
        "none",
        "yes",
        False,
        self_hosted=True,
        default_request_logprobs=True,
    ),
    ProviderInfo(
        "sglang",
        "SGLang",
        "openai_compatible",
        "http://localhost:30000/v1",
        "none",
        "yes",
        False,
        self_hosted=True,
        default_request_logprobs=True,
    ),
    ProviderInfo(
        "tgi",
        "Hugging Face TGI",
        "openai_compatible",
        "http://localhost:8080/v1",
        "none",
        "yes",
        False,
        self_hosted=True,
        default_request_logprobs=True,
    ),
    ProviderInfo(
        "ollama",
        "Ollama",
        "openai_compatible",
        "http://localhost:11434/v1",
        "none",
        "yes",
        False,
        self_hosted=True,
        default_request_logprobs=True,
    ),
    ProviderInfo(
        "lm_studio",
        "LM Studio",
        "openai_compatible",
        "http://localhost:1234/v1",
        "none",
        "model_dependent",
        False,
        self_hosted=True,
    ),
)

_NATIVE = (
    ProviderInfo(
        "azure_openai",
        "Azure OpenAI",
        "azure_openai",
        None,
        "AZURE_OPENAI_API_KEY or AZURE_OPENAI_BEARER_TOKEN",
        "model_dependent",
        False,
        default_request_logprobs=True,
    ),
    ProviderInfo(
        "anthropic",
        "Anthropic",
        "anthropic",
        "https://api.anthropic.com/v1",
        "ANTHROPIC_API_KEY",
        "no",
        False,
    ),
    ProviderInfo(
        "gemini",
        "Google Gemini Developer API",
        "google",
        "https://generativelanguage.googleapis.com/v1beta",
        "GEMINI_API_KEY",
        "model_dependent",
        False,
        default_request_logprobs=True,
    ),
    ProviderInfo(
        "vertex_ai",
        "Google Vertex AI",
        "google",
        None,
        "Application Default Credentials or GOOGLE_OAUTH_ACCESS_TOKEN",
        "model_dependent",
        False,
        default_request_logprobs=True,
    ),
    ProviderInfo(
        "bedrock",
        "Amazon Bedrock Converse",
        "bedrock",
        None,
        "AWS default credential chain",
        "no",
        False,
    ),
    ProviderInfo(
        "transformers",
        "Hugging Face Transformers",
        "transformers",
        None,
        "HF_TOKEN only for explicitly enabled gated downloads",
        "yes",
        True,
        self_hosted=True,
        default_request_logprobs=True,
    ),
)

PROVIDER_CATALOG = _NATIVE + _OPENAI_COMPATIBLE
OPENAI_COMPATIBLE_PRESETS = {item.type: item for item in _OPENAI_COMPATIBLE}


def provider_catalog() -> tuple[dict[str, object], ...]:
    """Return stable JSON-serializable provider discovery records."""

    return tuple(asdict(item) for item in PROVIDER_CATALOG)
