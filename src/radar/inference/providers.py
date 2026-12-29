"""Maintained provider catalogue and OpenAI-compatible endpoint presets."""

from __future__ import annotations

import importlib.util
from dataclasses import asdict, dataclass
from typing import Literal

DeploymentClass = Literal["hosted_api", "managed_endpoint", "self_hosted", "local_model"]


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
        "sagemaker",
        "azure_ml",
        "vertex_endpoint",
        "transformers",
    ]
    default_base_url: str | None
    credential: str
    token_logprobs: Literal["yes", "no", "model_dependent"]
    hidden_states: bool
    self_hosted: bool = False
    deployment: DeploymentClass = "hosted_api"
    air_gapped: bool = False
    default_request_logprobs: bool = False
    max_tokens_field: Literal["max_tokens", "max_completion_tokens"] = "max_tokens"
    logprob_format: Literal["openai", "legacy"] = "openai"
    seed_supported: bool = True

    def __post_init__(self) -> None:
        deployments = {"hosted_api", "managed_endpoint", "self_hosted", "local_model"}
        if self.deployment not in deployments:
            raise ValueError(f"invalid provider deployment class: {self.deployment}")
        local = self.deployment in {"self_hosted", "local_model"}
        if self.self_hosted != local:
            raise ValueError(f"provider {self.type} has inconsistent self-hosted metadata")
        if self.air_gapped and not local:
            raise ValueError(f"provider {self.type} cannot be air-gapped")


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
        "runpod",
        "RunPod Serverless vLLM",
        "openai_compatible",
        None,
        "RUNPOD_API_KEY",
        "yes",
        False,
        deployment="managed_endpoint",
        default_request_logprobs=True,
    ),
    ProviderInfo(
        "modal",
        "Modal vLLM",
        "openai_compatible",
        None,
        "MODAL_PROXY_TOKEN",
        "model_dependent",
        False,
        deployment="managed_endpoint",
    ),
    ProviderInfo(
        "baseten",
        "Baseten Model API",
        "openai_compatible",
        "https://inference.baseten.co/v1",
        "BASETEN_API_KEY",
        "model_dependent",
        False,
        deployment="managed_endpoint",
    ),
    ProviderInfo(
        "baseten_deployment",
        "Baseten Dedicated Deployment",
        "openai_compatible",
        None,
        "BASETEN_API_KEY",
        "model_dependent",
        False,
        deployment="managed_endpoint",
    ),
    ProviderInfo(
        "huggingface_endpoint",
        "Hugging Face Inference Endpoint",
        "openai_compatible",
        None,
        "HF_TOKEN",
        "model_dependent",
        False,
        deployment="managed_endpoint",
    ),
    ProviderInfo(
        "coreweave",
        "CoreWeave Serverless Inference",
        "openai_compatible",
        "https://api.inference.wandb.ai/v1",
        "COREWEAVE_API_KEY",
        "yes",
        False,
        deployment="managed_endpoint",
        default_request_logprobs=True,
    ),
    ProviderInfo(
        "coreweave_deployment",
        "CoreWeave Dedicated Inference",
        "openai_compatible",
        None,
        "COREWEAVE_API_KEY",
        "model_dependent",
        False,
        deployment="managed_endpoint",
    ),
    ProviderInfo(
        "bentoml",
        "BentoML vLLM Deployment",
        "openai_compatible",
        None,
        "none",
        "model_dependent",
        False,
        self_hosted=True,
        deployment="self_hosted",
        air_gapped=True,
    ),
    ProviderInfo(
        "lambda_vllm",
        "Lambda Cloud VM with vLLM",
        "openai_compatible",
        None,
        "none",
        "yes",
        False,
        self_hosted=True,
        deployment="self_hosted",
        air_gapped=True,
        default_request_logprobs=True,
    ),
    ProviderInfo(
        "databricks",
        "Databricks Model Serving",
        "openai_compatible",
        None,
        "DATABRICKS_TOKEN",
        "model_dependent",
        False,
        deployment="managed_endpoint",
    ),
    ProviderInfo(
        "azure_ai_foundry",
        "Microsoft Foundry OpenAI-Compatible Endpoint",
        "openai_compatible",
        None,
        "AZURE_OPENAI_API_KEY",
        "model_dependent",
        False,
        deployment="managed_endpoint",
    ),
    ProviderInfo(
        "cloudflare_workers_ai",
        "Cloudflare Workers AI",
        "openai_compatible",
        None,
        "CLOUDFLARE_API_TOKEN",
        "model_dependent",
        False,
        deployment="managed_endpoint",
    ),
    ProviderInfo(
        "snowflake_cortex",
        "Snowflake Cortex",
        "openai_compatible",
        None,
        "SNOWFLAKE_TOKEN",
        "model_dependent",
        False,
        deployment="managed_endpoint",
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
        deployment="self_hosted",
        air_gapped=True,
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
        deployment="self_hosted",
        air_gapped=True,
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
        deployment="self_hosted",
        air_gapped=True,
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
        deployment="self_hosted",
        air_gapped=True,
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
        deployment="self_hosted",
        air_gapped=True,
    ),
    ProviderInfo(
        "llama_cpp",
        "llama.cpp Server",
        "openai_compatible",
        "http://localhost:8080/v1",
        "none",
        "model_dependent",
        False,
        self_hosted=True,
        deployment="self_hosted",
        air_gapped=True,
    ),
    ProviderInfo(
        "localai",
        "LocalAI",
        "openai_compatible",
        "http://localhost:8080/v1",
        "none",
        "model_dependent",
        False,
        self_hosted=True,
        deployment="self_hosted",
        air_gapped=True,
    ),
    ProviderInfo(
        "tensorrt_llm",
        "NVIDIA TensorRT-LLM Server",
        "openai_compatible",
        "http://localhost:8000/v1",
        "none",
        "model_dependent",
        False,
        self_hosted=True,
        deployment="self_hosted",
        air_gapped=True,
    ),
    ProviderInfo(
        "ray_serve",
        "Ray Serve LLM",
        "openai_compatible",
        "http://localhost:8000/v1",
        "none",
        "model_dependent",
        False,
        self_hosted=True,
        deployment="self_hosted",
        air_gapped=True,
    ),
    ProviderInfo(
        "kserve",
        "KServe Generative Inference",
        "openai_compatible",
        None,
        "none",
        "model_dependent",
        False,
        self_hosted=True,
        deployment="self_hosted",
        air_gapped=True,
    ),
    ProviderInfo(
        "litellm",
        "LiteLLM Proxy",
        "openai_compatible",
        "http://localhost:4000/v1",
        "none",
        "model_dependent",
        False,
        self_hosted=True,
        deployment="self_hosted",
        air_gapped=True,
    ),
    ProviderInfo(
        "nvidia_nim_local",
        "Self-Hosted NVIDIA NIM",
        "openai_compatible",
        "http://localhost:8000/v1",
        "none",
        "model_dependent",
        False,
        self_hosted=True,
        deployment="self_hosted",
        air_gapped=True,
    ),
    ProviderInfo(
        "mlx_lm",
        "MLX-LM Server",
        "openai_compatible",
        "http://localhost:8080/v1",
        "none",
        "model_dependent",
        False,
        self_hosted=True,
        deployment="self_hosted",
        air_gapped=True,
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
        deployment="managed_endpoint",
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
        deployment="managed_endpoint",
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
        "sagemaker",
        "Amazon SageMaker vLLM/LMI Endpoint",
        "sagemaker",
        None,
        "AWS default credential chain",
        "model_dependent",
        False,
        deployment="managed_endpoint",
    ),
    ProviderInfo(
        "azure_ml",
        "Azure ML Online Endpoint",
        "azure_ml",
        None,
        "AZUREML_ENDPOINT_CREDENTIAL",
        "model_dependent",
        False,
        deployment="managed_endpoint",
    ),
    ProviderInfo(
        "vertex_endpoint",
        "Vertex AI Custom vLLM Endpoint",
        "vertex_endpoint",
        None,
        "Application Default Credentials or GOOGLE_OAUTH_ACCESS_TOKEN",
        "model_dependent",
        False,
        deployment="managed_endpoint",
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
        deployment="local_model",
        air_gapped=True,
        default_request_logprobs=True,
    ),
)

PROVIDER_CATALOG = _NATIVE + _OPENAI_COMPATIBLE
OPENAI_COMPATIBLE_PRESETS = {item.type: item for item in _OPENAI_COMPATIBLE}


def provider_catalog() -> tuple[dict[str, object], ...]:
    """Return stable JSON-serializable provider discovery records."""

    return tuple(asdict(item) for item in PROVIDER_CATALOG)


_PROTOCOL_DEPENDENCIES: dict[str, tuple[str, tuple[str, ...]]] = {
    "openai_compatible": ("openai-compatible", ("httpx",)),
    "azure_openai": ("azure-openai", ("httpx",)),
    "anthropic": ("anthropic", ("httpx",)),
    "google": ("google", ("google.auth", "httpx")),
    "bedrock": ("bedrock", ("boto3",)),
    "sagemaker": ("sagemaker", ("boto3",)),
    "azure_ml": ("azure-ml", ("httpx",)),
    "vertex_endpoint": ("google", ("google.auth", "httpx")),
    "transformers": ("transformers", ("safetensors", "torch", "transformers")),
}


def _module_available(name: str) -> bool:
    try:
        return importlib.util.find_spec(name) is not None
    except (ImportError, ModuleNotFoundError, ValueError):
        return False


def provider_status_catalog() -> tuple[dict[str, object], ...]:
    """Return provider records with local optional-dependency readiness."""

    output: list[dict[str, object]] = []
    for provider in PROVIDER_CATALOG:
        extra, modules = _PROTOCOL_DEPENDENCIES[provider.protocol]
        missing = tuple(module for module in modules if not _module_available(module))
        output.append(
            {
                **asdict(provider),
                "extra": extra,
                "installed": not missing,
                "missing_modules": missing,
            }
        )
    return tuple(output)
