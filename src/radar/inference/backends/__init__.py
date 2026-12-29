"""Built-in opt-in inference backends."""

from radar.inference.backends.anthropic import AnthropicBackend, AnthropicConfig
from radar.inference.backends.azure_ml import AzureMLBackend, AzureMLConfig
from radar.inference.backends.azure_openai import AzureOpenAIBackend, AzureOpenAIConfig
from radar.inference.backends.bedrock import BedrockBackend, BedrockConfig
from radar.inference.backends.google import GoogleBackend, GoogleConfig
from radar.inference.backends.openai_compatible import (
    OpenAICompatibleBackend,
    OpenAICompatibleConfig,
)
from radar.inference.backends.sagemaker import SageMakerBackend, SageMakerConfig
from radar.inference.backends.transformers import TransformersBackend, TransformersConfig
from radar.inference.backends.vertex_endpoint import (
    VertexEndpointBackend,
    VertexEndpointConfig,
)

__all__ = [
    "AnthropicBackend",
    "AnthropicConfig",
    "AzureOpenAIBackend",
    "AzureOpenAIConfig",
    "AzureMLBackend",
    "AzureMLConfig",
    "BedrockBackend",
    "BedrockConfig",
    "GoogleBackend",
    "GoogleConfig",
    "OpenAICompatibleBackend",
    "OpenAICompatibleConfig",
    "SageMakerBackend",
    "SageMakerConfig",
    "TransformersBackend",
    "TransformersConfig",
    "VertexEndpointBackend",
    "VertexEndpointConfig",
]
