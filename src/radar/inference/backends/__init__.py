"""Built-in opt-in inference backends."""

from radar.inference.backends.openai_compatible import (
    OpenAICompatibleBackend,
    OpenAICompatibleConfig,
)
from radar.inference.backends.transformers import TransformersBackend, TransformersConfig

__all__ = [
    "OpenAICompatibleBackend",
    "OpenAICompatibleConfig",
    "TransformersBackend",
    "TransformersConfig",
]
