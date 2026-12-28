"""Native Anthropic Messages API adapter."""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Any

from radar.errors import InferenceError, ValidationError
from radar.inference.backends._http import (
    import_httpx,
    request_json,
    validate_base_url,
    validate_environment_name,
    validate_http_controls,
)
from radar.inference.types import GenerationConfig, InferenceOutput, InferenceRequest


@dataclass(frozen=True, slots=True)
class AnthropicConfig:
    model: str
    base_url: str = "https://api.anthropic.com/v1"
    api_key_env: str = "ANTHROPIC_API_KEY"
    anthropic_version: str = "2023-06-01"
    timeout_seconds: float = 60.0
    max_retries: int = 3
    retry_backoff_seconds: float = 1.0

    def __post_init__(self) -> None:
        if not isinstance(self.model, str) or not self.model.strip():
            raise ValidationError("backend.model must be a nonempty string")
        if not isinstance(self.anthropic_version, str) or not self.anthropic_version.strip():
            raise ValidationError("backend.anthropic_version must be nonempty")
        validate_environment_name(self.api_key_env, "backend.api_key_env")
        base_url = validate_base_url(self.base_url, "backend.base_url")
        timeout, retries, backoff = validate_http_controls(
            self.timeout_seconds,
            self.max_retries,
            self.retry_backoff_seconds,
        )
        object.__setattr__(self, "base_url", base_url)
        object.__setattr__(self, "timeout_seconds", timeout)
        object.__setattr__(self, "max_retries", retries)
        object.__setattr__(self, "retry_backoff_seconds", backoff)


def _parse_anthropic_response(payload: Any) -> InferenceOutput:
    if not isinstance(payload, dict) or not isinstance(payload.get("content"), list):
        raise InferenceError("Anthropic response is missing content blocks")
    text = "".join(
        block["text"]
        for block in payload["content"]
        if isinstance(block, dict)
        and block.get("type") == "text"
        and isinstance(block.get("text"), str)
    )
    if not text:
        raise InferenceError("Anthropic response contains no text")
    return InferenceOutput(text=text)


class AnthropicBackend:
    def __init__(self, config: AnthropicConfig, *, client: Any | None = None) -> None:
        httpx = import_httpx()
        self.config = config
        self._httpx = httpx
        self._owns_client = client is None
        self._client = (
            httpx.AsyncClient(timeout=config.timeout_seconds) if client is None else client
        )

    @property
    def name(self) -> str:
        return "anthropic"

    def _headers(self) -> dict[str, str]:
        api_key = os.environ.get(self.config.api_key_env)
        if not api_key:
            raise InferenceError(
                f"required API key environment variable is unset: {self.config.api_key_env}"
            )
        return {
            "Content-Type": "application/json",
            "x-api-key": api_key,
            "anthropic-version": self.config.anthropic_version,
        }

    async def generate(
        self,
        request: InferenceRequest,
        config: GenerationConfig,
    ) -> InferenceOutput:
        if config.seed is not None:
            raise InferenceError("Anthropic does not expose a deterministic generation seed")
        payload: dict[str, Any] = {
            "model": self.config.model,
            "messages": [{"role": "user", "content": request.prompt}],
            "max_tokens": config.max_new_tokens,
            "temperature": config.temperature,
            "top_p": config.top_p,
        }
        if request.system_prompt is not None:
            payload["system"] = request.system_prompt
        if config.stop:
            payload["stop_sequences"] = list(config.stop)
        parsed = await request_json(
            client=self._client,
            httpx_module=self._httpx,
            provider="Anthropic",
            url=f"{self.config.base_url}/messages",
            headers=self._headers(),
            payload=payload,
            max_retries=self.config.max_retries,
            retry_backoff_seconds=self.config.retry_backoff_seconds,
        )
        return _parse_anthropic_response(parsed)

    async def close(self) -> None:
        if self._owns_client:
            await self._client.aclose()
