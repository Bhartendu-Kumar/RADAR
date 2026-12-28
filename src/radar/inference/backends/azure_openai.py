"""Native Azure OpenAI chat-completions adapter."""

from __future__ import annotations

import os
import re
from dataclasses import dataclass
from typing import Any, Literal
from urllib.parse import quote

from radar.errors import InferenceError, ValidationError
from radar.inference.backends._http import (
    import_httpx,
    request_json,
    validate_base_url,
    validate_environment_name,
    validate_http_controls,
)
from radar.inference.backends.openai_compatible import _parse_chat_completion
from radar.inference.types import GenerationConfig, InferenceOutput, InferenceRequest

_API_VERSION = re.compile(r"[A-Za-z0-9._-]+")


@dataclass(frozen=True, slots=True)
class AzureOpenAIConfig:
    deployment: str
    endpoint: str
    api_version: str = "2024-10-21"
    api_key_env: str | None = "AZURE_OPENAI_API_KEY"
    bearer_token_env: str | None = None
    timeout_seconds: float = 60.0
    max_retries: int = 3
    retry_backoff_seconds: float = 1.0
    request_logprobs: bool = True
    top_logprobs: int = 5
    max_tokens_field: Literal["max_tokens", "max_completion_tokens"] = "max_tokens"
    send_temperature: bool = True

    def __post_init__(self) -> None:
        if not isinstance(self.deployment, str) or not self.deployment.strip():
            raise ValidationError("backend.deployment must be a nonempty string")
        if (
            not isinstance(self.api_version, str)
            or _API_VERSION.fullmatch(self.api_version) is None
        ):
            raise ValidationError("backend.api_version is invalid")
        key_env = validate_environment_name(self.api_key_env, "backend.api_key_env")
        token_env = validate_environment_name(
            self.bearer_token_env,
            "backend.bearer_token_env",
        )
        if key_env is None and token_env is None:
            raise ValidationError("Azure OpenAI requires an API key or bearer-token environment")
        if not isinstance(self.request_logprobs, bool):
            raise ValidationError("backend.request_logprobs must be Boolean")
        if (
            isinstance(self.top_logprobs, bool)
            or not isinstance(self.top_logprobs, int)
            or not 1 <= self.top_logprobs <= 20
        ):
            raise ValidationError("backend.top_logprobs must lie between 1 and 20")
        if self.max_tokens_field not in {"max_tokens", "max_completion_tokens"}:
            raise ValidationError(
                "backend.max_tokens_field must be max_tokens or max_completion_tokens"
            )
        if not isinstance(self.send_temperature, bool):
            raise ValidationError("backend.send_temperature must be Boolean")
        endpoint = validate_base_url(
            self.endpoint,
            "backend.endpoint",
            allow_local_http=False,
        )
        timeout, retries, backoff = validate_http_controls(
            self.timeout_seconds,
            self.max_retries,
            self.retry_backoff_seconds,
        )
        object.__setattr__(self, "endpoint", endpoint)
        object.__setattr__(self, "timeout_seconds", timeout)
        object.__setattr__(self, "max_retries", retries)
        object.__setattr__(self, "retry_backoff_seconds", backoff)


class AzureOpenAIBackend:
    def __init__(self, config: AzureOpenAIConfig, *, client: Any | None = None) -> None:
        httpx = import_httpx()
        self.config = config
        self._httpx = httpx
        self._owns_client = client is None
        self._client = (
            httpx.AsyncClient(timeout=config.timeout_seconds) if client is None else client
        )

    @property
    def name(self) -> str:
        return "azure_openai"

    def _headers(self) -> dict[str, str]:
        headers = {"Content-Type": "application/json"}
        if self.config.api_key_env is not None:
            api_key = os.environ.get(self.config.api_key_env)
            if api_key:
                headers["api-key"] = api_key
                return headers
        if self.config.bearer_token_env is not None:
            token = os.environ.get(self.config.bearer_token_env)
            if token:
                headers["Authorization"] = f"Bearer {token}"
                return headers
        raise InferenceError("required Azure OpenAI credential environment variable is unset")

    async def generate(
        self,
        request: InferenceRequest,
        config: GenerationConfig,
    ) -> InferenceOutput:
        messages: list[dict[str, str]] = []
        if request.system_prompt is not None:
            messages.append({"role": "system", "content": request.system_prompt})
        messages.append({"role": "user", "content": request.prompt})
        payload: dict[str, Any] = {
            "messages": messages,
            self.config.max_tokens_field: config.max_new_tokens,
        }
        if self.config.send_temperature:
            payload["temperature"] = config.temperature
        if config.top_p < 1.0:
            payload["top_p"] = config.top_p
        if config.seed is not None:
            payload["seed"] = config.seed
        if config.stop:
            payload["stop"] = list(config.stop)
        if self.config.request_logprobs:
            payload["logprobs"] = True
            payload["top_logprobs"] = self.config.top_logprobs
        url = (
            f"{self.config.endpoint}/openai/deployments/"
            f"{quote(self.config.deployment, safe='')}/chat/completions"
            f"?api-version={quote(self.config.api_version, safe='')}"
        )
        parsed = await request_json(
            client=self._client,
            httpx_module=self._httpx,
            provider="Azure OpenAI",
            url=url,
            headers=self._headers(),
            payload=payload,
            max_retries=self.config.max_retries,
            retry_backoff_seconds=self.config.retry_backoff_seconds,
        )
        return _parse_chat_completion(
            parsed,
            require_logprobs=self.config.request_logprobs,
        )

    async def close(self) -> None:
        if self._owns_client:
            await self._client.aclose()
