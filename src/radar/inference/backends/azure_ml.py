"""Azure Machine Learning online endpoint adapter for OpenAI-shaped containers."""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Any, Literal

from radar.errors import InferenceError, ValidationError
from radar.inference.backends._http import (
    import_httpx,
    request_json,
    validate_base_url,
    validate_environment_name,
    validate_http_controls,
)
from radar.inference.backends.openai_compatible import (
    _build_chat_completion_payload,
    _parse_chat_completion,
)
from radar.inference.types import GenerationConfig, InferenceOutput, InferenceRequest


@dataclass(frozen=True, slots=True)
class AzureMLConfig:
    model: str
    endpoint_url: str
    credential_env: str = "AZUREML_ENDPOINT_CREDENTIAL"
    deployment: str | None = None
    timeout_seconds: float = 60.0
    max_retries: int = 3
    retry_backoff_seconds: float = 1.0
    request_logprobs: bool = False
    top_logprobs: int = 5
    max_tokens_field: Literal["max_tokens", "max_completion_tokens"] = "max_tokens"
    send_temperature: bool = True
    seed_supported: bool = True

    def __post_init__(self) -> None:
        if not isinstance(self.model, str) or not self.model.strip():
            raise ValidationError("backend.model must be a nonempty string")
        endpoint = validate_base_url(
            self.endpoint_url,
            "backend.endpoint_url",
            allow_local_http=False,
        )
        validate_environment_name(self.credential_env, "backend.credential_env")
        if self.deployment is not None and (
            not isinstance(self.deployment, str) or not self.deployment.strip()
        ):
            raise ValidationError("backend.deployment must be a nonempty string or null")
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
        if not isinstance(self.seed_supported, bool):
            raise ValidationError("backend.seed_supported must be Boolean")
        timeout, retries, backoff = validate_http_controls(
            self.timeout_seconds,
            self.max_retries,
            self.retry_backoff_seconds,
        )
        object.__setattr__(self, "endpoint_url", endpoint)
        object.__setattr__(self, "timeout_seconds", timeout)
        object.__setattr__(self, "max_retries", retries)
        object.__setattr__(self, "retry_backoff_seconds", backoff)


class AzureMLBackend:
    def __init__(self, config: AzureMLConfig, *, client: Any | None = None) -> None:
        httpx = import_httpx()
        self.config = config
        self._httpx = httpx
        self._owns_client = client is None
        self._client = (
            httpx.AsyncClient(timeout=config.timeout_seconds) if client is None else client
        )

    @property
    def name(self) -> str:
        return "azure_ml"

    def _headers(self) -> dict[str, str]:
        credential = os.environ.get(self.config.credential_env)
        if not credential:
            raise InferenceError(
                f"required Azure ML credential environment variable is unset: "
                f"{self.config.credential_env}"
            )
        headers = {
            "Authorization": f"Bearer {credential}",
            "Content-Type": "application/json",
        }
        if self.config.deployment is not None:
            headers["azureml-model-deployment"] = self.config.deployment
        return headers

    async def generate(
        self,
        request: InferenceRequest,
        config: GenerationConfig,
    ) -> InferenceOutput:
        payload = _build_chat_completion_payload(
            model=self.config.model,
            request=request,
            generation=config,
            max_tokens_field=self.config.max_tokens_field,
            send_temperature=self.config.send_temperature,
            seed_supported=self.config.seed_supported,
            provider="Azure ML",
            request_logprobs=self.config.request_logprobs,
            top_logprobs=self.config.top_logprobs,
        )
        parsed = await request_json(
            client=self._client,
            httpx_module=self._httpx,
            provider="Azure ML",
            url=self.config.endpoint_url,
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
