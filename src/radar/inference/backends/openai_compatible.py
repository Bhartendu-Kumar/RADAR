"""OpenAI-compatible chat-completions adapter with environment-only credentials."""

from __future__ import annotations

import os
from dataclasses import dataclass
from math import exp, isfinite
from typing import Any, Literal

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
class OpenAICompatibleConfig:
    """Connection settings that contain references to secrets, never secret values."""

    model: str
    provider: str = "openai_compatible"
    base_url: str = "https://api.openai.com/v1"
    api_key_env: str | None = "OPENAI_API_KEY"
    organization_env: str | None = None
    timeout_seconds: float = 60.0
    max_retries: int = 3
    retry_backoff_seconds: float = 1.0
    request_logprobs: bool = True
    top_logprobs: int = 5
    max_tokens_field: Literal["max_tokens", "max_completion_tokens"] = "max_tokens"
    logprob_format: Literal["openai", "legacy"] = "openai"
    seed_supported: bool = True
    send_temperature: bool = True

    def __post_init__(self) -> None:
        if not isinstance(self.model, str) or not self.model.strip():
            raise ValidationError("backend.model must be a nonempty string")
        if (
            not isinstance(self.provider, str)
            or not self.provider
            or any(
                character not in "abcdefghijklmnopqrstuvwxyz0123456789_"
                for character in self.provider
            )
        ):
            raise ValidationError("backend provider name is invalid")
        for value, name in (
            (self.api_key_env, "backend.api_key_env"),
            (self.organization_env, "backend.organization_env"),
        ):
            validate_environment_name(value, name)
        base_url = validate_base_url(self.base_url, "backend.base_url")
        timeout, retries, backoff = validate_http_controls(
            self.timeout_seconds,
            self.max_retries,
            self.retry_backoff_seconds,
        )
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
        if self.logprob_format not in {"openai", "legacy"}:
            raise ValidationError("backend.logprob_format must be openai or legacy")
        if not isinstance(self.seed_supported, bool):
            raise ValidationError("backend.seed_supported must be Boolean")
        if not isinstance(self.send_temperature, bool):
            raise ValidationError("backend.send_temperature must be Boolean")
        object.__setattr__(self, "base_url", base_url)
        object.__setattr__(self, "timeout_seconds", timeout)
        object.__setattr__(self, "max_retries", retries)
        object.__setattr__(self, "retry_backoff_seconds", backoff)


def _token_statistics(
    content: list[Any],
) -> tuple[tuple[float, ...], tuple[float, ...], tuple[float, ...]]:
    logprobs: list[float] = []
    entropy_lower_bounds: list[float] = []
    margins: list[float] = []
    margins_available = True
    for token_index, item in enumerate(content):
        if not isinstance(item, dict):
            raise InferenceError(f"logprobs.content[{token_index}] must be an object")
        value = item.get("logprob")
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise InferenceError(f"logprobs.content[{token_index}].logprob must be numeric")
        logprob = float(value)
        if not isfinite(logprob) or logprob > 1e-8:
            raise InferenceError("backend returned an invalid generated-token log probability")
        top = item.get("top_logprobs")
        if not isinstance(top, list) or not top:
            raise InferenceError("backend did not return requested top-token log probabilities")
        probabilities: list[float] = []
        entropy = 0.0
        for candidate in top:
            if not isinstance(candidate, dict):
                raise InferenceError("top_logprobs entries must be objects")
            candidate_value = candidate.get("logprob")
            if (
                isinstance(candidate_value, bool)
                or not isinstance(candidate_value, (int, float))
                or not isfinite(float(candidate_value))
                or float(candidate_value) > 1e-8
            ):
                raise InferenceError("backend returned an invalid top-token log probability")
            candidate_logprob = float(candidate_value)
            probability = exp(candidate_logprob)
            probabilities.append(probability)
            entropy -= probability * candidate_logprob
        if sum(probabilities) > 1.0 + 1e-6:
            raise InferenceError("backend returned inconsistent top-token log probabilities")
        probabilities.sort(reverse=True)
        if len(probabilities) >= 2:
            margins.append(probabilities[0] - probabilities[1])
        else:
            margins_available = False
        logprobs.append(logprob)
        entropy_lower_bounds.append(entropy)
    return (
        tuple(logprobs),
        tuple(entropy_lower_bounds),
        tuple(margins) if margins_available else (),
    )


def _parse_chat_completion(payload: Any, *, require_logprobs: bool) -> InferenceOutput:
    if not isinstance(payload, dict):
        raise InferenceError("chat-completions response must be a JSON object")
    choices = payload.get("choices")
    if not isinstance(choices, list) or len(choices) != 1 or not isinstance(choices[0], dict):
        raise InferenceError("chat-completions response must contain exactly one choice")
    choice = choices[0]
    message = choice.get("message")
    if not isinstance(message, dict) or not isinstance(message.get("content"), str):
        raise InferenceError("chat-completions choice is missing string message content")
    if not require_logprobs:
        return InferenceOutput(text=message["content"])
    logprobs = choice.get("logprobs")
    if not isinstance(logprobs, dict):
        raise InferenceError("backend did not return requested generated-token log probabilities")
    content = logprobs.get("content")
    if not isinstance(content, list):
        raise InferenceError("backend did not return requested generated-token log probabilities")
    token_logprobs, entropies, margins = _token_statistics(content)
    if not token_logprobs:
        raise InferenceError("backend returned no generated-token log probabilities")
    return InferenceOutput(
        text=message["content"],
        token_logprobs=token_logprobs,
        token_entropy_lower_bounds=entropies,
        token_probability_margins=margins,
    )


def _legacy_token_statistics(
    payload: dict[str, Any],
) -> tuple[tuple[float, ...], tuple[float, ...], tuple[float, ...]]:
    selected = payload.get("token_logprobs")
    alternatives = payload.get("top_logprobs")
    if (
        not isinstance(selected, list)
        or not selected
        or not isinstance(alternatives, list)
        or len(selected) != len(alternatives)
    ):
        raise InferenceError("backend returned invalid legacy token log probabilities")
    content: list[dict[str, Any]] = []
    for token_index, (selected_value, top) in enumerate(zip(selected, alternatives, strict=True)):
        if (
            isinstance(selected_value, bool)
            or not isinstance(selected_value, (int, float))
            or not isinstance(top, dict)
        ):
            raise InferenceError(f"legacy token log probability {token_index} is invalid")
        content.append(
            {
                "logprob": selected_value,
                "top_logprobs": [{"logprob": candidate_value} for candidate_value in top.values()],
            }
        )
    return _token_statistics(content)


def _parse_compatible_chat_completion(
    payload: Any,
    *,
    require_logprobs: bool,
    logprob_format: Literal["openai", "legacy"],
) -> InferenceOutput:
    if logprob_format == "openai" or not require_logprobs:
        return _parse_chat_completion(payload, require_logprobs=require_logprobs)
    if not isinstance(payload, dict):
        raise InferenceError("chat-completions response must be a JSON object")
    choices = payload.get("choices")
    if not isinstance(choices, list) or len(choices) != 1 or not isinstance(choices[0], dict):
        raise InferenceError("chat-completions response must contain exactly one choice")
    message = choices[0].get("message")
    if not isinstance(message, dict) or not isinstance(message.get("content"), str):
        raise InferenceError("chat-completions choice is missing string message content")
    logprobs = choices[0].get("logprobs")
    if not isinstance(logprobs, dict):
        raise InferenceError("backend did not return requested generated-token log probabilities")
    token_logprobs, entropies, margins = _legacy_token_statistics(logprobs)
    return InferenceOutput(
        text=message["content"],
        token_logprobs=token_logprobs,
        token_entropy_lower_bounds=entropies,
        token_probability_margins=margins,
    )


class OpenAICompatibleBackend:
    """Collect from a chat-completions endpoint without a provider SDK."""

    def __init__(
        self,
        config: OpenAICompatibleConfig,
        *,
        client: Any | None = None,
    ) -> None:
        httpx = import_httpx()
        self.config = config
        self._httpx = httpx
        self._owns_client = client is None
        self._client = (
            httpx.AsyncClient(timeout=config.timeout_seconds) if client is None else client
        )

    @property
    def name(self) -> str:
        return "openai_compatible"

    def _headers(self) -> dict[str, str]:
        headers = {"Content-Type": "application/json"}
        if self.config.api_key_env is not None:
            api_key = os.environ.get(self.config.api_key_env)
            if not api_key:
                raise InferenceError(
                    f"required API key environment variable is unset: {self.config.api_key_env}"
                )
            headers["Authorization"] = f"Bearer {api_key}"
        if self.config.organization_env is not None:
            organization = os.environ.get(self.config.organization_env)
            if not organization:
                raise InferenceError(
                    f"required organization environment variable is unset: "
                    f"{self.config.organization_env}"
                )
            headers["OpenAI-Organization"] = organization
        return headers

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
            "model": self.config.model,
            "messages": messages,
            self.config.max_tokens_field: config.max_new_tokens,
        }
        if self.config.send_temperature:
            payload["temperature"] = config.temperature
        if config.top_p < 1.0:
            payload["top_p"] = config.top_p
        if config.seed is not None:
            if not self.config.seed_supported:
                raise InferenceError(f"{self.config.provider} does not support deterministic seeds")
            payload["seed"] = config.seed
        if config.stop:
            payload["stop"] = list(config.stop)
        if self.config.request_logprobs:
            if self.config.logprob_format == "legacy":
                payload["logprobs"] = self.config.top_logprobs
            else:
                payload["logprobs"] = True
                payload["top_logprobs"] = self.config.top_logprobs

        headers = self._headers()
        parsed = await request_json(
            client=self._client,
            httpx_module=self._httpx,
            provider="OpenAI-compatible",
            url=f"{self.config.base_url}/chat/completions",
            headers=headers,
            payload=payload,
            max_retries=self.config.max_retries,
            retry_backoff_seconds=self.config.retry_backoff_seconds,
        )
        return _parse_compatible_chat_completion(
            parsed,
            require_logprobs=self.config.request_logprobs,
            logprob_format=self.config.logprob_format,
        )

    async def close(self) -> None:
        if self._owns_client:
            await self._client.aclose()
