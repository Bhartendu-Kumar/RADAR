"""OpenAI-compatible chat-completions adapter with environment-only credentials."""

from __future__ import annotations

import asyncio
import json
import os
import re
from dataclasses import dataclass
from math import exp, isfinite
from typing import Any
from urllib.parse import urlparse

from radar.errors import InferenceError, ValidationError
from radar.inference.types import GenerationConfig, InferenceOutput, InferenceRequest

_MAX_RESPONSE_BYTES = 16 * 1024 * 1024
_MAX_RETRY_DELAY_SECONDS = 60.0
_LOCAL_HOSTS = {"localhost", "127.0.0.1", "::1"}
_ENVIRONMENT_NAME = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")


@dataclass(frozen=True, slots=True)
class OpenAICompatibleConfig:
    """Connection settings that contain references to secrets, never secret values."""

    model: str
    base_url: str = "https://api.openai.com/v1"
    api_key_env: str | None = "OPENAI_API_KEY"
    organization_env: str | None = None
    timeout_seconds: float = 60.0
    max_retries: int = 3
    retry_backoff_seconds: float = 1.0
    request_logprobs: bool = True
    top_logprobs: int = 5

    def __post_init__(self) -> None:
        if not isinstance(self.model, str) or not self.model.strip():
            raise ValidationError("backend.model must be a nonempty string")
        if not isinstance(self.base_url, str) or not self.base_url.strip():
            raise ValidationError("backend.base_url must be a nonempty URL")
        parsed = urlparse(self.base_url)
        if (
            parsed.scheme not in {"http", "https"}
            or not parsed.hostname
            or parsed.username is not None
            or parsed.password is not None
            or parsed.query
            or parsed.fragment
        ):
            raise ValidationError("backend.base_url must be a plain HTTP(S) origin or path")
        if parsed.scheme != "https" and parsed.hostname not in _LOCAL_HOSTS:
            raise ValidationError("non-local OpenAI-compatible endpoints must use HTTPS")
        for value, name in (
            (self.api_key_env, "backend.api_key_env"),
            (self.organization_env, "backend.organization_env"),
        ):
            if value is not None and (
                not isinstance(value, str) or _ENVIRONMENT_NAME.fullmatch(value) is None
            ):
                raise ValidationError(f"{name} must be an environment variable name or null")
        if (
            isinstance(self.timeout_seconds, bool)
            or not isinstance(self.timeout_seconds, (int, float))
            or not isfinite(float(self.timeout_seconds))
            or not 0.1 <= float(self.timeout_seconds) <= 3600.0
        ):
            raise ValidationError("backend.timeout_seconds must lie in [0.1, 3600]")
        if (
            isinstance(self.max_retries, bool)
            or not isinstance(self.max_retries, int)
            or not 0 <= self.max_retries <= 10
        ):
            raise ValidationError("backend.max_retries must lie between 0 and 10")
        if (
            isinstance(self.retry_backoff_seconds, bool)
            or not isinstance(self.retry_backoff_seconds, (int, float))
            or not isfinite(float(self.retry_backoff_seconds))
            or not 0.0 <= float(self.retry_backoff_seconds) <= 60.0
        ):
            raise ValidationError("backend.retry_backoff_seconds must lie in [0, 60]")
        if not isinstance(self.request_logprobs, bool):
            raise ValidationError("backend.request_logprobs must be Boolean")
        if (
            isinstance(self.top_logprobs, bool)
            or not isinstance(self.top_logprobs, int)
            or not 1 <= self.top_logprobs <= 20
        ):
            raise ValidationError("backend.top_logprobs must lie between 1 and 20")
        object.__setattr__(self, "base_url", self.base_url.rstrip("/"))
        object.__setattr__(self, "timeout_seconds", float(self.timeout_seconds))
        object.__setattr__(
            self,
            "retry_backoff_seconds",
            float(self.retry_backoff_seconds),
        )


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


async def _read_limited_response(response: Any) -> bytes:
    content_length = response.headers.get("content-length")
    if content_length is not None:
        try:
            declared_size = int(content_length)
        except ValueError:
            declared_size = -1
        if declared_size > _MAX_RESPONSE_BYTES:
            raise InferenceError("OpenAI-compatible response exceeds the 16 MiB limit")
    chunks: list[bytes] = []
    received = 0
    async for chunk in response.aiter_bytes():
        received += len(chunk)
        if received > _MAX_RESPONSE_BYTES:
            raise InferenceError("OpenAI-compatible response exceeds the 16 MiB limit")
        chunks.append(chunk)
    return b"".join(chunks)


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
    if not isinstance(logprobs, dict) or not isinstance(logprobs.get("content"), list):
        raise InferenceError("backend did not return requested generated-token log probabilities")
    token_logprobs, entropies, margins = _token_statistics(logprobs["content"])
    if not token_logprobs:
        raise InferenceError("backend returned no generated-token log probabilities")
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
        try:
            import httpx
        except ImportError as exc:
            raise InferenceError(
                "OpenAI-compatible inference requires 'radar-calibration[openai-compatible]'"
            ) from exc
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
            "max_tokens": config.max_new_tokens,
            "temperature": config.temperature,
            "top_p": config.top_p,
            "n": 1,
        }
        if config.seed is not None:
            payload["seed"] = config.seed
        if config.stop:
            payload["stop"] = list(config.stop)
        if self.config.request_logprobs:
            payload["logprobs"] = True
            payload["top_logprobs"] = self.config.top_logprobs

        headers = self._headers()
        for attempt in range(self.config.max_retries + 1):
            retryable = False
            try:
                async with self._client.stream(
                    "POST",
                    f"{self.config.base_url}/chat/completions",
                    headers=headers,
                    json=payload,
                ) as response:
                    retryable = response.status_code == 429 or 500 <= response.status_code < 600
                    if retryable and attempt < self.config.max_retries:
                        pass
                    elif not 200 <= response.status_code < 300:
                        raise InferenceError(
                            f"OpenAI-compatible endpoint returned HTTP {response.status_code}"
                        )
                    else:
                        body = await _read_limited_response(response)
            except (self._httpx.TimeoutException, self._httpx.TransportError) as exc:
                if attempt >= self.config.max_retries:
                    raise InferenceError("OpenAI-compatible request failed after retries") from exc
                await asyncio.sleep(
                    min(
                        self.config.retry_backoff_seconds * (2**attempt),
                        _MAX_RETRY_DELAY_SECONDS,
                    )
                )
                continue
            if retryable and attempt < self.config.max_retries:
                await asyncio.sleep(
                    min(
                        self.config.retry_backoff_seconds * (2**attempt),
                        _MAX_RETRY_DELAY_SECONDS,
                    )
                )
                continue
            try:
                parsed = json.loads(body)
            except (UnicodeDecodeError, json.JSONDecodeError) as exc:
                raise InferenceError("OpenAI-compatible endpoint returned invalid JSON") from exc
            return _parse_chat_completion(
                parsed,
                require_logprobs=self.config.request_logprobs,
            )
        raise InferenceError("OpenAI-compatible request exhausted its retry budget")

    async def close(self) -> None:
        if self._owns_client:
            await self._client.aclose()
