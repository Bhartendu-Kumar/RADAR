"""Shared bounded HTTP transport for built-in inference adapters."""

from __future__ import annotations

import asyncio
import json
import re
from math import isfinite
from typing import Any
from urllib.parse import urlparse

from radar.errors import InferenceError, ValidationError

MAX_RESPONSE_BYTES = 16 * 1024 * 1024
MAX_RETRY_DELAY_SECONDS = 60.0
LOCAL_HOSTS = {"localhost", "127.0.0.1", "::1"}
ENVIRONMENT_NAME = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")


def validate_environment_name(value: object, name: str) -> str | None:
    if value is None:
        return None
    if not isinstance(value, str) or ENVIRONMENT_NAME.fullmatch(value) is None:
        raise ValidationError(f"{name} must be an environment variable name or null")
    return value


def validate_base_url(
    value: object,
    name: str,
    *,
    allow_local_http: bool = True,
    allow_insecure_http: bool = False,
) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValidationError(f"{name} must be a nonempty URL")
    parsed = urlparse(value)
    if (
        parsed.scheme not in {"http", "https"}
        or not parsed.hostname
        or parsed.username is not None
        or parsed.password is not None
        or parsed.query
        or parsed.fragment
    ):
        raise ValidationError(f"{name} must be a plain HTTP(S) origin or path")
    local_http = allow_local_http and parsed.hostname in LOCAL_HOSTS
    if parsed.scheme != "https" and not local_http and not allow_insecure_http:
        raise ValidationError(f"{name} must use HTTPS for non-local endpoints")
    return value.rstrip("/")


def validate_http_controls(
    timeout_seconds: object,
    max_retries: object,
    retry_backoff_seconds: object,
    *,
    prefix: str = "backend",
) -> tuple[float, int, float]:
    if (
        isinstance(timeout_seconds, bool)
        or not isinstance(timeout_seconds, (int, float))
        or not isfinite(float(timeout_seconds))
        or not 0.1 <= float(timeout_seconds) <= 3600.0
    ):
        raise ValidationError(f"{prefix}.timeout_seconds must lie in [0.1, 3600]")
    if (
        isinstance(max_retries, bool)
        or not isinstance(max_retries, int)
        or not 0 <= max_retries <= 10
    ):
        raise ValidationError(f"{prefix}.max_retries must lie between 0 and 10")
    if (
        isinstance(retry_backoff_seconds, bool)
        or not isinstance(retry_backoff_seconds, (int, float))
        or not isfinite(float(retry_backoff_seconds))
        or not 0.0 <= float(retry_backoff_seconds) <= 60.0
    ):
        raise ValidationError(f"{prefix}.retry_backoff_seconds must lie in [0, 60]")
    return float(timeout_seconds), max_retries, float(retry_backoff_seconds)


def import_httpx() -> Any:
    try:
        import httpx
    except ImportError as exc:
        raise InferenceError(
            "HTTP inference requires 'radar-calibration[openai-compatible]' "
            "or 'radar-calibration[providers]'"
        ) from exc
    return httpx


async def _read_limited_response(response: Any, *, provider: str) -> bytes:
    content_length = response.headers.get("content-length")
    if content_length is not None:
        try:
            declared_size = int(content_length)
        except ValueError:
            declared_size = -1
        if declared_size > MAX_RESPONSE_BYTES:
            raise InferenceError(f"{provider} response exceeds the 16 MiB limit")
    chunks: list[bytes] = []
    received = 0
    async for chunk in response.aiter_bytes():
        received += len(chunk)
        if received > MAX_RESPONSE_BYTES:
            raise InferenceError(f"{provider} response exceeds the 16 MiB limit")
        chunks.append(chunk)
    return b"".join(chunks)


async def request_json(
    *,
    client: Any,
    httpx_module: Any,
    provider: str,
    url: str,
    headers: dict[str, str],
    payload: dict[str, Any],
    max_retries: int,
    retry_backoff_seconds: float,
) -> Any:
    """POST JSON with bounded retries, response streaming, and safe errors."""

    for attempt in range(max_retries + 1):
        should_retry = False
        try:
            async with client.stream(
                "POST",
                url,
                headers=headers,
                json=payload,
            ) as response:
                should_retry = (
                    response.status_code == 429 or 500 <= response.status_code < 600
                ) and attempt < max_retries
                if not should_retry:
                    if not 200 <= response.status_code < 300:
                        raise InferenceError(
                            f"{provider} endpoint returned HTTP {response.status_code}"
                        )
                    body = await _read_limited_response(response, provider=provider)
        except (httpx_module.TimeoutException, httpx_module.TransportError) as exc:
            if attempt >= max_retries:
                raise InferenceError(f"{provider} request failed after retries") from exc
            should_retry = True
        if should_retry:
            await asyncio.sleep(
                min(
                    retry_backoff_seconds * (2**attempt),
                    MAX_RETRY_DELAY_SECONDS,
                )
            )
            continue
        try:
            return json.loads(body)
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise InferenceError(f"{provider} endpoint returned invalid JSON") from exc
    raise InferenceError(f"{provider} request exhausted its retry budget")
