"""AWS SageMaker real-time endpoint adapter for OpenAI-shaped containers."""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any, Literal

from radar.errors import InferenceError, ValidationError
from radar.inference.backends._async import ThreadedCallManager
from radar.inference.backends._http import MAX_RESPONSE_BYTES
from radar.inference.backends.openai_compatible import (
    _build_chat_completion_payload,
    _parse_chat_completion,
)
from radar.inference.types import GenerationConfig, InferenceOutput, InferenceRequest


@dataclass(frozen=True, slots=True)
class SageMakerConfig:
    endpoint_name: str
    model: str
    region: str | None = None
    profile: str | None = None
    target_model: str | None = None
    inference_component: str | None = None
    request_logprobs: bool = False
    top_logprobs: int = 5
    max_tokens_field: Literal["max_tokens", "max_completion_tokens"] = "max_tokens"
    send_temperature: bool = True
    seed_supported: bool = True

    def __post_init__(self) -> None:
        for value, name in (
            (self.endpoint_name, "backend.endpoint_name"),
            (self.model, "backend.model"),
        ):
            if not isinstance(value, str) or not value.strip():
                raise ValidationError(f"{name} must be a nonempty string")
        for optional_value, name in (
            (self.region, "backend.region"),
            (self.profile, "backend.profile"),
            (self.target_model, "backend.target_model"),
            (self.inference_component, "backend.inference_component"),
        ):
            if optional_value is not None and (
                not isinstance(optional_value, str) or not optional_value.strip()
            ):
                raise ValidationError(f"{name} must be a nonempty string or null")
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


def _parse_sagemaker_body(response: Any) -> Any:
    if not isinstance(response, dict):
        raise InferenceError("SageMaker response must be a mapping")
    body = response.get("Body")
    read = getattr(body, "read", None)
    if not callable(read):
        raise InferenceError("SageMaker response is missing a readable body")
    try:
        payload = read(MAX_RESPONSE_BYTES + 1)
    finally:
        close = getattr(body, "close", None)
        if callable(close):
            close()
    if not isinstance(payload, bytes):
        raise InferenceError("SageMaker response body must contain bytes")
    if len(payload) > MAX_RESPONSE_BYTES:
        raise InferenceError("SageMaker response exceeds the 16 MiB limit")
    try:
        return json.loads(payload)
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise InferenceError("SageMaker endpoint returned invalid JSON") from exc


class SageMakerBackend:
    def __init__(
        self,
        config: SageMakerConfig,
        *,
        client: Any | None = None,
        sdk_errors: tuple[type[Exception], ...] = (),
    ) -> None:
        self.config = config
        self._owns_client = client is None
        if client is None:
            try:
                import boto3
                from botocore.exceptions import BotoCoreError, ClientError
            except ImportError as exc:
                raise InferenceError(
                    "SageMaker requires 'radar-calibration[sagemaker]' or "
                    "'radar-calibration[providers]'"
                ) from exc
            session = boto3.Session(
                profile_name=config.profile,
                region_name=config.region,
            )
            client = session.client("sagemaker-runtime")
            sdk_errors = (BotoCoreError, ClientError)
        self._client = client
        self._sdk_errors = sdk_errors
        self._calls = ThreadedCallManager("SageMaker")

    @property
    def name(self) -> str:
        return "sagemaker"

    def _generate_sync(
        self,
        request: InferenceRequest,
        config: GenerationConfig,
    ) -> InferenceOutput:
        chat_payload = _build_chat_completion_payload(
            model=self.config.model,
            request=request,
            generation=config,
            max_tokens_field=self.config.max_tokens_field,
            send_temperature=self.config.send_temperature,
            seed_supported=self.config.seed_supported,
            provider="SageMaker",
            request_logprobs=self.config.request_logprobs,
            top_logprobs=self.config.top_logprobs,
        )
        call: dict[str, Any] = {
            "EndpointName": self.config.endpoint_name,
            "Body": json.dumps(chat_payload, separators=(",", ":")).encode(),
            "ContentType": "application/json",
            "Accept": "application/json",
        }
        if self.config.target_model is not None:
            call["TargetModel"] = self.config.target_model
        if self.config.inference_component is not None:
            call["InferenceComponentName"] = self.config.inference_component
        try:
            response = self._client.invoke_endpoint(**call)
            parsed = _parse_sagemaker_body(response)
        except self._sdk_errors as exc:
            raise InferenceError("SageMaker endpoint request failed") from exc
        return _parse_chat_completion(
            parsed,
            require_logprobs=self.config.request_logprobs,
        )

    async def generate(
        self,
        request: InferenceRequest,
        config: GenerationConfig,
    ) -> InferenceOutput:
        return await self._calls.run(self._generate_sync, request, config)

    async def close(self) -> None:
        try:
            await self._calls.close()
        finally:
            if self._owns_client:
                close = getattr(self._client, "close", None)
                if callable(close):
                    import asyncio

                    await asyncio.to_thread(close)
