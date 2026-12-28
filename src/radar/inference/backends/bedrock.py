"""Amazon Bedrock Converse adapter using the standard AWS credential chain."""

from __future__ import annotations

import asyncio
from dataclasses import dataclass
from typing import Any

from radar.errors import InferenceError, ValidationError
from radar.inference.types import GenerationConfig, InferenceOutput, InferenceRequest


@dataclass(frozen=True, slots=True)
class BedrockConfig:
    model: str
    region: str | None = None
    profile: str | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.model, str) or not self.model.strip():
            raise ValidationError("backend.model must be a nonempty model ID")
        for value, name in (
            (self.region, "backend.region"),
            (self.profile, "backend.profile"),
        ):
            if value is not None and (not isinstance(value, str) or not value.strip()):
                raise ValidationError(f"{name} must be a nonempty string or null")


def _parse_bedrock_response(payload: Any) -> InferenceOutput:
    if not isinstance(payload, dict):
        raise InferenceError("Bedrock response must be a mapping")
    output = payload.get("output")
    message = output.get("message") if isinstance(output, dict) else None
    content = message.get("content") if isinstance(message, dict) else None
    if not isinstance(content, list):
        raise InferenceError("Bedrock response is missing message content")
    text = "".join(
        block["text"]
        for block in content
        if isinstance(block, dict) and isinstance(block.get("text"), str)
    )
    if not text:
        raise InferenceError("Bedrock response contains no text")
    return InferenceOutput(text=text)


class BedrockBackend:
    def __init__(
        self,
        config: BedrockConfig,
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
                    "Bedrock requires 'radar-calibration[bedrock]' or "
                    "'radar-calibration[providers]'"
                ) from exc
            session = boto3.Session(
                profile_name=config.profile,
                region_name=config.region,
            )
            client = session.client("bedrock-runtime")
            sdk_errors = (BotoCoreError, ClientError)
        self._client = client
        self._sdk_errors = sdk_errors
        self._state_lock = asyncio.Lock()
        self._workers: set[asyncio.Task[InferenceOutput]] = set()
        self._closed = False

    @property
    def name(self) -> str:
        return "bedrock"

    def _generate_sync(
        self,
        request: InferenceRequest,
        config: GenerationConfig,
    ) -> InferenceOutput:
        if config.seed is not None:
            raise InferenceError("Bedrock Converse does not expose a portable generation seed")
        inference: dict[str, Any] = {
            "maxTokens": config.max_new_tokens,
            "temperature": config.temperature,
            "topP": config.top_p,
        }
        if config.stop:
            inference["stopSequences"] = list(config.stop)
        payload: dict[str, Any] = {
            "modelId": self.config.model,
            "messages": [{"role": "user", "content": [{"text": request.prompt}]}],
            "inferenceConfig": inference,
        }
        if request.system_prompt is not None:
            payload["system"] = [{"text": request.system_prompt}]
        try:
            response = self._client.converse(**payload)
        except self._sdk_errors as exc:
            raise InferenceError("Bedrock Converse request failed") from exc
        return _parse_bedrock_response(response)

    async def generate(
        self,
        request: InferenceRequest,
        config: GenerationConfig,
    ) -> InferenceOutput:
        async with self._state_lock:
            if self._closed:
                raise InferenceError("Bedrock backend is closed")
            worker = asyncio.create_task(asyncio.to_thread(self._generate_sync, request, config))
            self._workers.add(worker)
        try:
            return await asyncio.shield(worker)
        except asyncio.CancelledError as cancelled:
            try:
                await asyncio.shield(worker)
            except Exception as exc:
                raise cancelled from exc
            raise
        finally:
            async with self._state_lock:
                self._workers.discard(worker)

    async def close(self) -> None:
        async with self._state_lock:
            self._closed = True
            worker_errors: list[BaseException] = []
            if self._workers:
                results = await asyncio.gather(
                    *(asyncio.shield(worker) for worker in self._workers),
                    return_exceptions=True,
                )
                worker_errors = [result for result in results if isinstance(result, BaseException)]
            if self._owns_client:
                close = getattr(self._client, "close", None)
                if callable(close):
                    await asyncio.to_thread(close)
            if worker_errors:
                raise InferenceError(
                    "Bedrock worker failed during backend close"
                ) from worker_errors[0]
