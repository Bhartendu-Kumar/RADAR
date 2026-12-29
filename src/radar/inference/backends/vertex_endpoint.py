"""Vertex custom endpoint adapter for OpenAI-shaped vLLM containers."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Literal
from urllib.parse import quote

from radar.errors import ValidationError
from radar.inference.backends._google_auth import GoogleAuth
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
class VertexEndpointConfig:
    model: str
    project: str | None = None
    location: str = "us-central1"
    endpoint_id: str | None = None
    mode: Literal["raw_predict", "invoke"] = "raw_predict"
    endpoint_url: str | None = None
    access_token_env: str = "GOOGLE_OAUTH_ACCESS_TOKEN"  # noqa: S105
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
        if self.project is not None and (
            not isinstance(self.project, str) or not self.project.strip()
        ):
            raise ValidationError("backend.project must be a nonempty string or null")
        if not isinstance(self.location, str) or not self.location.strip():
            raise ValidationError("backend.location must be nonempty")
        if self.endpoint_id is not None and (
            not isinstance(self.endpoint_id, str) or not self.endpoint_id.strip()
        ):
            raise ValidationError("backend.endpoint_id must be a nonempty string or null")
        if self.mode not in {"raw_predict", "invoke"}:
            raise ValidationError("backend.mode must be raw_predict or invoke")
        if self.mode == "raw_predict" and self.endpoint_url is None and not self.endpoint_id:
            raise ValidationError(
                "Vertex raw_predict requires backend.endpoint_id or backend.endpoint_url"
            )
        if self.mode == "invoke" and self.endpoint_url is None:
            raise ValidationError("Vertex invoke requires backend.endpoint_url")
        endpoint_url = (
            None
            if self.endpoint_url is None
            else validate_base_url(
                self.endpoint_url,
                "backend.endpoint_url",
                allow_local_http=False,
            )
        )
        validate_environment_name(self.access_token_env, "backend.access_token_env")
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
        object.__setattr__(self, "endpoint_url", endpoint_url)
        object.__setattr__(self, "timeout_seconds", timeout)
        object.__setattr__(self, "max_retries", retries)
        object.__setattr__(self, "retry_backoff_seconds", backoff)


class VertexEndpointBackend:
    def __init__(
        self,
        config: VertexEndpointConfig,
        *,
        client: Any | None = None,
        credentials: Any | None = None,
    ) -> None:
        self.config = config
        self._auth = GoogleAuth(
            access_token_env=config.access_token_env,
            project=config.project,
            credentials=credentials,
            require_project=config.endpoint_url is None,
        )
        httpx = import_httpx()
        self._httpx = httpx
        self._owns_client = client is None
        self._client = (
            httpx.AsyncClient(timeout=config.timeout_seconds) if client is None else client
        )

    @property
    def name(self) -> str:
        return "vertex_endpoint"

    def _url(self) -> str:
        if self.config.endpoint_url is not None:
            return (
                f"{self.config.endpoint_url}/chat/completions"
                if self.config.mode == "invoke"
                else self.config.endpoint_url
            )
        project = quote(str(self._auth.project), safe="")
        location = quote(self.config.location, safe="")
        endpoint_id = quote(str(self.config.endpoint_id), safe="")
        host = (
            "https://aiplatform.googleapis.com"
            if self.config.location == "global"
            else f"https://{location}-aiplatform.googleapis.com"
        )
        return (
            f"{host}/v1/projects/{project}/locations/{location}/endpoints/{endpoint_id}:rawPredict"
        )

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
            provider="Vertex endpoint",
            request_logprobs=self.config.request_logprobs,
            top_logprobs=self.config.top_logprobs,
        )
        token = await self._auth.token()
        parsed = await request_json(
            client=self._client,
            httpx_module=self._httpx,
            provider="Vertex endpoint",
            url=self._url(),
            headers={
                "Authorization": f"Bearer {token}",
                "Content-Type": "application/json",
            },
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
