"""Google Gemini Developer API and Vertex AI adapters."""

from __future__ import annotations

import asyncio
import os
import threading
from dataclasses import dataclass
from math import exp, isfinite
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
from radar.inference.types import GenerationConfig, InferenceOutput, InferenceRequest


@dataclass(frozen=True, slots=True)
class GoogleConfig:
    model: str
    provider: Literal["gemini", "vertex_ai"] = "gemini"
    project: str | None = None
    location: str = "us-central1"
    base_url: str = "https://generativelanguage.googleapis.com/v1beta"
    vertex_endpoint: str | None = None
    api_key_env: str = "GEMINI_API_KEY"
    access_token_env: str = "GOOGLE_OAUTH_ACCESS_TOKEN"  # noqa: S105
    timeout_seconds: float = 60.0
    max_retries: int = 3
    retry_backoff_seconds: float = 1.0
    request_logprobs: bool = True
    top_logprobs: int = 5

    def __post_init__(self) -> None:
        if not isinstance(self.model, str) or not self.model.strip():
            raise ValidationError("backend.model must be a nonempty string")
        if self.provider not in {"gemini", "vertex_ai"}:
            raise ValidationError("Google provider must be gemini or vertex_ai")
        if self.project is not None and (
            not isinstance(self.project, str) or not self.project.strip()
        ):
            raise ValidationError("backend.project must be a nonempty string or null")
        if not isinstance(self.location, str) or not self.location.strip():
            raise ValidationError("backend.location must be nonempty")
        validate_environment_name(self.api_key_env, "backend.api_key_env")
        validate_environment_name(self.access_token_env, "backend.access_token_env")
        if not isinstance(self.request_logprobs, bool):
            raise ValidationError("backend.request_logprobs must be Boolean")
        if (
            isinstance(self.top_logprobs, bool)
            or not isinstance(self.top_logprobs, int)
            or not 1 <= self.top_logprobs <= 20
        ):
            raise ValidationError("backend.top_logprobs must lie between 1 and 20")
        base_url = validate_base_url(self.base_url, "backend.base_url")
        vertex_endpoint = (
            None
            if self.vertex_endpoint is None
            else validate_base_url(
                self.vertex_endpoint,
                "backend.vertex_endpoint",
                allow_local_http=False,
            )
        )
        timeout, retries, backoff = validate_http_controls(
            self.timeout_seconds,
            self.max_retries,
            self.retry_backoff_seconds,
        )
        object.__setattr__(self, "base_url", base_url)
        object.__setattr__(self, "vertex_endpoint", vertex_endpoint)
        object.__setattr__(self, "timeout_seconds", timeout)
        object.__setattr__(self, "max_retries", retries)
        object.__setattr__(self, "retry_backoff_seconds", backoff)


def _google_token_statistics(
    result: dict[str, Any],
) -> tuple[tuple[float, ...], tuple[float, ...], tuple[float, ...]]:
    chosen = result.get("chosenCandidates")
    top = result.get("topCandidates")
    if not isinstance(chosen, list) or not chosen:
        raise InferenceError("Google response is missing chosen-token log probabilities")
    if not isinstance(top, list) or len(top) != len(chosen):
        raise InferenceError("Google response has misaligned top-token log probabilities")
    logprobs: list[float] = []
    entropies: list[float] = []
    margins: list[float] = []
    margins_available = True
    for selected, alternatives in zip(chosen, top, strict=True):
        if not isinstance(selected, dict):
            raise InferenceError("Google chosen-token entry is invalid")
        selected_value = selected.get("logProbability")
        if (
            isinstance(selected_value, bool)
            or not isinstance(selected_value, (int, float))
            or not isfinite(float(selected_value))
            or float(selected_value) > 1e-8
        ):
            raise InferenceError("Google returned an invalid chosen-token log probability")
        if not isinstance(alternatives, dict) or not isinstance(
            alternatives.get("candidates"), list
        ):
            raise InferenceError("Google top-token entry is invalid")
        probabilities: list[float] = []
        entropy = 0.0
        for candidate in alternatives["candidates"]:
            if not isinstance(candidate, dict):
                raise InferenceError("Google top-token candidate is invalid")
            value = candidate.get("logProbability")
            if (
                isinstance(value, bool)
                or not isinstance(value, (int, float))
                or not isfinite(float(value))
                or float(value) > 1e-8
            ):
                raise InferenceError("Google returned an invalid top-token log probability")
            candidate_logprob = float(value)
            probability = exp(candidate_logprob)
            probabilities.append(probability)
            entropy -= probability * candidate_logprob
        if not probabilities or sum(probabilities) > 1.0 + 1e-6:
            raise InferenceError("Google returned inconsistent top-token log probabilities")
        probabilities.sort(reverse=True)
        if len(probabilities) >= 2:
            margins.append(probabilities[0] - probabilities[1])
        else:
            margins_available = False
        logprobs.append(float(selected_value))
        entropies.append(entropy)
    return (
        tuple(logprobs),
        tuple(entropies),
        tuple(margins) if margins_available else (),
    )


def _parse_google_response(payload: Any, *, require_logprobs: bool) -> InferenceOutput:
    if not isinstance(payload, dict) or not isinstance(payload.get("candidates"), list):
        raise InferenceError("Google response is missing candidates")
    candidates = payload["candidates"]
    if len(candidates) != 1 or not isinstance(candidates[0], dict):
        raise InferenceError("Google response must contain exactly one candidate")
    candidate = candidates[0]
    content = candidate.get("content")
    if not isinstance(content, dict) or not isinstance(content.get("parts"), list):
        raise InferenceError("Google response candidate is missing content")
    text = "".join(
        part["text"]
        for part in content["parts"]
        if isinstance(part, dict) and isinstance(part.get("text"), str)
    )
    if not text:
        raise InferenceError("Google response contains no text")
    if not require_logprobs:
        return InferenceOutput(text=text)
    result = candidate.get("logprobsResult")
    if not isinstance(result, dict):
        raise InferenceError("Google response is missing requested token log probabilities")
    logprobs, entropies, margins = _google_token_statistics(result)
    return InferenceOutput(
        text=text,
        token_logprobs=logprobs,
        token_entropy_lower_bounds=entropies,
        token_probability_margins=margins,
    )


class GoogleBackend:
    def __init__(
        self,
        config: GoogleConfig,
        *,
        client: Any | None = None,
        credentials: Any | None = None,
    ) -> None:
        self.config = config
        self._credential_lock = threading.Lock()
        self._credentials = credentials
        self._project = config.project
        if (
            config.provider == "vertex_ai"
            and not os.environ.get(config.access_token_env)
            and credentials is None
        ):
            try:
                import google.auth
                from google.auth.exceptions import GoogleAuthError
            except ImportError as exc:
                raise InferenceError(
                    "Vertex AI requires 'radar-calibration[google]' or "
                    "'radar-calibration[providers]'"
                ) from exc
            try:
                self._credentials, discovered_project = google.auth.default(
                    scopes=["https://www.googleapis.com/auth/cloud-platform"]
                )
            except GoogleAuthError as exc:
                raise InferenceError("Vertex AI credential discovery failed") from exc
            if self._project is None:
                self._project = discovered_project
        if config.provider == "vertex_ai" and not self._project:
            raise ValidationError("Vertex AI requires backend.project or an ADC project")
        httpx = import_httpx()
        self._httpx = httpx
        self._owns_client = client is None
        self._client = (
            httpx.AsyncClient(timeout=config.timeout_seconds) if client is None else client
        )

    @property
    def name(self) -> str:
        return self.config.provider

    def _adc_token(self) -> str:
        if self._credentials is None:
            raise InferenceError("Vertex AI credentials are unavailable")
        with self._credential_lock:
            if not self._credentials.valid or not self._credentials.token:
                try:
                    from google.auth.exceptions import GoogleAuthError
                    from google.auth.transport.requests import Request
                except ImportError as exc:
                    raise InferenceError(
                        "Vertex AI requires 'radar-calibration[google]' or "
                        "'radar-calibration[providers]'"
                    ) from exc
                try:
                    self._credentials.refresh(Request())
                except GoogleAuthError as exc:
                    raise InferenceError("Vertex AI credential refresh failed") from exc
            token = self._credentials.token
        if not isinstance(token, str) or not token:
            raise InferenceError("Vertex AI credentials did not produce an access token")
        return token

    async def _request_target(self) -> tuple[str, dict[str, str]]:
        model = quote(self.config.model, safe="")
        if self.config.provider == "gemini":
            api_key = os.environ.get(self.config.api_key_env)
            if not api_key:
                raise InferenceError(
                    f"required API key environment variable is unset: {self.config.api_key_env}"
                )
            return (
                f"{self.config.base_url}/models/{model}:generateContent",
                {"Content-Type": "application/json", "x-goog-api-key": api_key},
            )
        token = os.environ.get(self.config.access_token_env)
        if not token:
            token = await asyncio.to_thread(self._adc_token)
        project = quote(str(self._project), safe="")
        location = quote(self.config.location, safe="")
        endpoint = self.config.vertex_endpoint
        if endpoint is None:
            endpoint = (
                "https://aiplatform.googleapis.com"
                if self.config.location == "global"
                else f"https://{location}-aiplatform.googleapis.com"
            )
        return (
            f"{endpoint}/v1/projects/{project}/"
            f"locations/{location}/publishers/google/models/{model}:generateContent",
            {"Content-Type": "application/json", "Authorization": f"Bearer {token}"},
        )

    async def generate(
        self,
        request: InferenceRequest,
        config: GenerationConfig,
    ) -> InferenceOutput:
        generation: dict[str, Any] = {
            "maxOutputTokens": config.max_new_tokens,
            "temperature": config.temperature,
            "topP": config.top_p,
            "candidateCount": 1,
        }
        if config.seed is not None:
            generation["seed"] = config.seed
        if config.stop:
            generation["stopSequences"] = list(config.stop)
        if self.config.request_logprobs:
            generation["responseLogprobs"] = True
            generation["logprobs"] = self.config.top_logprobs
        payload: dict[str, Any] = {
            "contents": [{"role": "user", "parts": [{"text": request.prompt}]}],
            "generationConfig": generation,
        }
        if request.system_prompt is not None:
            payload["systemInstruction"] = {"parts": [{"text": request.system_prompt}]}
        url, headers = await self._request_target()
        parsed = await request_json(
            client=self._client,
            httpx_module=self._httpx,
            provider="Google",
            url=url,
            headers=headers,
            payload=payload,
            max_retries=self.config.max_retries,
            retry_backoff_seconds=self.config.retry_backoff_seconds,
        )
        return _parse_google_response(
            parsed,
            require_logprobs=self.config.request_logprobs,
        )

    async def close(self) -> None:
        if self._owns_client:
            await self._client.aclose()
