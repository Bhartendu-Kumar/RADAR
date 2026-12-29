"""Google access-token and Application Default Credential resolution."""

from __future__ import annotations

import asyncio
import os
import threading
from typing import Any

from radar.errors import InferenceError, ValidationError


class GoogleAuth:
    def __init__(
        self,
        *,
        access_token_env: str,
        project: str | None,
        credentials: Any | None = None,
        require_project: bool = True,
    ) -> None:
        self.access_token_env = access_token_env
        self._credential_lock = threading.Lock()
        self._credentials = credentials
        self.project = project
        if not os.environ.get(access_token_env) and credentials is None:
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
            if self.project is None:
                self.project = discovered_project
        if require_project and not self.project:
            raise ValidationError("Vertex AI requires backend.project or an ADC project")

    def adc_token(self) -> str:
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

    async def token(self) -> str:
        token = os.environ.get(self.access_token_env)
        if token:
            return token
        return await asyncio.to_thread(self.adc_token)
