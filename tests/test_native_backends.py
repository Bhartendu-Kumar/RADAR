from __future__ import annotations

import asyncio
import json
import sys
import threading
import types

import httpx
import pytest

from radar.errors import InferenceError, ValidationError
from radar.inference.backends import (
    AnthropicBackend,
    AnthropicConfig,
    AzureOpenAIBackend,
    AzureOpenAIConfig,
    BedrockBackend,
    BedrockConfig,
    GoogleBackend,
    GoogleConfig,
)
from radar.inference.backends.anthropic import _parse_anthropic_response
from radar.inference.backends.bedrock import _parse_bedrock_response
from radar.inference.backends.google import _parse_google_response
from radar.inference.types import GenerationConfig, InferenceRequest


def openai_payload() -> dict:
    return {
        "choices": [
            {
                "message": {"content": "azure answer"},
                "logprobs": {
                    "content": [
                        {
                            "logprob": -0.2,
                            "top_logprobs": [
                                {"logprob": -0.2},
                                {"logprob": -1.8},
                            ],
                        }
                    ]
                },
            }
        ]
    }


def google_payload() -> dict:
    return {
        "candidates": [
            {
                "content": {"parts": [{"text": "google answer"}]},
                "logprobsResult": {
                    "chosenCandidates": [{"logProbability": -0.2}],
                    "topCandidates": {
                        "invalid": "replaced below",
                    },
                },
            }
        ]
    }


def valid_google_payload() -> dict:
    payload = google_payload()
    payload["candidates"][0]["logprobsResult"]["topCandidates"] = [
        {
            "candidates": [
                {"logProbability": -0.2},
                {"logProbability": -1.8},
            ]
        }
    ]
    return payload


def test_azure_openai_backend_uses_native_endpoint(monkeypatch) -> None:
    monkeypatch.setenv("AZURE_TEST_KEY", "secret-value")

    async def handler(request: httpx.Request) -> httpx.Response:
        assert request.url == (
            "https://example.openai.azure.com/openai/deployments/"
            "deployment/chat/completions?api-version=2024-10-21"
        )
        assert request.headers["api-key"] == "secret-value"
        payload = json.loads(request.content)
        assert payload["seed"] == 4
        assert payload["top_logprobs"] == 3
        assert "n" not in payload
        assert "top_p" not in payload
        return httpx.Response(200, json=openai_payload())

    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    backend = AzureOpenAIBackend(
        AzureOpenAIConfig(
            deployment="deployment",
            endpoint="https://example.openai.azure.com",
            api_key_env="AZURE_TEST_KEY",
            top_logprobs=3,
        ),
        client=client,
    )
    output = asyncio.run(
        backend.generate(
            InferenceRequest("p", "question", system_prompt="system"),
            GenerationConfig(seed=4),
        )
    )
    assert output.text == "azure answer"
    assert output.token_logprobs == (-0.2,)
    assert "secret-value" not in repr(backend.config)
    asyncio.run(client.aclose())


def test_azure_openai_supports_bearer_and_score_only(monkeypatch) -> None:
    monkeypatch.delenv("MISSING_AZURE_KEY", raising=False)
    monkeypatch.setenv("AZURE_TEST_TOKEN", "runtime-token")

    async def handler(request: httpx.Request) -> httpx.Response:
        assert request.headers["Authorization"] == "Bearer runtime-token"
        payload = json.loads(request.content)
        assert payload["max_completion_tokens"] == 9
        assert payload["top_p"] == 0.8
        assert payload["stop"] == ["END"]
        assert "logprobs" not in payload
        assert "temperature" not in payload
        return httpx.Response(
            200,
            json={"choices": [{"message": {"content": '{"confidence":0.8}'}}]},
        )

    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    backend = AzureOpenAIBackend(
        AzureOpenAIConfig(
            deployment="deployment/name",
            endpoint="https://example.openai.azure.com",
            api_key_env="MISSING_AZURE_KEY",
            bearer_token_env="AZURE_TEST_TOKEN",  # noqa: S106
            request_logprobs=False,
            max_tokens_field="max_completion_tokens",
            send_temperature=False,
        ),
        client=client,
    )
    output = asyncio.run(
        backend.generate(
            InferenceRequest("p", "question"),
            GenerationConfig(max_new_tokens=9, top_p=0.8, stop=("END",)),
        )
    )
    assert output.text == '{"confidence":0.8}'
    asyncio.run(client.aclose())

    monkeypatch.delenv("AZURE_TEST_TOKEN")
    with pytest.raises(InferenceError, match="credential"):
        asyncio.run(
            backend.generate(
                InferenceRequest("p", "question"),
                GenerationConfig(),
            )
        )


def test_anthropic_backend_supports_text_only_signals(monkeypatch) -> None:
    monkeypatch.setenv("ANTHROPIC_TEST_KEY", "secret-value")

    async def handler(request: httpx.Request) -> httpx.Response:
        assert request.url == "https://api.anthropic.com/v1/messages"
        assert request.headers["x-api-key"] == "secret-value"
        payload = json.loads(request.content)
        assert payload["system"] == "system"
        return httpx.Response(
            200,
            json={
                "content": [
                    {"type": "text", "text": '{"confidence":'},
                    {"type": "text", "text": "0.7}"},
                ]
            },
        )

    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    backend = AnthropicBackend(
        AnthropicConfig(model="claude-test", api_key_env="ANTHROPIC_TEST_KEY"),
        client=client,
    )
    output = asyncio.run(
        backend.generate(
            InferenceRequest("p", "question", system_prompt="system"),
            GenerationConfig(),
        )
    )
    assert output.text == '{"confidence":0.7}'
    assert not output.token_logprobs
    with pytest.raises(InferenceError, match="seed"):
        asyncio.run(
            backend.generate(
                InferenceRequest("p", "question"),
                GenerationConfig(seed=1),
            )
        )
    asyncio.run(client.aclose())


def test_anthropic_rejects_missing_credentials_and_malformed_responses(monkeypatch) -> None:
    monkeypatch.delenv("MISSING_ANTHROPIC_KEY", raising=False)
    client = httpx.AsyncClient(
        transport=httpx.MockTransport(lambda request: httpx.Response(200, json={"content": []}))
    )
    backend = AnthropicBackend(
        AnthropicConfig(model="claude-test", api_key_env="MISSING_ANTHROPIC_KEY"),
        client=client,
    )
    with pytest.raises(InferenceError, match="unset"):
        asyncio.run(
            backend.generate(
                InferenceRequest("p", "question"),
                GenerationConfig(),
            )
        )
    asyncio.run(client.aclose())

    for payload in (None, {}, {"content": []}, {"content": [{"type": "image"}]}):
        with pytest.raises(InferenceError):
            _parse_anthropic_response(payload)


def test_google_gemini_and_vertex_targets(monkeypatch) -> None:
    monkeypatch.setenv("GEMINI_TEST_KEY", "gemini-secret")

    async def gemini_handler(request: httpx.Request) -> httpx.Response:
        assert request.url == (
            "https://generativelanguage.googleapis.com/v1beta/models/gemini-test:generateContent"
        )
        assert request.headers["x-goog-api-key"] == "gemini-secret"
        payload = json.loads(request.content)
        assert payload["generationConfig"]["responseLogprobs"] is True
        assert payload["generationConfig"]["seed"] == 8
        return httpx.Response(200, json=valid_google_payload())

    gemini_client = httpx.AsyncClient(transport=httpx.MockTransport(gemini_handler))
    gemini = GoogleBackend(
        GoogleConfig(
            model="gemini-test",
            api_key_env="GEMINI_TEST_KEY",
            top_logprobs=2,
        ),
        client=gemini_client,
    )
    output = asyncio.run(
        gemini.generate(
            InferenceRequest("p", "question"),
            GenerationConfig(seed=8),
        )
    )
    assert output.text == "google answer"
    assert output.token_probability_margins
    asyncio.run(gemini_client.aclose())

    monkeypatch.setenv("VERTEX_TEST_TOKEN", "vertex-secret")

    async def vertex_handler(request: httpx.Request) -> httpx.Response:
        assert request.url == (
            "https://us-east1-aiplatform.googleapis.com/v1/projects/project/"
            "locations/us-east1/publishers/google/models/model:generateContent"
        )
        assert request.headers["Authorization"] == "Bearer vertex-secret"
        return httpx.Response(200, json=valid_google_payload())

    vertex_client = httpx.AsyncClient(transport=httpx.MockTransport(vertex_handler))
    vertex = GoogleBackend(
        GoogleConfig(
            model="model",
            provider="vertex_ai",
            project="project",
            location="us-east1",
            access_token_env="VERTEX_TEST_TOKEN",  # noqa: S106
        ),
        client=vertex_client,
    )
    assert (
        asyncio.run(vertex.generate(InferenceRequest("p", "question"), GenerationConfig())).text
        == "google answer"
    )
    asyncio.run(vertex_client.aclose())

    async def global_handler(request: httpx.Request) -> httpx.Response:
        assert request.url == (
            "https://aiplatform.googleapis.com/v1/projects/project/locations/global/"
            "publishers/google/models/model:generateContent"
        )
        return httpx.Response(200, json=valid_google_payload())

    global_client = httpx.AsyncClient(transport=httpx.MockTransport(global_handler))
    global_vertex = GoogleBackend(
        GoogleConfig(
            model="model",
            provider="vertex_ai",
            project="project",
            location="global",
            access_token_env="VERTEX_TEST_TOKEN",  # noqa: S106
        ),
        client=global_client,
    )
    assert (
        asyncio.run(
            global_vertex.generate(
                InferenceRequest("p", "question"),
                GenerationConfig(),
            )
        ).text
        == "google answer"
    )
    asyncio.run(global_client.aclose())


def test_google_credentials_score_only_and_malformed_responses(monkeypatch) -> None:
    monkeypatch.delenv("MISSING_GEMINI_KEY", raising=False)
    client = httpx.AsyncClient(
        transport=httpx.MockTransport(lambda request: httpx.Response(200, json={"candidates": []}))
    )
    missing_key = GoogleBackend(
        GoogleConfig(
            model="model",
            api_key_env="MISSING_GEMINI_KEY",
            request_logprobs=False,
        ),
        client=client,
    )
    with pytest.raises(InferenceError, match="unset"):
        asyncio.run(
            missing_key.generate(
                InferenceRequest("p", "question"),
                GenerationConfig(),
            )
        )
    asyncio.run(client.aclose())

    for payload in (
        None,
        {},
        {"candidates": []},
        {"candidates": [{}]},
        {"candidates": [{"content": {"parts": []}}]},
        {
            "candidates": [
                {
                    "content": {"parts": [{"text": "answer"}]},
                }
            ]
        },
    ):
        with pytest.raises(InferenceError):
            _parse_google_response(payload, require_logprobs=True)

    output = _parse_google_response(
        {
            "candidates": [
                {"content": {"parts": [{"text": "one"}, {"ignored": True}, {"text": " two"}]}}
            ]
        },
        require_logprobs=False,
    )
    assert output.text == "one two"


def test_vertex_adc_refresh_and_custom_endpoint(monkeypatch) -> None:
    monkeypatch.delenv("GOOGLE_OAUTH_ACCESS_TOKEN", raising=False)

    class Credentials:
        valid = False
        token = None

        def refresh(self, request):
            assert request is not None
            self.valid = True
            self.token = "refreshed-token"  # noqa: S105

    credentials = Credentials()
    google = types.ModuleType("google")
    google.__path__ = []
    auth = types.ModuleType("google.auth")
    auth.__path__ = []
    auth.default = lambda scopes: (credentials, "discovered-project")
    exceptions = types.ModuleType("google.auth.exceptions")

    class GoogleAuthError(Exception):
        pass

    exceptions.GoogleAuthError = GoogleAuthError
    transport = types.ModuleType("google.auth.transport")
    transport.__path__ = []
    requests = types.ModuleType("google.auth.transport.requests")
    requests.Request = object
    google.auth = auth
    auth.exceptions = exceptions
    auth.transport = transport
    transport.requests = requests
    monkeypatch.setitem(sys.modules, "google", google)
    monkeypatch.setitem(sys.modules, "google.auth", auth)
    monkeypatch.setitem(sys.modules, "google.auth.exceptions", exceptions)
    monkeypatch.setitem(sys.modules, "google.auth.transport", transport)
    monkeypatch.setitem(sys.modules, "google.auth.transport.requests", requests)

    async def handler(request: httpx.Request) -> httpx.Response:
        assert request.url == (
            "https://vertex.example.com/v1/projects/discovered-project/locations/eu/"
            "publishers/google/models/model:generateContent"
        )
        assert request.headers["Authorization"] == "Bearer refreshed-token"
        payload = json.loads(request.content)
        assert payload["systemInstruction"]["parts"][0]["text"] == "system"
        assert payload["generationConfig"]["stopSequences"] == ["END"]
        assert "responseLogprobs" not in payload["generationConfig"]
        return httpx.Response(
            200,
            json={
                "candidates": [
                    {
                        "content": {
                            "parts": [{"text": '{"confidence":0.9}'}],
                        }
                    }
                ]
            },
        )

    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    backend = GoogleBackend(
        GoogleConfig(
            model="model",
            provider="vertex_ai",
            location="eu",
            vertex_endpoint="https://vertex.example.com",
            request_logprobs=False,
        ),
        client=client,
    )
    output = asyncio.run(
        backend.generate(
            InferenceRequest("p", "question", system_prompt="system"),
            GenerationConfig(stop=("END",)),
        )
    )
    assert output.text == '{"confidence":0.9}'
    assert credentials.valid
    asyncio.run(client.aclose())

    class InvalidCredentials:
        valid = True
        token = 123

    invalid = GoogleBackend(
        GoogleConfig(
            model="model",
            provider="vertex_ai",
            project="project",
        ),
        client=httpx.AsyncClient(),
        credentials=InvalidCredentials(),
    )
    with pytest.raises(InferenceError, match="access token"):
        invalid._adc_token()
    asyncio.run(invalid._client.aclose())

    class FailedCredentials:
        valid = False
        token = None

        def refresh(self, request):
            raise GoogleAuthError("private refresh details")

    failed_client = httpx.AsyncClient()
    failed = GoogleBackend(
        GoogleConfig(
            model="model",
            provider="vertex_ai",
            project="project",
        ),
        client=failed_client,
        credentials=FailedCredentials(),
    )
    with pytest.raises(InferenceError, match="credential refresh failed") as error:
        failed._adc_token()
    assert "private refresh details" not in str(error.value)
    asyncio.run(failed_client.aclose())


def test_vertex_wraps_adc_discovery_errors(monkeypatch) -> None:
    monkeypatch.delenv("GOOGLE_OAUTH_ACCESS_TOKEN", raising=False)
    google = types.ModuleType("google")
    google.__path__ = []
    auth = types.ModuleType("google.auth")
    auth.__path__ = []
    exceptions = types.ModuleType("google.auth.exceptions")

    class GoogleAuthError(Exception):
        pass

    def fail_default(*, scopes):
        raise GoogleAuthError("private credential details")

    auth.default = fail_default
    exceptions.GoogleAuthError = GoogleAuthError
    google.auth = auth
    auth.exceptions = exceptions
    monkeypatch.setitem(sys.modules, "google", google)
    monkeypatch.setitem(sys.modules, "google.auth", auth)
    monkeypatch.setitem(sys.modules, "google.auth.exceptions", exceptions)

    with pytest.raises(InferenceError, match="credential discovery failed") as error:
        GoogleBackend(
            GoogleConfig(
                model="model",
                provider="vertex_ai",
                project="project",
            )
        )
    assert "private credential details" not in str(error.value)


def test_bedrock_backend_uses_converse_contract() -> None:
    class Client:
        closed = False
        payload = None

        def converse(self, **kwargs):
            self.payload = kwargs
            return {
                "output": {
                    "message": {
                        "content": [{"text": '{"confidence":0.6}'}],
                    }
                }
            }

        def close(self):
            self.closed = True

    client = Client()
    backend = BedrockBackend(
        BedrockConfig(model="provider.model"),
        client=client,
    )
    output = asyncio.run(
        backend.generate(
            InferenceRequest("p", "question", system_prompt="system"),
            GenerationConfig(stop=("END",)),
        )
    )
    assert output.text == '{"confidence":0.6}'
    assert client.payload["modelId"] == "provider.model"
    assert client.payload["system"] == [{"text": "system"}]
    with pytest.raises(InferenceError, match="seed"):
        asyncio.run(
            backend.generate(
                InferenceRequest("p", "question"),
                GenerationConfig(seed=1),
            )
        )
    asyncio.run(backend.close())
    assert not client.closed


def test_bedrock_safe_sdk_errors_and_response_validation() -> None:
    class SdkError(Exception):
        pass

    class Client:
        def converse(self, **kwargs):
            raise SdkError("private provider details")

    backend = BedrockBackend(
        BedrockConfig(model="provider.model"),
        client=Client(),
        sdk_errors=(SdkError,),
    )
    with pytest.raises(InferenceError, match="request failed") as error:
        asyncio.run(
            backend.generate(
                InferenceRequest("p", "question"),
                GenerationConfig(),
            )
        )
    assert "private provider details" not in str(error.value)

    for payload in (
        None,
        {},
        {"output": {}},
        {"output": {"message": {"content": []}}},
        {"output": {"message": {"content": [{"image": "x"}]}}},
    ):
        with pytest.raises(InferenceError):
            _parse_bedrock_response(payload)


def test_bedrock_cancellation_drains_worker() -> None:
    started = threading.Event()
    release = threading.Event()

    class Client:
        def converse(self, **kwargs):
            started.set()
            release.wait(timeout=2)
            return {
                "output": {
                    "message": {
                        "content": [{"text": "answer"}],
                    }
                }
            }

    async def cancel_request() -> None:
        backend = BedrockBackend(BedrockConfig(model="model"), client=Client())
        task = asyncio.create_task(
            backend.generate(
                InferenceRequest("p", "question"),
                GenerationConfig(),
            )
        )
        assert await asyncio.to_thread(started.wait, 1)
        task.cancel()
        release.set()
        with pytest.raises(asyncio.CancelledError):
            await task

    asyncio.run(cancel_request())


def test_bedrock_honors_collection_concurrency() -> None:
    active = 0
    maximum_active = 0
    lock = threading.Lock()
    release = threading.Event()
    all_started = threading.Event()

    class Client:
        def converse(self, **kwargs):
            nonlocal active, maximum_active
            with lock:
                active += 1
                maximum_active = max(maximum_active, active)
                if active == 3:
                    all_started.set()
            release.wait(timeout=2)
            with lock:
                active -= 1
            return {"output": {"message": {"content": [{"text": "answer"}]}}}

    async def run_concurrently() -> None:
        backend = BedrockBackend(BedrockConfig(model="model"), client=Client())
        tasks = [
            asyncio.create_task(
                backend.generate(
                    InferenceRequest(str(index), "question"),
                    GenerationConfig(),
                )
            )
            for index in range(3)
        ]
        assert await asyncio.to_thread(all_started.wait, 1)
        release.set()
        assert [output.text for output in await asyncio.gather(*tasks)] == [
            "answer",
            "answer",
            "answer",
        ]

    asyncio.run(run_concurrently())
    assert maximum_active == 3


def test_bedrock_owned_client_uses_session_and_closes(monkeypatch) -> None:
    class Client:
        closed = False

        def close(self):
            self.closed = True

    client = Client()

    class Session:
        def __init__(self, *, profile_name, region_name):
            assert profile_name == "research"
            assert region_name == "us-east-1"

        def client(self, name):
            assert name == "bedrock-runtime"
            return client

    boto3 = types.ModuleType("boto3")
    boto3.Session = Session
    botocore = types.ModuleType("botocore")
    exceptions = types.ModuleType("botocore.exceptions")
    exceptions.BotoCoreError = RuntimeError
    exceptions.ClientError = RuntimeError
    botocore.exceptions = exceptions
    monkeypatch.setitem(sys.modules, "boto3", boto3)
    monkeypatch.setitem(sys.modules, "botocore", botocore)
    monkeypatch.setitem(sys.modules, "botocore.exceptions", exceptions)

    backend = BedrockBackend(
        BedrockConfig(
            model="model",
            region="us-east-1",
            profile="research",
        )
    )
    asyncio.run(backend.close())
    assert client.closed


def test_owned_http_backends_close() -> None:
    backends = (
        AzureOpenAIBackend(
            AzureOpenAIConfig(
                deployment="deployment",
                endpoint="https://example.openai.azure.com",
            )
        ),
        AnthropicBackend(AnthropicConfig(model="model")),
        GoogleBackend(GoogleConfig(model="model", request_logprobs=False)),
    )
    for backend in backends:
        asyncio.run(backend.close())


@pytest.mark.parametrize(
    "config",
    [
        AzureOpenAIConfig,
        AnthropicConfig,
        GoogleConfig,
        BedrockConfig,
    ],
)
def test_native_configs_reject_empty_required_values(config) -> None:
    with pytest.raises((TypeError, ValidationError)):
        if config is AzureOpenAIConfig:
            config(deployment="", endpoint="https://example.com")
        else:
            config(model="")


@pytest.mark.parametrize(
    ("factory", "arguments"),
    [
        (AzureOpenAIConfig, {"deployment": "d", "endpoint": "http://example.com"}),
        (
            AzureOpenAIConfig,
            {
                "deployment": "d",
                "endpoint": "https://example.com",
                "api_key_env": None,
            },
        ),
        (
            AzureOpenAIConfig,
            {
                "deployment": "d",
                "endpoint": "https://example.com",
                "api_version": "bad version",
            },
        ),
        (
            AzureOpenAIConfig,
            {
                "deployment": "d",
                "endpoint": "https://example.com",
                "max_tokens_field": "bad",
            },
        ),
        (
            AzureOpenAIConfig,
            {
                "deployment": "d",
                "endpoint": "https://example.com",
                "send_temperature": 1,
            },
        ),
        (AnthropicConfig, {"model": "m", "anthropic_version": ""}),
        (AnthropicConfig, {"model": "m", "api_key_env": "bad-name"}),
        (GoogleConfig, {"model": "m", "provider": "unknown"}),
        (GoogleConfig, {"model": "m", "project": ""}),
        (GoogleConfig, {"model": "m", "location": ""}),
        (GoogleConfig, {"model": "m", "vertex_endpoint": "http://example.com"}),
        (GoogleConfig, {"model": "m", "top_logprobs": 0}),
        (BedrockConfig, {"model": "m", "region": ""}),
        (BedrockConfig, {"model": "m", "profile": ""}),
    ],
)
def test_native_configs_reject_invalid_values(factory, arguments) -> None:
    with pytest.raises(ValidationError):
        factory(**arguments)
