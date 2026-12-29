from __future__ import annotations

import asyncio
import json

import httpx
import pytest

from radar.errors import InferenceError, ValidationError
from radar.inference.backends import OpenAICompatibleBackend, OpenAICompatibleConfig
from radar.inference.backends.openai_compatible import (
    _parse_chat_completion,
    _parse_compatible_chat_completion,
)
from radar.inference.signals import TokenStatisticsFeatures
from radar.inference.types import GenerationConfig, InferenceRequest


def completion_payload() -> dict:
    return {
        "choices": [
            {
                "message": {"content": "answer"},
                "logprobs": {
                    "content": [
                        {
                            "token": "answer",
                            "logprob": -0.2,
                            "top_logprobs": [
                                {"token": "answer", "logprob": -0.2},
                                {"token": "other", "logprob": -1.8},
                            ],
                        }
                    ]
                },
            }
        ]
    }


def test_openai_compatible_backend_uses_environment_secret(monkeypatch) -> None:
    monkeypatch.setenv("RADAR_TEST_API_KEY", "runtime-secret")

    async def handler(request: httpx.Request) -> httpx.Response:
        assert request.url == "http://localhost:8000/v1/chat/completions"
        assert request.headers["Authorization"] == "Bearer runtime-secret"
        payload = json.loads(request.content)
        assert payload["model"] == "test-model"
        assert payload["logprobs"] is True
        assert "n" not in payload
        assert "top_p" not in payload
        assert payload["messages"][-1] == {"role": "user", "content": "hello"}
        return httpx.Response(200, json=completion_payload())

    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    backend = OpenAICompatibleBackend(
        OpenAICompatibleConfig(
            model="test-model",
            base_url="http://localhost:8000/v1",
            api_key_env="RADAR_TEST_API_KEY",
            retry_backoff_seconds=0,
        ),
        client=client,
    )
    output = asyncio.run(
        backend.generate(
            InferenceRequest("p1", "hello"),
            GenerationConfig(max_new_tokens=5, seed=4),
        )
    )
    assert output.text == "answer"
    assert output.token_logprobs == (-0.2,)
    assert output.token_entropy_lower_bounds[0] > 0
    assert output.token_probability_margins[0] > 0
    assert "runtime-secret" not in repr(backend.config)
    asyncio.run(client.aclose())


def test_openai_compatible_backend_retries_transient_status() -> None:
    calls = 0

    async def handler(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        if calls == 1:
            return httpx.Response(429)
        return httpx.Response(200, json=completion_payload())

    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    backend = OpenAICompatibleBackend(
        OpenAICompatibleConfig(
            model="test",
            base_url="http://127.0.0.1:8000/v1",
            api_key_env=None,
            max_retries=1,
            retry_backoff_seconds=0,
        ),
        client=client,
    )
    asyncio.run(backend.generate(InferenceRequest("p", "x"), GenerationConfig()))
    assert calls == 2
    asyncio.run(client.aclose())


def test_openai_compatible_backend_supports_no_logprobs() -> None:
    async def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"choices": [{"message": {"content": "{}"}}]})

    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    backend = OpenAICompatibleBackend(
        OpenAICompatibleConfig(
            model="test",
            base_url="http://localhost:8000/v1",
            api_key_env=None,
            request_logprobs=False,
        ),
        client=client,
    )
    output = asyncio.run(backend.generate(InferenceRequest("p", "x"), GenerationConfig()))
    assert output.text == "{}"
    assert not output.token_logprobs
    asyncio.run(client.aclose())


def test_openai_backend_resolves_environment_backed_headers(monkeypatch) -> None:
    monkeypatch.setenv("MODAL_TEST_KEY", "key-value")
    monkeypatch.setenv("MODAL_TEST_SECRET", "secret-value")

    async def handler(request: httpx.Request) -> httpx.Response:
        assert request.headers["Modal-Key"] == "key-value"
        assert request.headers["Modal-Secret"] == "secret-value"
        return httpx.Response(
            200,
            json={"choices": [{"message": {"content": "{}"}}]},
        )

    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    backend = OpenAICompatibleBackend(
        OpenAICompatibleConfig(
            model="model",
            provider="modal",
            base_url="https://deployment.modal.direct/v1",
            api_key_env=None,
            request_logprobs=False,
            extra_headers_env=(
                ("Modal-Key", "MODAL_TEST_KEY"),
                ("Modal-Secret", "MODAL_TEST_SECRET"),
            ),
        ),
        client=client,
    )
    assert (
        asyncio.run(backend.generate(InferenceRequest("p", "question"), GenerationConfig())).text
        == "{}"
    )
    asyncio.run(client.aclose())


def test_openai_compatible_validation_and_errors(monkeypatch) -> None:
    with pytest.raises(ValidationError, match="HTTPS"):
        OpenAICompatibleConfig(model="x", base_url="http://example.com/v1")
    with pytest.raises(ValidationError, match="environment"):
        OpenAICompatibleConfig(model="x", api_key_env="bad-name!")
    private = OpenAICompatibleConfig(
        model="x",
        base_url="http://vllm.internal:8000/v1",
        api_key_env=None,
        allow_insecure_http=True,
    )
    assert private.allow_insecure_http
    with pytest.raises(ValidationError, match="cannot carry credentials"):
        OpenAICompatibleConfig(
            model="x",
            base_url="http://vllm.internal:8000/v1",
            allow_insecure_http=True,
        )
    with pytest.raises(ValidationError, match="cannot carry credentials"):
        OpenAICompatibleConfig(
            model="x",
            base_url="http://vllm.internal:8000/v1",
            api_key_env=None,
            extra_headers_env=(("X-Cluster-Token", "CLUSTER_TOKEN"),),
            allow_insecure_http=True,
        )

    monkeypatch.delenv("MISSING_RADAR_KEY", raising=False)
    client = httpx.AsyncClient(transport=httpx.MockTransport(lambda request: None))
    backend = OpenAICompatibleBackend(
        OpenAICompatibleConfig(
            model="test",
            base_url="http://localhost:8000/v1",
            api_key_env="MISSING_RADAR_KEY",
        ),
        client=client,
    )
    with pytest.raises(InferenceError, match="unset"):
        asyncio.run(backend.generate(InferenceRequest("p", "x"), GenerationConfig()))
    asyncio.run(client.aclose())


@pytest.mark.parametrize(
    "arguments",
    [
        {"model": ""},
        {"model": "x", "base_url": "ftp://example.com"},
        {"model": "x", "base_url": "https://user:pass@example.com"},
        {"model": "x", "api_key_env": "123_BAD"},
        {"model": "x", "timeout_seconds": 0.0},
        {"model": "x", "max_retries": 11},
        {"model": "x", "retry_backoff_seconds": -1},
        {"model": "x", "request_logprobs": 1},
        {"model": "x", "top_logprobs": 0},
        {"model": "x", "max_tokens_field": "tokens"},
        {"model": "x", "logprob_format": "unknown"},
        {"model": "x", "seed_supported": 1},
        {"model": "x", "send_temperature": 1},
        {"model": "x", "allow_insecure_http": 1},
        {"model": "x", "extra_headers_env": (("Authorization", "TOKEN"),)},
        {"model": "x", "extra_headers_env": (("Bad Header", "TOKEN"),)},
        {"model": "x", "extra_headers_env": (("X-Test", "bad-name"),)},
        {
            "model": "x",
            "extra_headers_env": (("X-Test", "TOKEN"), ("x-test", "OTHER_TOKEN")),
        },
    ],
)
def test_openai_compatible_config_rejects_invalid_values(arguments) -> None:
    with pytest.raises(ValidationError):
        OpenAICompatibleConfig(**arguments)


@pytest.mark.parametrize(
    "payload",
    [
        [],
        {},
        {"choices": []},
        {"choices": [{"message": {}}]},
        {"choices": [{"message": {"content": "x"}}]},
        {
            "choices": [
                {
                    "message": {"content": "x"},
                    "logprobs": {"content": [{"logprob": 0.2, "top_logprobs": []}]},
                }
            ]
        },
    ],
)
def test_openai_response_parser_rejects_malformed_payloads(payload) -> None:
    with pytest.raises(InferenceError):
        _parse_chat_completion(payload, require_logprobs=True)


def test_openai_response_preserves_signals_when_margin_is_unavailable() -> None:
    output = _parse_chat_completion(
        {
            "choices": [
                {
                    "message": {"content": "x"},
                    "logprobs": {
                        "content": [
                            {
                                "logprob": -0.2,
                                "top_logprobs": [{"logprob": -0.2}],
                            }
                        ]
                    },
                }
            ]
        },
        require_logprobs=True,
    )
    assert output.token_logprobs == (-0.2,)
    assert output.token_probability_margins == ()
    features = dict(TokenStatisticsFeatures().extract(output))
    assert features["token_probability_margin_available"] == 0.0


def test_legacy_logprob_format_and_request_profile(monkeypatch) -> None:
    monkeypatch.setenv("TOGETHER_TEST_KEY", "runtime-secret")

    async def handler(request: httpx.Request) -> httpx.Response:
        payload = json.loads(request.content)
        assert payload["max_completion_tokens"] == 5
        assert payload["logprobs"] == 2
        assert "top_logprobs" not in payload
        return httpx.Response(
            200,
            json={
                "choices": [
                    {
                        "message": {"content": "answer"},
                        "logprobs": {
                            "token_logprobs": [-0.2],
                            "top_logprobs": [{"answer": -0.2, "other": -1.8}],
                        },
                    }
                ]
            },
        )

    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    backend = OpenAICompatibleBackend(
        OpenAICompatibleConfig(
            model="test",
            provider="together",
            base_url="https://api.together.ai/v1",
            api_key_env="TOGETHER_TEST_KEY",
            max_tokens_field="max_completion_tokens",
            logprob_format="legacy",
            top_logprobs=2,
        ),
        client=client,
    )
    output = asyncio.run(
        backend.generate(
            InferenceRequest("p", "x"),
            GenerationConfig(max_new_tokens=5),
        )
    )
    assert output.token_logprobs == (-0.2,)
    asyncio.run(client.aclose())

    with pytest.raises(InferenceError):
        _parse_compatible_chat_completion(
            {"choices": [{"message": {"content": "x"}, "logprobs": {}}]},
            require_logprobs=True,
            logprob_format="legacy",
        )


def test_openai_backend_does_not_read_retryable_error_body() -> None:
    class TrackingStream(httpx.AsyncByteStream):
        iterated = False

        async def __aiter__(self):
            self.iterated = True
            yield b"private provider error"

    stream = TrackingStream()

    async def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(500, stream=stream)

    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    backend = OpenAICompatibleBackend(
        OpenAICompatibleConfig(
            model="test",
            base_url="http://localhost:8000/v1",
            api_key_env=None,
            max_retries=0,
        ),
        client=client,
    )
    with pytest.raises(InferenceError, match="HTTP 500"):
        asyncio.run(backend.generate(InferenceRequest("p", "x"), GenerationConfig()))
    assert not stream.iterated
    asyncio.run(client.aclose())


def test_openai_backend_limits_streamed_response_size() -> None:
    class OversizedStream(httpx.AsyncByteStream):
        async def __aiter__(self):
            chunk = b"x" * (8 * 1024 * 1024)
            yield chunk
            yield chunk
            yield b"x"

    async def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, stream=OversizedStream())

    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    backend = OpenAICompatibleBackend(
        OpenAICompatibleConfig(
            model="test",
            base_url="http://localhost:8000/v1",
            api_key_env=None,
            max_retries=0,
        ),
        client=client,
    )
    with pytest.raises(InferenceError, match="16 MiB"):
        asyncio.run(backend.generate(InferenceRequest("p", "x"), GenerationConfig()))
    asyncio.run(client.aclose())


@pytest.mark.parametrize(
    ("status", "body", "message"),
    [
        (400, b"private provider error", "HTTP 400"),
        (200, b"not-json", "invalid JSON"),
    ],
)
def test_openai_backend_surfaces_safe_response_errors(status, body, message) -> None:
    async def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(status, content=body)

    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    backend = OpenAICompatibleBackend(
        OpenAICompatibleConfig(
            model="test",
            base_url="http://localhost:8000/v1",
            api_key_env=None,
            max_retries=0,
        ),
        client=client,
    )
    with pytest.raises(InferenceError, match=message) as error:
        asyncio.run(backend.generate(InferenceRequest("p", "x"), GenerationConfig()))
    assert "private provider error" not in str(error.value)
    asyncio.run(client.aclose())


def test_openai_backend_retries_transport_failure() -> None:
    calls = 0

    async def handler(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        raise httpx.ConnectError("unavailable", request=request)

    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    backend = OpenAICompatibleBackend(
        OpenAICompatibleConfig(
            model="test",
            base_url="http://localhost:8000/v1",
            api_key_env=None,
            max_retries=1,
            retry_backoff_seconds=0,
        ),
        client=client,
    )
    with pytest.raises(InferenceError, match="after retries"):
        asyncio.run(backend.generate(InferenceRequest("p", "x"), GenerationConfig()))
    assert calls == 2
    asyncio.run(client.aclose())
