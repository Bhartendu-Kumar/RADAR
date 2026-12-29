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
    AzureMLBackend,
    AzureMLConfig,
    SageMakerBackend,
    SageMakerConfig,
    VertexEndpointBackend,
    VertexEndpointConfig,
)
from radar.inference.backends._async import ThreadedCallManager
from radar.inference.backends.sagemaker import _parse_sagemaker_body
from radar.inference.types import GenerationConfig, InferenceRequest


def completion_payload(*, logprobs: bool = True) -> dict:
    choice = {"message": {"content": "answer"}}
    if logprobs:
        choice["logprobs"] = {
            "content": [
                {
                    "logprob": -0.2,
                    "top_logprobs": [
                        {"logprob": -0.2},
                        {"logprob": -1.8},
                    ],
                }
            ]
        }
    return {"choices": [choice]}


def test_azure_ml_calls_exact_scoring_uri(monkeypatch) -> None:
    monkeypatch.setenv("AZUREML_TEST_CREDENTIAL", "runtime-secret")

    async def handler(request: httpx.Request) -> httpx.Response:
        assert request.url == "https://endpoint.eastus.inference.ml.azure.com/score"
        assert request.headers["Authorization"] == "Bearer runtime-secret"
        assert request.headers["azureml-model-deployment"] == "green"
        payload = json.loads(request.content)
        assert payload["model"] == "served-model"
        assert payload["logprobs"] is True
        return httpx.Response(200, json=completion_payload())

    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    backend = AzureMLBackend(
        AzureMLConfig(
            model="served-model",
            endpoint_url="https://endpoint.eastus.inference.ml.azure.com/score",
            credential_env="AZUREML_TEST_CREDENTIAL",
            deployment="green",
            request_logprobs=True,
        ),
        client=client,
    )
    output = asyncio.run(
        backend.generate(
            InferenceRequest("p", "question"),
            GenerationConfig(),
        )
    )
    assert output.text == "answer"
    assert output.token_logprobs == (-0.2,)
    asyncio.run(client.aclose())


def test_azure_ml_requires_runtime_credential(monkeypatch) -> None:
    monkeypatch.delenv("MISSING_AZUREML_CREDENTIAL", raising=False)
    client = httpx.AsyncClient(
        transport=httpx.MockTransport(
            lambda request: httpx.Response(200, json=completion_payload(logprobs=False))
        )
    )
    backend = AzureMLBackend(
        AzureMLConfig(
            model="model",
            endpoint_url="https://endpoint.example.com/score",
            credential_env="MISSING_AZUREML_CREDENTIAL",
        ),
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


def test_sagemaker_uses_signed_sdk_contract() -> None:
    class Body:
        closed = False

        def read(self, amount):
            assert amount == 16 * 1024 * 1024 + 1
            return json.dumps(completion_payload()).encode()

        def close(self):
            self.closed = True

    class Client:
        payload = None
        body = Body()

        def invoke_endpoint(self, **kwargs):
            self.payload = kwargs
            return {"Body": self.body}

    client = Client()
    backend = SageMakerBackend(
        SageMakerConfig(
            endpoint_name="endpoint",
            model="served-model",
            target_model="model.tar.gz",
            inference_component="component",
            request_logprobs=True,
        ),
        client=client,
    )
    output = asyncio.run(
        backend.generate(
            InferenceRequest("p", "question", system_prompt="system"),
            GenerationConfig(stop=("END",)),
        )
    )
    assert output.token_logprobs == (-0.2,)
    assert client.payload["EndpointName"] == "endpoint"
    assert client.payload["TargetModel"] == "model.tar.gz"
    assert client.payload["InferenceComponentName"] == "component"
    request_payload = json.loads(client.payload["Body"])
    assert request_payload["messages"][0] == {"role": "system", "content": "system"}
    assert client.body.closed
    asyncio.run(backend.close())


def test_sagemaker_wraps_sdk_errors() -> None:
    class SdkError(Exception):
        pass

    class Client:
        def invoke_endpoint(self, **kwargs):
            raise SdkError("private cloud details")

    backend = SageMakerBackend(
        SageMakerConfig(endpoint_name="endpoint", model="model"),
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
    assert "private cloud details" not in str(error.value)
    asyncio.run(backend.close())


def test_sagemaker_wraps_response_stream_errors() -> None:
    class Body:
        def read(self, amount):
            raise RuntimeError("private stream details")

        def close(self):
            return None

    class Client:
        def invoke_endpoint(self, **kwargs):
            return {"Body": Body()}

    backend = SageMakerBackend(
        SageMakerConfig(endpoint_name="endpoint", model="model"),
        client=Client(),
        sdk_errors=(RuntimeError,),
    )
    with pytest.raises(InferenceError, match="request failed") as error:
        asyncio.run(backend.generate(InferenceRequest("p", "question"), GenerationConfig()))
    assert "private stream details" not in str(error.value)
    asyncio.run(backend.close())


@pytest.mark.parametrize(
    ("body", "message"),
    [
        (None, "mapping"),
        ({}, "readable body"),
    ],
)
def test_sagemaker_rejects_malformed_response(body, message) -> None:
    with pytest.raises(InferenceError, match=message):
        _parse_sagemaker_body(body)


def test_sagemaker_rejects_oversized_and_invalid_json() -> None:
    class Body:
        def __init__(self, value):
            self.value = value

        def read(self, amount):
            return self.value

    with pytest.raises(InferenceError, match="16 MiB"):
        _parse_sagemaker_body({"Body": Body(b"x" * (16 * 1024 * 1024 + 1))})
    with pytest.raises(InferenceError, match="invalid JSON"):
        _parse_sagemaker_body({"Body": Body(b"not-json")})
    with pytest.raises(InferenceError, match="bytes"):
        _parse_sagemaker_body({"Body": Body("not-bytes")})


def test_vertex_raw_predict_and_invoke_targets(monkeypatch) -> None:
    monkeypatch.setenv("VERTEX_ENDPOINT_TEST_TOKEN", "runtime-token")

    async def raw_handler(request: httpx.Request) -> httpx.Response:
        assert request.url == (
            "https://us-central1-aiplatform.googleapis.com/v1/projects/project/"
            "locations/us-central1/endpoints/endpoint:rawPredict"
        )
        assert request.headers["Authorization"] == "Bearer runtime-token"
        return httpx.Response(200, json=completion_payload(logprobs=False))

    raw_client = httpx.AsyncClient(transport=httpx.MockTransport(raw_handler))
    raw = VertexEndpointBackend(
        VertexEndpointConfig(
            model="served-model",
            project="project",
            endpoint_id="endpoint",
            access_token_env="VERTEX_ENDPOINT_TEST_TOKEN",  # noqa: S106
        ),
        client=raw_client,
    )
    assert (
        asyncio.run(raw.generate(InferenceRequest("p", "question"), GenerationConfig())).text
        == "answer"
    )
    asyncio.run(raw_client.aclose())

    async def invoke_handler(request: httpx.Request) -> httpx.Response:
        assert request.url == ("https://dedicated.example.com/invoke/v1/chat/completions")
        return httpx.Response(200, json=completion_payload())

    invoke_client = httpx.AsyncClient(transport=httpx.MockTransport(invoke_handler))
    invoke = VertexEndpointBackend(
        VertexEndpointConfig(
            model="served-model",
            mode="invoke",
            endpoint_url="https://dedicated.example.com/invoke/v1",
            access_token_env="VERTEX_ENDPOINT_TEST_TOKEN",  # noqa: S106
            request_logprobs=True,
        ),
        client=invoke_client,
    )
    assert asyncio.run(
        invoke.generate(InferenceRequest("p", "question"), GenerationConfig())
    ).token_logprobs == (-0.2,)
    asyncio.run(invoke_client.aclose())


def test_owned_cloud_clients_close(monkeypatch) -> None:
    class SageMakerClient:
        closed = False

        def close(self):
            self.closed = True

    sagemaker_client = SageMakerClient()

    class Session:
        def __init__(self, *, profile_name, region_name):
            assert profile_name == "profile"
            assert region_name == "us-east-1"

        def client(self, name):
            assert name == "sagemaker-runtime"
            return sagemaker_client

    boto3 = types.ModuleType("boto3")
    boto3.Session = Session
    botocore = types.ModuleType("botocore")
    botocore.__path__ = []
    exceptions = types.ModuleType("botocore.exceptions")
    exceptions.BotoCoreError = RuntimeError
    exceptions.ClientError = RuntimeError
    botocore.exceptions = exceptions
    monkeypatch.setitem(sys.modules, "boto3", boto3)
    monkeypatch.setitem(sys.modules, "botocore", botocore)
    monkeypatch.setitem(sys.modules, "botocore.exceptions", exceptions)

    sagemaker = SageMakerBackend(
        SageMakerConfig(
            endpoint_name="endpoint",
            model="model",
            profile="profile",
            region="us-east-1",
        )
    )
    asyncio.run(sagemaker.close())
    assert sagemaker_client.closed

    azure = AzureMLBackend(
        AzureMLConfig(
            model="model",
            endpoint_url="https://endpoint.example.com/score",
        )
    )
    asyncio.run(azure.close())

    monkeypatch.setenv("VERTEX_OWNED_TOKEN", "token")
    vertex = VertexEndpointBackend(
        VertexEndpointConfig(
            model="model",
            project="project",
            endpoint_id="endpoint",
            access_token_env="VERTEX_OWNED_TOKEN",  # noqa: S106
        )
    )
    asyncio.run(vertex.close())


def test_threaded_call_manager_surfaces_close_failure() -> None:
    started = threading.Event()
    release = threading.Event()

    def fail() -> None:
        started.set()
        release.wait(timeout=2)
        raise RuntimeError("worker failed")

    async def exercise() -> None:
        manager = ThreadedCallManager("Test")
        call = asyncio.create_task(manager.run(fail))
        assert await asyncio.to_thread(started.wait, 1)
        closing = asyncio.create_task(manager.close())
        release.set()
        with pytest.raises(RuntimeError, match="worker failed"):
            await call
        with pytest.raises(InferenceError, match="worker failed during"):
            await closing
        with pytest.raises(InferenceError, match="closed"):
            await manager.run(lambda: None)

    asyncio.run(exercise())


def test_threaded_call_manager_drains_after_close_cancellation() -> None:
    started = threading.Event()
    release = threading.Event()
    finished = threading.Event()

    def block() -> None:
        started.set()
        release.wait(timeout=2)
        finished.set()

    async def exercise() -> None:
        manager = ThreadedCallManager("Test")
        call = asyncio.create_task(manager.run(block))
        assert await asyncio.to_thread(started.wait, 1)
        closing = asyncio.create_task(manager.close())
        await asyncio.sleep(0)
        closing.cancel()
        await asyncio.sleep(0)
        assert not closing.done()
        release.set()
        with pytest.raises(asyncio.CancelledError):
            await closing
        assert finished.is_set()
        await call

    asyncio.run(exercise())


@pytest.mark.parametrize(
    ("factory", "arguments"),
    [
        (
            AzureMLConfig,
            {"model": "m", "endpoint_url": "http://remote.example.com/score"},
        ),
        (
            AzureMLConfig,
            {"model": "m", "endpoint_url": "https://example.com", "deployment": ""},
        ),
        (
            AzureMLConfig,
            {
                "model": "m",
                "endpoint_url": "https://example.com",
                "credential_env": "bad-name",
            },
        ),
        (
            AzureMLConfig,
            {
                "model": "m",
                "endpoint_url": "https://example.com",
                "request_logprobs": 1,
            },
        ),
        (SageMakerConfig, {"endpoint_name": "", "model": "m"}),
        (SageMakerConfig, {"endpoint_name": "e", "model": "", "region": ""}),
        (SageMakerConfig, {"endpoint_name": "e", "model": "m", "region": ""}),
        (
            SageMakerConfig,
            {"endpoint_name": "e", "model": "m", "max_tokens_field": "bad"},
        ),
        (VertexEndpointConfig, {"model": "m"}),
        (
            VertexEndpointConfig,
            {"model": "m", "mode": "invoke", "endpoint_id": "ignored"},
        ),
        (
            VertexEndpointConfig,
            {"model": "m", "mode": "unknown", "endpoint_id": "e"},
        ),
        (
            VertexEndpointConfig,
            {
                "model": "m",
                "mode": "invoke",
                "endpoint_url": "http://remote.example.com/invoke/v1",
            },
        ),
        (
            VertexEndpointConfig,
            {"model": "m", "endpoint_id": "e", "top_logprobs": 0},
        ),
    ],
)
def test_cloud_configs_reject_invalid_values(factory, arguments) -> None:
    with pytest.raises(ValidationError):
        factory(**arguments)
