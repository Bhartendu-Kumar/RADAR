from __future__ import annotations

import asyncio
import threading
from collections import UserDict
from contextlib import nullcontext
from types import SimpleNamespace

import numpy as np
import pytest

from radar.errors import ValidationError
from radar.inference.backends.transformers import (
    TransformersBackend,
    TransformersConfig,
    _numpy_token_statistics,
)
from radar.inference.types import GenerationConfig, InferenceRequest


class FakeTensor:
    def __init__(self, values) -> None:
        self.values = np.asarray(values)

    @property
    def shape(self):
        return self.values.shape

    def to(self, device):
        return self

    def __getitem__(self, item):
        return FakeTensor(self.values[item])

    def __iter__(self):
        return (FakeTensor(value) for value in self.values)

    def __int__(self) -> int:
        return int(self.values)

    def detach(self):
        return self

    def float(self):
        return self

    def cpu(self):
        return self

    def numpy(self):
        return self.values.astype(float)

    def mean(self, dim=0):
        return FakeTensor(self.values.mean(axis=dim))


class FakeTokenizer:
    def apply_chat_template(self, messages, *, tokenize, add_generation_prompt):
        assert add_generation_prompt and not tokenize
        return "rendered"

    def __call__(self, text, *, return_tensors, add_special_tokens):
        assert text == "rendered" and return_tensors == "pt"
        assert add_special_tokens is False
        return UserDict({"input_ids": FakeTensor([[8, 9]])})

    def decode(self, token_ids, *, skip_special_tokens):
        assert skip_special_tokens
        return "generated"


class FakeModel:
    def __init__(self) -> None:
        self.device = None
        self.evaluated = False
        self.generation = None

    def to(self, device):
        self.device = device

    def eval(self):
        self.evaluated = True

    def generate(self, **kwargs):
        self.generation = kwargs
        return SimpleNamespace(
            sequences=FakeTensor([[8, 9, 1, 2]]),
            logits=(
                FakeTensor([[0.1, 2.0, 0.2]]),
                FakeTensor([[0.1, 0.2, 2.0]]),
            ),
        )

    def __call__(self, **kwargs):
        hidden = np.arange(12, dtype=float).reshape(1, 4, 3)
        return SimpleNamespace(hidden_states=(FakeTensor(hidden),))


class FakeGenerator:
    def __init__(self, device) -> None:
        self.device = device
        self.seed = None

    def manual_seed(self, seed):
        self.seed = seed


class FakeRandom:
    state = "initial"
    default_generator = FakeGenerator("cpu")

    @classmethod
    def get_rng_state(cls):
        return cls.state

    @classmethod
    def set_rng_state(cls, state):
        cls.state = state


class FakeTorch:
    cuda = SimpleNamespace(is_available=lambda: False)
    backends = SimpleNamespace(mps=SimpleNamespace(is_available=lambda: False))
    Generator = FakeGenerator
    random = FakeRandom
    float32 = "float32"

    @staticmethod
    def inference_mode():
        return nullcontext()

    @staticmethod
    def ones_like(value):
        return FakeTensor(np.ones_like(value.values))


def test_transformers_backend_with_preloaded_model(monkeypatch) -> None:
    monkeypatch.setitem(__import__("sys").modules, "torch", FakeTorch)
    model = FakeModel()
    backend = TransformersBackend(
        TransformersConfig(
            model="local",
            capture_hidden_state=True,
            local_files_only=True,
        ),
        model=model,
        tokenizer=FakeTokenizer(),
        torch_module=FakeTorch,
    )
    output = backend._generate_sync(
        InferenceRequest("p", "question", system_prompt="system"),
        GenerationConfig(max_new_tokens=2, seed=4),
    )
    assert output.text == "generated"
    assert len(output.token_logprobs) == 2
    assert output.hidden_state is not None
    assert output.hidden_state.shape == (3,)
    assert model.device == "cpu"
    assert model.evaluated
    assert model.generation["output_logits"] is True
    assert "output_scores" not in model.generation
    assert "generator" not in model.generation
    assert FakeRandom.default_generator.seed == 4
    assert FakeRandom.state == "initial"
    async_output = asyncio.run(
        backend.generate(
            InferenceRequest("p", "question"),
            GenerationConfig(max_new_tokens=2),
        )
    )
    assert async_output.text == "generated"
    assert asyncio.run(backend.close()) is None


def test_transformers_statistics_and_config_validation() -> None:
    logprob, entropy, margin = _numpy_token_statistics(
        np.asarray([0.0, 1.0, 2.0]),
        2,
    )
    assert logprob < 0
    assert entropy > 0
    assert 0 < margin < 1
    with pytest.raises(ValidationError):
        TransformersConfig(model="", dtype="auto")
    with pytest.raises(ValidationError):
        TransformersConfig(model="x", hidden_state_pooling="bad")
    with pytest.raises(ValidationError):
        TransformersConfig(model="x", dtype="invalid")
    with pytest.raises(ValidationError):
        TransformersBackend(
            TransformersConfig(model="x"),
            model=FakeModel(),
            tokenizer=None,
            torch_module=FakeTorch,
        )
    with pytest.raises(Exception, match="logits"):
        _numpy_token_statistics(np.asarray([np.nan, 1.0]), 0)
    with pytest.raises(Exception, match="vocabulary"):
        _numpy_token_statistics(np.asarray([0.0, 1.0]), 3)


def test_transformers_backend_rejects_nonportable_stop(monkeypatch) -> None:
    monkeypatch.setitem(__import__("sys").modules, "torch", FakeTorch)
    backend = TransformersBackend(
        TransformersConfig(model="local"),
        model=FakeModel(),
        tokenizer=FakeTokenizer(),
        torch_module=FakeTorch,
    )
    with pytest.raises(Exception, match="stop sequences"):
        backend._generate_sync(
            InferenceRequest("p", "question"),
            GenerationConfig(stop=("END",)),
        )


def test_transformers_backend_loads_safe_pretrained_components(monkeypatch) -> None:
    calls = {}

    class TokenizerFactory:
        @staticmethod
        def from_pretrained(model, **kwargs):
            calls["tokenizer"] = (model, kwargs)
            return FakeTokenizer()

    class ModelFactory:
        @staticmethod
        def from_pretrained(model, **kwargs):
            calls["model"] = (model, kwargs)
            return FakeModel()

    fake_transformers = SimpleNamespace(
        AutoTokenizer=TokenizerFactory,
        AutoModelForCausalLM=ModelFactory,
    )
    monkeypatch.setitem(__import__("sys").modules, "torch", FakeTorch)
    monkeypatch.setitem(__import__("sys").modules, "transformers", fake_transformers)
    backend = TransformersBackend(
        TransformersConfig(
            model="local-model",
            revision="commit-sha",
            dtype="float32",
            local_files_only=False,
        ),
        torch_module=FakeTorch,
    )
    assert backend.name == "transformers"
    assert calls["tokenizer"][1] == {
        "local_files_only": False,
        "trust_remote_code": False,
        "revision": "commit-sha",
    }
    assert calls["model"][1]["use_safetensors"] is True
    assert calls["model"][1]["torch_dtype"] == "float32"

    TransformersBackend(
        TransformersConfig(model="local-model"),
        torch_module=FakeTorch,
    )
    assert calls["model"][1]["torch_dtype"] == "auto"


def test_transformers_backend_falls_back_without_chat_template(monkeypatch) -> None:
    class BaseTokenizer(FakeTokenizer):
        chat_template = None

        def apply_chat_template(self, messages, *, tokenize, add_generation_prompt):
            raise ValueError("no chat template")

    monkeypatch.setitem(__import__("sys").modules, "torch", FakeTorch)
    backend = TransformersBackend(
        TransformersConfig(model="local"),
        model=FakeModel(),
        tokenizer=BaseTokenizer(),
        torch_module=FakeTorch,
    )
    assert backend._format_prompt(InferenceRequest("p", "question")) == ("question", False)


def test_transformers_cancellation_waits_for_worker_and_close(monkeypatch) -> None:
    started = threading.Event()
    release = threading.Event()

    class SlowModel(FakeModel):
        def generate(self, **kwargs):
            started.set()
            release.wait(timeout=5)
            return super().generate(**kwargs)

    async def scenario() -> None:
        backend = TransformersBackend(
            TransformersConfig(model="local"),
            model=SlowModel(),
            tokenizer=FakeTokenizer(),
            torch_module=FakeTorch,
        )
        generation = asyncio.create_task(
            backend.generate(InferenceRequest("p", "question"), GenerationConfig())
        )
        assert await asyncio.to_thread(started.wait, 1)
        generation.cancel()
        close = asyncio.create_task(backend.close())
        await asyncio.sleep(0.01)
        assert not generation.done()
        assert not close.done()
        release.set()
        with pytest.raises(asyncio.CancelledError):
            await generation
        await close

    monkeypatch.setitem(__import__("sys").modules, "torch", FakeTorch)
    asyncio.run(scenario())
