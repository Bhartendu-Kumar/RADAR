from __future__ import annotations

import asyncio
import csv
import json
import os
from math import exp

import numpy as np
import pytest

from radar.errors import ArtifactError, InferenceError, ValidationError
from radar.inference import (
    CollectionSettings,
    GenerationConfig,
    HiddenStateProjectionFeatures,
    InferenceOutput,
    InferenceRequest,
    TokenProbabilityScore,
    TokenStatisticsFeatures,
    VerbalizedConfidenceScore,
    collect_observations,
    read_prompt_jsonl,
    run_collection,
    write_observations_csv,
)
from radar.inference.types import Observation, readonly_hidden_state


class FakeBackend:
    name = "fake"

    def __init__(self) -> None:
        self.closed = False
        self.active = 0
        self.max_active = 0
        self.seeds: list[int | None] = []

    async def generate(
        self,
        request: InferenceRequest,
        config: GenerationConfig,
    ) -> InferenceOutput:
        self.seeds.append(config.seed)
        self.active += 1
        self.max_active = max(self.max_active, self.active)
        await asyncio.sleep(0.001 if request.prompt_id == "second" else 0.002)
        self.active -= 1
        return InferenceOutput(
            text=f"answer:{request.prompt}",
            token_logprobs=(-0.2, -0.4),
            token_entropy_lower_bounds=(0.5, 0.7),
            token_probability_margins=(0.6, 0.4),
        )

    async def close(self) -> None:
        self.closed = True


def test_inference_types_and_signal_extractors_are_validated() -> None:
    config = GenerationConfig(
        max_new_tokens=8,
        temperature=0.3,
        top_p=0.9,
        seed=7,
        stop=("END",),
    )
    assert config.stop == ("END",)
    with pytest.raises(ValidationError):
        GenerationConfig(max_new_tokens=0)
    with pytest.raises(ValidationError):
        InferenceRequest(prompt_id="", prompt="hello")
    with pytest.raises(ValidationError):
        InferenceOutput(text="x", token_logprobs=(0.1,))

    output = InferenceOutput(
        text='{"answer":"ok","confidence":0.75}',
        token_logprobs=(-0.2, -0.4),
        token_entropy_lower_bounds=(0.3, 0.5),
        token_probability_margins=(0.7, 0.4),
        hidden_state=np.asarray([1.0, 2.0, 3.0]),
    )
    assert TokenProbabilityScore().extract(output) == pytest.approx(exp(-0.3))
    assert VerbalizedConfidenceScore().extract(output) == 0.75
    assert dict(TokenStatisticsFeatures().extract(output)) == pytest.approx(
        {
            "mean_token_logprob": -0.3,
            "min_token_logprob": -0.4,
            "mean_token_entropy_lower_bound": 0.4,
            "token_entropy_available": 1.0,
            "mean_token_probability_margin": 0.55,
            "token_probability_margin_available": 1.0,
        }
    )
    missing_optional = dict(
        TokenStatisticsFeatures().extract(InferenceOutput(text="answer", token_logprobs=(-0.2,)))
    )
    assert missing_optional["mean_token_entropy_lower_bound"] == 0.0
    assert missing_optional["token_entropy_available"] == 0.0
    assert missing_optional["mean_token_probability_margin"] == 0.0
    assert missing_optional["token_probability_margin_available"] == 0.0
    projector = HiddenStateProjectionFeatures(dimensions=4, seed=3)
    assert projector.extract(output) == projector.extract(output)
    assert len(projector.extract(output)) == 4
    with pytest.raises(ValueError):
        output.hidden_state[0] = 9.0


def test_signal_extractors_reject_missing_or_invalid_signals() -> None:
    empty = InferenceOutput(text="not-json")
    with pytest.raises(InferenceError, match="log probabilities"):
        TokenProbabilityScore().extract(empty)
    with pytest.raises(InferenceError, match="strict JSON"):
        VerbalizedConfidenceScore().extract(empty)
    with pytest.raises(InferenceError, match="hidden"):
        HiddenStateProjectionFeatures().extract(empty)
    with pytest.raises(InferenceError, match="zero"):
        HiddenStateProjectionFeatures().extract(InferenceOutput(text="", hidden_state=np.zeros(2)))
    with pytest.raises(ValidationError):
        VerbalizedConfidenceScore(field="")
    with pytest.raises(InferenceError, match="missing"):
        VerbalizedConfidenceScore().extract(InferenceOutput(text="{}"))
    with pytest.raises(InferenceError, match=r"\[0, 1\]"):
        VerbalizedConfidenceScore().extract(InferenceOutput(text='{"confidence": true}'))


def test_collection_preserves_order_limits_concurrency_and_closes() -> None:
    requests = (
        InferenceRequest("first", "one"),
        InferenceRequest("second", "two"),
    )
    backend = FakeBackend()
    observations = asyncio.run(
        run_collection(
            requests,
            backend=backend,
            generation=GenerationConfig(seed=10),
            score_extractor=TokenProbabilityScore(),
            feature_extractors=(TokenStatisticsFeatures(),),
            settings=CollectionSettings(samples_per_prompt=2, max_concurrency=2),
        )
    )
    assert [item.answer_id for item in observations] == [
        "first::sample-1",
        "first::sample-2",
        "second::sample-1",
        "second::sample-2",
    ]
    assert backend.max_active == 2
    assert backend.seeds == [10, 11, 10, 11]
    assert backend.closed


def test_collection_rejects_duplicate_prompts_and_features() -> None:
    backend = FakeBackend()
    duplicate = (
        InferenceRequest("same", "one"),
        InferenceRequest("same", "two"),
    )
    with pytest.raises(ValidationError, match="unique"):
        asyncio.run(
            collect_observations(
                duplicate,
                backend=backend,
                generation=GenerationConfig(),
                score_extractor=TokenProbabilityScore(),
            )
        )
    with pytest.raises(ValidationError, match="names"):
        asyncio.run(
            collect_observations(
                (InferenceRequest("one", "one"),),
                backend=backend,
                generation=GenerationConfig(),
                score_extractor=TokenProbabilityScore(),
                feature_extractors=(
                    TokenStatisticsFeatures(),
                    TokenStatisticsFeatures(),
                ),
            )
        )


def test_collection_closes_backend_after_generation_failure() -> None:
    class FailingBackend(FakeBackend):
        async def generate(self, request, config):
            raise InferenceError("backend failed")

    backend = FailingBackend()
    with pytest.raises(InferenceError, match="failed"):
        asyncio.run(
            run_collection(
                (InferenceRequest("one", "one"),),
                backend=backend,
                generation=GenerationConfig(),
                score_extractor=TokenProbabilityScore(),
            )
        )
    assert backend.closed


def test_collection_cancels_other_workers_before_closing() -> None:
    class PartiallyFailingBackend(FakeBackend):
        async def generate(self, request, config):
            self.active += 1
            try:
                if request.prompt_id == "fail":
                    await asyncio.sleep(0)
                    raise InferenceError("backend failed")
                await asyncio.sleep(10)
                return InferenceOutput(text="never", token_logprobs=(-0.1,))
            finally:
                self.active -= 1

    backend = PartiallyFailingBackend()
    with pytest.raises(InferenceError, match="failed"):
        asyncio.run(
            run_collection(
                (
                    InferenceRequest("fail", "one"),
                    InferenceRequest("blocked", "two"),
                ),
                backend=backend,
                generation=GenerationConfig(),
                score_extractor=TokenProbabilityScore(),
                settings=CollectionSettings(max_concurrency=2),
            )
        )
    assert backend.active == 0
    assert backend.closed


def test_collection_rejects_duplicate_feature_outputs() -> None:
    class FirstFeatures:
        name = "first"

        def extract(self, output):
            return (("collision", 1.0),)

    class SecondFeatures:
        name = "second"

        def extract(self, output):
            return (("collision", 2.0),)

    with pytest.raises(InferenceError, match="duplicate"):
        asyncio.run(
            collect_observations(
                (InferenceRequest("one", "one"),),
                backend=FakeBackend(),
                generation=GenerationConfig(),
                score_extractor=TokenProbabilityScore(),
                feature_extractors=(FirstFeatures(), SecondFeatures()),
            )
        )


def test_prompt_jsonl_and_observation_csv_are_strict_and_private(tmp_path) -> None:
    prompts = tmp_path / "prompts.jsonl"
    prompts.write_text(
        "\n".join(
            [
                json.dumps({"prompt_id": "p1", "prompt": "Question one"}),
                json.dumps(
                    {
                        "prompt_id": "p2",
                        "prompt": "Question two",
                        "system_prompt": "Be concise.",
                    }
                ),
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    requests = read_prompt_jsonl(prompts)
    observations = asyncio.run(
        collect_observations(
            requests,
            backend=FakeBackend(),
            generation=GenerationConfig(),
            score_extractor=TokenProbabilityScore(),
            feature_extractors=(TokenStatisticsFeatures(),),
            settings=CollectionSettings(include_response_text=True),
        )
    )
    output = tmp_path / "observations.csv"
    write_observations_csv(output, observations)
    with output.open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    assert [row["prompt_id"] for row in rows] == ["p1", "p2"]
    assert "response" in rows[0]
    assert "mean_token_logprob" in rows[0]
    if os.name == "posix":
        assert output.stat().st_mode & 0o777 == 0o600
    with pytest.raises(ArtifactError):
        write_observations_csv(output, observations)

    prompts.write_text('{"prompt_id":"p","prompt":"x","extra":1}\n', encoding="utf-8")
    with pytest.raises(ValidationError, match="unknown"):
        read_prompt_jsonl(prompts)


@pytest.mark.parametrize(
    "content",
    [
        "",
        "not-json\n",
        "[]\n",
        '{"prompt_id":"p"}\n',
        '{"prompt_id":"p","prompt":"x","system_prompt":1}\n',
        '{"prompt_id":"p","prompt":"x","prompt":"y"}\n',
        '{"prompt_id":"p","prompt":"x","extra":NaN}\n',
    ],
)
def test_prompt_jsonl_rejects_invalid_inputs(tmp_path, content: str) -> None:
    path = tmp_path / "prompts.jsonl"
    path.write_text(content, encoding="utf-8")
    with pytest.raises(ValidationError):
        read_prompt_jsonl(path)


def test_observation_and_output_schema_validation(tmp_path) -> None:
    with pytest.raises(ValidationError, match="score"):
        Observation("p", "a", 2.0)
    with pytest.raises(ValidationError, match="duplicate"):
        Observation("p", "a", 0.5, features=(("x", 1.0), ("x", 2.0)))
    with pytest.raises(ValidationError, match="reserved"):
        Observation("p", "a", 0.5, features=(("score", 1.0),))
    with pytest.raises(ValidationError, match="Boolean"):
        Observation("p", "a", 0.5, features=(("x", True),))
    hidden = readonly_hidden_state([1.0, 2.0])
    assert not hidden.flags.writeable
    with pytest.raises(ValidationError):
        readonly_hidden_state([[1.0]])

    first = Observation("p1", "same", 0.5, features=(("x", 1.0),))
    duplicate = Observation("p2", "same", 0.5, features=(("x", 2.0),))
    with pytest.raises(ValidationError, match="answer_id"):
        write_observations_csv(tmp_path / "duplicate.csv", (first, duplicate))
    mismatched = Observation("p2", "other", 0.5, features=(("y", 2.0),))
    with pytest.raises(ValidationError, match="schema"):
        write_observations_csv(tmp_path / "mismatch.csv", (first, mismatched))
    partial_text = Observation("p2", "other", 0.5, features=(("x", 2.0),))
    with pytest.raises(ValidationError, match="every"):
        write_observations_csv(
            tmp_path / "partial.csv",
            (
                Observation(
                    "p1",
                    "one",
                    0.5,
                    features=(("x", 1.0),),
                    response_text="text",
                ),
                partial_text,
            ),
        )
