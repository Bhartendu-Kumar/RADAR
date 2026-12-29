from __future__ import annotations

import asyncio
import csv
import json
from pathlib import Path

import pytest

from radar.cli import main
from radar.errors import ArtifactError, ConfigurationError
from radar.inference.backends import (
    AnthropicConfig,
    AzureMLConfig,
    AzureOpenAIConfig,
    BedrockConfig,
    GoogleConfig,
    OpenAICompatibleConfig,
    SageMakerConfig,
    TransformersConfig,
    VertexEndpointConfig,
)
from radar.inference.config import (
    build_backend,
    build_feature_extractors,
    build_score_extractor,
    load_collection_config,
)
from radar.inference.signals import TokenProbabilityScore
from radar.inference.types import GenerationConfig, InferenceOutput, InferenceRequest
from radar.inference.workflow import execute_collection


def write_config(tmp_path, backend: str, signals: str = ""):
    path = tmp_path / "collect.yaml"
    signal_text = signals or "  score: token_probability\n  token_statistics: true"
    path.write_text(
        f"""
version: 1
input: prompts.jsonl
output: observations.csv
backend:
{backend}
generation:
  max_new_tokens: 16
  temperature: 0
  top_p: 1
signals:
{signal_text}
collection:
  samples_per_prompt: 2
  max_concurrency: 3
  include_response_text: false
""".lstrip(),
        encoding="utf-8",
    )
    return path


def test_collection_config_loads_openai_and_transformers(tmp_path) -> None:
    openai = load_collection_config(
        write_config(
            tmp_path,
            "  type: openai_compatible\n"
            "  model: hosted-model\n"
            "  base_url: http://localhost:8000/v1\n"
            "  api_key_env: null\n"
            "  send_temperature: false",
        )
    )
    assert isinstance(openai.backend, OpenAICompatibleConfig)
    assert openai.generation.top_p == 1.0
    assert not openai.backend.send_temperature
    assert openai.collection.samples_per_prompt == 2
    assert openai.input_path == tmp_path / "prompts.jsonl"
    assert isinstance(build_score_extractor(openai.signals), TokenProbabilityScore)
    assert len(build_feature_extractors(openai.signals)) == 1
    backend = build_backend(openai.backend)
    assert backend.name == "openai_compatible"
    asyncio.run(backend.close())

    score_only = load_collection_config(
        write_config(
            tmp_path,
            "  type: openai_compatible\n"
            "  model: hosted-model\n"
            "  base_url: http://localhost:8000/v1\n"
            "  api_key_env: null\n"
            "  request_logprobs: false",
            "  score: verbalized_confidence\n  token_statistics: false",
        )
    )
    assert build_feature_extractors(score_only.signals) == ()

    private_cluster = load_collection_config(
        write_config(
            tmp_path,
            "  type: kserve\n"
            "  model: served-model\n"
            "  base_url: http://vllm.radar.svc.cluster.local:8000/v1\n"
            "  api_key_env: null\n"
            "  allow_insecure_http: true\n"
            "  request_logprobs: false",
            "  score: verbalized_confidence\n  token_statistics: false",
        )
    )
    assert isinstance(private_cluster.backend, OpenAICompatibleConfig)
    assert private_cluster.backend.allow_insecure_http

    transformers_path = tmp_path / "transformers.yaml"
    transformers_path.write_text(
        """
version: 1
input: prompts.jsonl
output: observations.csv
backend:
  type: transformers
  model: ./model
  local_files_only: true
  capture_hidden_state: true
signals:
  score: token_probability
  token_statistics: true
  hidden_projection:
    dimensions: 8
    seed: 4
collection:
  max_concurrency: 1
""".lstrip(),
        encoding="utf-8",
    )
    local = load_collection_config(transformers_path)
    assert isinstance(local.backend, TransformersConfig)
    assert local.signals.hidden_projection is not None
    assert local.signals.hidden_projection.dimensions == 8


@pytest.mark.parametrize(
    ("backend", "signals", "expected_type"),
    [
        (
            "  type: groq\n  model: hosted-model",
            "  score: verbalized_confidence\n  token_statistics: false",
            OpenAICompatibleConfig,
        ),
        (
            "  type: together\n  model: hosted-model",
            "  score: token_probability\n  token_statistics: true",
            OpenAICompatibleConfig,
        ),
        (
            "  type: azure_openai\n"
            "  deployment: deployment\n"
            "  endpoint: https://example.openai.azure.com",
            "  score: token_probability\n  token_statistics: true",
            AzureOpenAIConfig,
        ),
        (
            "  type: anthropic\n  model: claude-model",
            "  score: verbalized_confidence\n  token_statistics: false",
            AnthropicConfig,
        ),
        (
            "  type: gemini\n  model: gemini-model",
            "  score: token_probability\n  token_statistics: true",
            GoogleConfig,
        ),
        (
            "  type: vertex_ai\n  model: gemini-model\n  project: project",
            "  score: token_probability\n  token_statistics: true",
            GoogleConfig,
        ),
        (
            "  type: bedrock\n  model: provider.model\n  region: us-east-1",
            "  score: verbalized_confidence\n  token_statistics: false",
            BedrockConfig,
        ),
        (
            "  type: sagemaker\n  endpoint_name: endpoint\n  model: served-model",
            "  score: verbalized_confidence\n  token_statistics: false",
            SageMakerConfig,
        ),
        (
            "  type: azure_ml\n"
            "  endpoint_url: https://endpoint.example.com/score\n"
            "  model: served-model",
            "  score: verbalized_confidence\n  token_statistics: false",
            AzureMLConfig,
        ),
        (
            "  type: vertex_endpoint\n"
            "  endpoint_id: endpoint\n"
            "  project: project\n"
            "  model: served-model",
            "  score: verbalized_confidence\n  token_statistics: false",
            VertexEndpointConfig,
        ),
        (
            "  type: runpod\n"
            "  base_url: https://api.runpod.ai/v2/endpoint/openai/v1\n"
            "  model: served-model",
            "  score: token_probability\n  token_statistics: true",
            OpenAICompatibleConfig,
        ),
    ],
)
def test_collection_config_loads_provider_backends(
    tmp_path,
    backend: str,
    signals: str,
    expected_type,
) -> None:
    config = load_collection_config(write_config(tmp_path, backend, signals))
    assert isinstance(config.backend, expected_type)
    if backend.startswith("  type: groq"):
        assert config.backend.provider == "groq"
        assert config.backend.base_url == "https://api.groq.com/openai/v1"
        assert config.backend.api_key_env == "GROQ_API_KEY"
    if backend.startswith("  type: together"):
        assert config.backend.base_url == "https://api.together.ai/v1"
        assert config.backend.logprob_format == "legacy"
        assert config.backend.request_logprobs
    if backend.startswith("  type: runpod"):
        assert config.backend.api_key_env == "RUNPOD_API_KEY"
        assert config.backend.provider == "runpod"


def test_provider_capabilities_fail_before_network_access(tmp_path) -> None:
    with pytest.raises(ConfigurationError, match="does not expose"):
        load_collection_config(
            write_config(
                tmp_path,
                "  type: groq\n  model: hosted-model\n  request_logprobs: true",
            )
        )

    path = write_config(
        tmp_path,
        "  type: perplexity\n  model: hosted-model",
        "  score: verbalized_confidence\n  token_statistics: false",
    )
    path.write_text(
        path.read_text(encoding="utf-8").replace(
            "  temperature: 0\n",
            "  temperature: 0\n  seed: 1\n",
        ),
        encoding="utf-8",
    )
    with pytest.raises(ConfigurationError, match="seed is not supported"):
        load_collection_config(path)


@pytest.mark.parametrize(
    "backend",
    [
        "  type: gemini\n  model: model\n  project: ignored",
        "  type: vertex_ai\n"
        "  model: model\n"
        "  project: project\n"
        "  base_url: https://ignored.example.com",
    ],
)
def test_google_backends_reject_inapplicable_settings(tmp_path, backend) -> None:
    with pytest.raises(ConfigurationError, match="unknown keys"):
        load_collection_config(write_config(tmp_path, backend))


def test_dynamic_cloud_preset_requires_endpoint_and_loads_headers(tmp_path) -> None:
    with pytest.raises(ConfigurationError, match="requires backend.base_url"):
        load_collection_config(
            write_config(
                tmp_path,
                "  type: modal\n  model: served-model",
                "  score: verbalized_confidence\n  token_statistics: false",
            )
        )

    config = load_collection_config(
        write_config(
            tmp_path,
            "  type: modal\n"
            "  model: served-model\n"
            "  base_url: https://deployment.modal.direct/v1\n"
            "  api_key_env: null\n"
            "  request_logprobs: false\n"
            "  extra_headers_env:\n"
            "    Modal-Key: MODAL_TOKEN_ID\n"
            "    Modal-Secret: MODAL_TOKEN_SECRET",
            "  score: verbalized_confidence\n  token_statistics: false",
        )
    )
    assert isinstance(config.backend, OpenAICompatibleConfig)
    assert config.backend.extra_headers_env == (
        ("Modal-Key", "MODAL_TOKEN_ID"),
        ("Modal-Secret", "MODAL_TOKEN_SECRET"),
    )


def test_public_collection_examples_are_valid() -> None:
    root = Path(__file__).resolve().parents[1]
    example_directory = root / "examples/inference"
    configs = {
        path.name: load_collection_config(path) for path in sorted(example_directory.glob("*.yaml"))
    }
    openai = configs["openai-compatible.yaml"]
    local = configs["transformers.yaml"]
    assert isinstance(openai.backend, OpenAICompatibleConfig)
    assert isinstance(local.backend, TransformersConfig)
    assert isinstance(configs["azure-openai.yaml"].backend, AzureOpenAIConfig)
    assert isinstance(configs["anthropic.yaml"].backend, AnthropicConfig)
    assert isinstance(configs["gemini.yaml"].backend, GoogleConfig)
    assert isinstance(configs["vertex-ai.yaml"].backend, GoogleConfig)
    assert isinstance(configs["bedrock.yaml"].backend, BedrockConfig)
    assert configs["openrouter.yaml"].backend.provider == "openrouter"
    assert configs["vllm.yaml"].backend.provider == "vllm"
    assert openai.output_path == root / "runs/inference/openai-observations.csv"
    assert local.output_path == root / "runs/inference/transformers-observations.csv"
    assert (
        len((root / "examples/inference/prompts.jsonl").read_text(encoding="utf-8").splitlines())
        == 2
    )
    assert (
        len(
            (example_directory / "prompts-confidence.jsonl")
            .read_text(encoding="utf-8")
            .splitlines()
        )
        == 2
    )


@pytest.mark.parametrize(
    ("backend", "signals", "message"),
    [
        (
            "  type: openai_compatible\n"
            "  model: x\n"
            "  base_url: http://localhost:8000/v1\n"
            "  api_key_env: null\n"
            "  request_logprobs: false",
            "  score: token_probability\n  token_statistics: true",
            "request_logprobs",
        ),
        (
            "  type: openai_compatible\n"
            "  model: x\n"
            "  base_url: http://localhost:8000/v1\n"
            "  api_key_env: null",
            "  score: verbalized_confidence\n  token_statistics: false\n  hidden_projection: {}",
            "Transformers",
        ),
        (
            "  type: transformers\n  model: ./model\n  capture_hidden_state: false",
            "  score: token_probability\n  token_statistics: true\n  hidden_projection: {}",
            "capture_hidden_state",
        ),
        (
            "  type: anthropic\n  model: claude-model",
            "  score: token_probability\n  token_statistics: true",
            "does not expose",
        ),
    ],
)
def test_collection_config_rejects_incompatible_signals(
    tmp_path,
    backend: str,
    signals: str,
    message: str,
) -> None:
    with pytest.raises(ConfigurationError, match=message):
        load_collection_config(write_config(tmp_path, backend, signals))


class WorkflowBackend:
    name = "custom-test"

    async def generate(
        self,
        request: InferenceRequest,
        config: GenerationConfig,
    ) -> InferenceOutput:
        return InferenceOutput(
            text="answer",
            token_logprobs=(-0.1,),
            token_entropy_lower_bounds=(0.2,),
            token_probability_margins=(0.8,),
        )

    async def close(self) -> None:
        return None


def test_collect_cli_executes_one_configured_workflow(tmp_path, monkeypatch, capsys) -> None:
    config = write_config(
        tmp_path,
        "  type: openai_compatible\n"
        "  model: hosted-model\n"
        "  base_url: http://localhost:8000/v1\n"
        "  api_key_env: null",
    )
    (tmp_path / "prompts.jsonl").write_text(
        json.dumps({"prompt_id": "p1", "prompt": "question"}) + "\n",
        encoding="utf-8",
    )
    monkeypatch.setattr(
        "radar.inference.workflow.build_backend",
        lambda backend: WorkflowBackend(),
    )
    assert main(["collect", str(config)]) == 0
    result = json.loads(capsys.readouterr().out)
    assert result["summary"]["backend"] == "custom-test"
    assert result["summary"]["observation_count"] == 2
    with (tmp_path / "observations.csv").open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    assert len(rows) == 2
    assert "response" not in rows[0]


@pytest.mark.parametrize(
    ("text", "message"),
    [
        (
            "version: 1\ninput: a\noutput: b\nbackend:\n  type: unknown\n",
            "backend.type",
        ),
        (
            "version: 2\ninput: a\noutput: b\nbackend:\n  type: transformers\n  model: x\n",
            "version",
        ),
        (
            "version: true\ninput: a\noutput: b\nbackend:\n  type: transformers\n  model: x\n",
            "integer 1",
        ),
        (
            "version: 1\ninput: a\noutput: b\nbackend:\n"
            "  type: transformers\n  model: x\ngeneration:\n  stop: END\n",
            "generation.stop",
        ),
        (
            "version: 1\ninput: same.csv\noutput: same.csv\nbackend:\n"
            "  type: transformers\n  model: x\n",
            "distinct",
        ),
        (
            "version: 1\ninput: prompts.jsonl\noutput: output.json\nbackend:\n"
            "  type: transformers\n  model: x\n",
            "csv extension",
        ),
    ],
)
def test_collection_config_rejects_malformed_roots(
    tmp_path,
    text: str,
    message: str,
) -> None:
    path = tmp_path / "invalid.yaml"
    path.write_text(text, encoding="utf-8")
    with pytest.raises(ConfigurationError, match=message):
        load_collection_config(path)


def test_collection_rejects_existing_output_before_backend_creation(
    tmp_path,
    monkeypatch,
) -> None:
    config = load_collection_config(
        write_config(
            tmp_path,
            "  type: openai_compatible\n"
            "  model: hosted-model\n"
            "  base_url: http://localhost:8000/v1\n"
            "  api_key_env: null",
        )
    )
    config.output_path.write_text("existing", encoding="utf-8")
    monkeypatch.setattr(
        "radar.inference.workflow.build_backend",
        lambda backend: pytest.fail("backend must not be constructed"),
    )
    with pytest.raises(ArtifactError, match="overwrite"):
        asyncio.run(execute_collection(config))
