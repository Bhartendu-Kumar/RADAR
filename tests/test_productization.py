from __future__ import annotations

import asyncio
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

import radar.inference.workflow as workflow
from radar import (
    ArtifactError,
    ConfigurationError,
    DemoSizes,
    ValidationError,
    collect,
    create_demo_project,
    doctor,
    run_demo,
)
from radar.artifacts import atomic_write_text
from radar.cli import main
from radar.errors import InferenceError
from radar.inference.config import backend_identity, load_collection_config
from radar.inference.providers import provider_status_catalog
from radar.inference.workflow import CollectionResult


def test_error_codes_are_stable_and_serializable() -> None:
    error = ConfigurationError("invalid configuration")
    assert error.to_dict() == {
        "code": "configuration_error",
        "message": "invalid configuration",
        "type": "ConfigurationError",
    }


def test_provider_status_and_filtered_table(capsys) -> None:
    records = provider_status_catalog()
    openai = next(record for record in records if record["type"] == "openai")
    assert openai["extra"] == "openai-compatible"
    assert isinstance(openai["installed"], bool)
    assert isinstance(openai["missing_modules"], tuple)

    assert main(["providers", "--provider", "openai", "--format", "table"]) == 0
    table = capsys.readouterr().out
    assert "OpenAI" in table
    assert "OpenRouter" not in table


def test_doctor_checks_collection_credentials_and_input(tmp_path, monkeypatch, capsys) -> None:
    (tmp_path / "prompts.jsonl").write_text(
        json.dumps({"prompt_id": "p1", "prompt": "Return JSON."}) + "\n",
        encoding="utf-8",
    )
    config = tmp_path / "collect.yaml"
    config.write_text(
        """
version: 1
input: prompts.jsonl
output: observations.csv
backend:
  type: openai_compatible
  model: test-model
  base_url: http://localhost:8000/v1
  api_key_env: RADAR_DOCTOR_TEST_KEY
  organization_env: RADAR_DOCTOR_TEST_ORG
  request_logprobs: false
signals:
  score: verbalized_confidence
  token_statistics: false
""".lstrip(),
        encoding="utf-8",
    )
    missing = doctor(config)
    assert not missing.ready
    assert any(
        check.name == "environment:RADAR_DOCTOR_TEST_KEY" and check.status == "error"
        for check in missing.checks
    )

    monkeypatch.setenv("RADAR_DOCTOR_TEST_KEY", "runtime-only")
    monkeypatch.setenv("RADAR_DOCTOR_TEST_ORG", "organization")
    ready = doctor(config)
    assert ready.ready
    assert main(["doctor", str(config), "--format", "json"]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["schema"] == "radar-doctor-report-v1"
    assert payload["ready"] is True
    assert "runtime-only" not in json.dumps(payload)
    assert "organization" not in json.dumps(payload)

    (tmp_path / "observations.csv").write_text("existing", encoding="utf-8")
    blocked = doctor(config)
    assert any(check.name == "output" and check.status == "error" for check in blocked.checks)
    (tmp_path / "prompts.jsonl").unlink()
    invalid_input = doctor(config)
    assert any(check.name == "input" and check.status == "error" for check in invalid_input.checks)


def test_doctor_checks_pipeline_data_and_output(workflow_files) -> None:
    config, output = workflow_files
    report = doctor(config)
    assert report.ready
    assert any(check.name == "data" and check.status == "pass" for check in report.checks)

    output.mkdir()
    blocked = doctor(config)
    assert not blocked.ready
    assert any(check.name == "output" and check.status == "error" for check in blocked.checks)

    (config.parent / "adoption.csv").unlink()
    invalid_data = doctor(config)
    assert any(check.name == "data" and check.status == "error" for check in invalid_data.checks)


def test_doctor_covers_all_public_collection_examples(monkeypatch) -> None:
    for name in (
        "ANTHROPIC_API_KEY",
        "AZUREML_ENDPOINT_CREDENTIAL",
        "AZURE_OPENAI_API_KEY",
        "BASETEN_API_KEY",
        "COREWEAVE_API_KEY",
        "DATABRICKS_TOKEN",
        "GEMINI_API_KEY",
        "GOOGLE_OAUTH_ACCESS_TOKEN",
        "HF_TOKEN",
        "MODAL_TOKEN_ID",
        "MODAL_TOKEN_SECRET",
        "OPENAI_API_KEY",
        "OPENROUTER_API_KEY",
        "RUNPOD_API_KEY",
    ):
        monkeypatch.setenv(name, "super-secret-value-9283")
    examples = Path(__file__).resolve().parents[1] / "examples" / "inference"
    for config in sorted(examples.glob("*.yaml")):
        report = doctor(config)
        assert report.kind == "collection", config.name
        assert any(
            check.name == "configuration" and check.status == "pass" for check in report.checks
        ), config.name
        assert not any("super-secret-value-9283" in check.message for check in report.checks)
        backend_name, provider = backend_identity(load_collection_config(config).backend)
        assert backend_name
        assert provider
    private_cluster = doctor(examples / "private-kubernetes.yaml")
    assert any(
        check.name == "transport" and check.status == "warning" for check in private_cluster.checks
    )


def test_doctor_reports_invalid_configuration(tmp_path) -> None:
    report = doctor(tmp_path / "missing.yaml")
    assert report.kind == "unknown"
    assert not report.ready


def test_doctor_rejects_missing_local_transformers_path(tmp_path) -> None:
    (tmp_path / "prompts.jsonl").write_text(
        json.dumps({"prompt_id": "p1", "prompt": "hello"}) + "\n",
        encoding="utf-8",
    )
    config = tmp_path / "transformers.yaml"
    config.write_text(
        """
version: 1
input: prompts.jsonl
output: observations.csv
backend:
  type: transformers
  model: /definitely/missing/radar-model
  local_files_only: true
signals:
  score: token_probability
  token_statistics: true
""".lstrip(),
        encoding="utf-8",
    )
    report = doctor(config)
    assert any(check.name == "model" and check.status == "error" for check in report.checks)


def test_demo_is_packaged_repeatable_and_private(tmp_path) -> None:
    destination = tmp_path / "demo"
    result = run_demo(destination, quick=True)
    assert result.project_dir == destination
    assert result.config_path.is_file()
    assert result.run.output_dir == destination / "run"
    assert (destination / "run" / "summary.json").is_file()
    assert result.run.summary["schema"] == "radar-run-summary-v1"
    if os.name == "posix":
        assert result.config_path.stat().st_mode & 0o077 == 0

    with pytest.raises(ArtifactError, match="refusing to overwrite"):
        create_demo_project(destination)

    with pytest.raises(ValidationError, match="bootstrap_draws"):
        DemoSizes(bootstrap_draws=10)
    with pytest.raises(ArtifactError, match="seed"):
        create_demo_project(tmp_path / "invalid", seed=-1)


def test_collect_sync_facade_rejects_async_context() -> None:
    async def exercise() -> None:
        with pytest.raises(InferenceError, match="collect_async"):
            collect("unused.yaml")

    asyncio.run(exercise())


def test_collect_sync_facade_executes_async_entrypoint(monkeypatch, tmp_path) -> None:
    expected = CollectionResult(tmp_path / "output.csv", {"schema": "test"})

    async def fake_collect(config, *, resume=False, keep_checkpoint=False):
        assert config == "collect.yaml"
        assert not resume
        assert not keep_checkpoint
        return expected

    monkeypatch.setattr(workflow, "collect_async", fake_collect)
    assert workflow.collect("collect.yaml") is expected


def test_cli_json_errors(tmp_path, capsys) -> None:
    assert main(["--json-errors", "validate", str(tmp_path / "missing.yaml")]) == 2
    payload = json.loads(capsys.readouterr().err)
    assert payload["error"]["code"] == "configuration_error"


def test_python_module_entrypoint() -> None:
    result = subprocess.run(
        [sys.executable, "-m", "radar", "--version"],
        check=True,
        capture_output=True,
        text=True,
    )
    assert result.stdout.strip()


def test_atomic_text_writer_validates_text(tmp_path) -> None:
    with pytest.raises(TypeError, match="string"):
        atomic_write_text(tmp_path / "value.txt", 1)  # type: ignore[arg-type]
