from __future__ import annotations

import asyncio
import csv
import hashlib
import json
import os
import shutil
from pathlib import Path

import numpy as np
import pytest

import radar.inference.workflow as collection_workflow
from radar import (
    ArtifactError,
    RadarDataset,
    RadarPipeline,
    ValidationError,
    calibration_report,
    certify_review_policy,
    compare_runs,
    verify_run,
)
from radar.cli import main
from radar.inference.checkpoint import CheckpointHeader, CollectionCheckpoint
from radar.inference.types import GenerationConfig, InferenceOutput, InferenceRequest, Observation
from radar.inference.workflow import collect_async
from radar.io import InputFingerprint


class _CollectionBackend:
    name = "test-backend"

    def __init__(self, *, fail_on_call: int | None = None) -> None:
        self.fail_on_call = fail_on_call
        self.calls: list[str] = []
        self.closed = False

    async def generate(
        self,
        request: InferenceRequest,
        config: GenerationConfig,
    ) -> InferenceOutput:
        self.calls.append(request.prompt_id)
        if self.fail_on_call == len(self.calls):
            raise RuntimeError("interrupted collection")
        return InferenceOutput(text='{"confidence": 0.75}')

    async def close(self) -> None:
        self.closed = True


def test_review_policy_certifies_only_fixed_low_risk_candidates() -> None:
    dataset = RadarDataset.from_arrays(
        prompt_ids=[f"p-{index}" for index in range(120)],
        scores=np.full(120, 0.8),
        labels=np.ones(120),
    )
    report = certify_review_policy(
        dataset,
        dataset.scores,
        thresholds=(0.5, 0.9),
        review_cost=0.1,
        loss_limit=0.2,
    )
    assert report.certified
    assert report.selected_threshold == 0.5
    assert all(candidate.certified for candidate in report.candidates)
    assert report.to_dict()["schema"] == "radar-policy-report-v1"

    unsafe = RadarDataset.from_arrays(
        prompt_ids=[f"u-{index}" for index in range(120)],
        scores=np.full(120, 0.8),
        labels=np.zeros(120),
    )
    rejected = certify_review_policy(
        unsafe,
        unsafe.scores,
        thresholds=(0.5,),
        review_cost=0.1,
        loss_limit=0.2,
    )
    assert not rejected.certified
    assert rejected.selected_threshold is None


def test_calibration_report_supports_quantiles_auto_bins_and_cluster_intervals() -> None:
    prompt_ids = np.repeat([f"p-{index}" for index in range(20)], 2)
    predictions = np.linspace(0.05, 0.95, 40)
    labels = (predictions >= 0.5).astype(np.float64)
    dataset = RadarDataset.from_arrays(
        prompt_ids=prompt_ids,
        scores=predictions,
        labels=labels,
    )
    quantile = calibration_report(
        dataset,
        predictions,
        bins=5,
        bin_strategy="quantile",
        bootstrap_draws=99,
        bootstrap_seed=11,
    )
    repeated = calibration_report(
        dataset,
        predictions,
        bins=5,
        bin_strategy="quantile",
        bootstrap_draws=99,
        bootstrap_seed=11,
    )
    assert quantile == repeated
    assert quantile["schema"] == "radar-calibration-report-v2"
    assert quantile["realized_bins"] <= 5
    assert quantile["mce"] >= quantile["ece"]
    assert quantile["bootstrap_intervals"]["brier"]["lower"] >= 0.0
    assert all("signed_gap" in row for row in quantile["bins"])

    automatic = calibration_report(dataset, predictions, bin_strategy="cube_root")
    assert automatic["realized_bins"] == 3


def _add_policy_role(config_path: Path) -> None:
    policy_path = config_path.parent / "policy.csv"
    with policy_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=["prompt_id", "answer_id", "score", "label", "probe", "feature"],
        )
        writer.writeheader()
        for index in range(120):
            writer.writerow(
                {
                    "prompt_id": f"policy-p-{index}",
                    "answer_id": f"policy-a-{index}",
                    "score": 0.9,
                    "label": 1.0,
                    "probe": 0.2,
                    "feature": 0.0,
                }
            )
    text = config_path.read_text(encoding="utf-8")
    text = text.replace(
        "  adoption: adoption.csv\n", "  adoption: adoption.csv\n  policy: policy.csv\n"
    )
    text = text.replace(
        "audit:\n",
        "policy:\n  thresholds: [0.1, 0.9]\n  review_cost: 0.1\n  loss_limit: 0.2\naudit:\n",
    )
    text = text.replace(
        "  review_costs: [0.1]\n",
        "  bin_strategy: quantile\n"
        "  bootstrap_draws: 99\n"
        "  bootstrap_seed: 5\n"
        "  review_costs: [0.1]\n",
    )
    config_path.write_text(text, encoding="utf-8")


def test_pipeline_policy_integrity_verification_and_comparison(
    workflow_files,
    tmp_path,
    capsys,
) -> None:
    config_path, output_path = workflow_files
    _add_policy_role(config_path)
    first = RadarPipeline.from_yaml(config_path).run()
    assert first.output_dir == output_path
    assert first.summary["policy_certified"] is True
    assert (output_path / "reports" / "policy.json").is_file()
    assert (output_path / "integrity.json").is_file()

    verification = verify_run(output_path)
    assert verification.file_count >= 10
    assert verification.private_permissions

    second_path = tmp_path / "second-run"
    RadarPipeline.from_yaml(config_path).run(output_dir=second_path)
    comparison = compare_runs(output_path, second_path)
    assert comparison["schema"] == "radar-run-comparison-v1"
    assert comparison["compatible"] is True
    assert all(comparison["input_matches"].values())
    assert comparison["calibration_deltas"]["audit_selected"]["brier"] == pytest.approx(0.0)
    assert main(["verify", str(output_path)]) == 0
    assert json.loads(capsys.readouterr().out)["valid"] is True
    assert main(["compare", str(output_path), str(second_path)]) == 0
    assert json.loads(capsys.readouterr().out)["schema"] == "radar-run-comparison-v1"

    summary = output_path / "summary.json"
    summary.write_text(summary.read_text(encoding="utf-8") + " ", encoding="utf-8")
    with pytest.raises(ArtifactError, match="integrity"):
        verify_run(output_path)


def _rewrite_artifact(run: Path, relative: str, payload: object) -> None:
    artifact = run / relative
    artifact.write_text(
        json.dumps(payload, allow_nan=False, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    artifact.chmod(0o600)
    integrity_path = run / "integrity.json"
    integrity = json.loads(integrity_path.read_text(encoding="utf-8"))
    raw = artifact.read_bytes()
    record = next(item for item in integrity["files"] if item["path"] == relative)
    record["bytes"] = len(raw)
    record["sha256"] = hashlib.sha256(raw).hexdigest()
    integrity_path.write_text(
        json.dumps(integrity, allow_nan=False, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    integrity_path.chmod(0o600)


def test_run_verifier_rejects_untrusted_structure_and_semantics(workflow_files, tmp_path) -> None:
    config_path, output_path = workflow_files
    RadarPipeline.from_yaml(config_path).run()

    unexpected = tmp_path / "unexpected"
    shutil.copytree(output_path, unexpected)
    (unexpected / "extra.json").write_text("{}\n", encoding="utf-8")
    (unexpected / "extra.json").chmod(0o600)
    with pytest.raises(ArtifactError, match="artifact set"):
        verify_run(unexpected)

    if os.name == "posix":
        public = tmp_path / "public"
        shutil.copytree(output_path, public)
        (public / "summary.json").chmod(0o644)
        with pytest.raises(ArtifactError, match="outside its owner"):
            verify_run(public)

        linked = tmp_path / "linked"
        linked.symlink_to(output_path, target_is_directory=True)
        with pytest.raises(ArtifactError, match="symbolic"):
            verify_run(linked)

    bad_manifest = tmp_path / "bad-manifest"
    shutil.copytree(output_path, bad_manifest)
    manifest = json.loads((bad_manifest / "manifest.json").read_text(encoding="utf-8"))
    manifest["schema"] = "unknown"
    _rewrite_artifact(bad_manifest, "manifest.json", manifest)
    with pytest.raises(ArtifactError, match="manifest schema"):
        verify_run(bad_manifest)

    bad_model = tmp_path / "bad-model"
    shutil.copytree(output_path, bad_model)
    _rewrite_artifact(
        bad_model,
        "models/selected.json",
        {"schema": "unknown", "model_type": "unknown"},
    )
    with pytest.raises(ArtifactError, match="serialized model"):
        verify_run(bad_model)

    bad_calibration = tmp_path / "bad-calibration"
    shutil.copytree(output_path, bad_calibration)
    calibration = json.loads(
        (bad_calibration / "reports" / "calibration.json").read_text(encoding="utf-8")
    )
    calibration["audit_selected"]["schema"] = "unknown"
    _rewrite_artifact(bad_calibration, "reports/calibration.json", calibration)
    with pytest.raises(ArtifactError, match="calibration schema"):
        verify_run(bad_calibration)


def _checkpoint_header() -> CheckpointHeader:
    return CheckpointHeader(
        package_version="0.6.0",
        config_sha256="a" * 64,
        input_fingerprint=InputFingerprint(sha256="b" * 64, size_bytes=10),
        job_count=2,
        samples_per_prompt=1,
        response_text_included=False,
    )


def test_checkpoint_recovers_trailing_write_and_rejects_unsafe_reuse(tmp_path) -> None:
    path = tmp_path / "checkpoint.jsonl"
    header = _checkpoint_header()
    first = Observation("p1", "p1::sample-1", 0.5)
    checkpoint = CollectionCheckpoint.open(path, header, resume=False, fsync_every=2)
    checkpoint.append(0, first)
    with pytest.raises(ArtifactError, match="already contains"):
        checkpoint.append(0, first)
    checkpoint.close()
    checkpoint.close()

    with pytest.raises(ArtifactError, match="--resume"):
        CollectionCheckpoint.open(path, header, resume=False, fsync_every=1)

    with path.open("ab") as handle:
        handle.write(b'{"type":')
    resumed = CollectionCheckpoint.open(path, header, resume=True, fsync_every=1)
    assert resumed.completed == {0: first}
    resumed.append(1, Observation("p2", "p2::sample-1", 0.6))
    resumed.close()

    raw = path.read_bytes()
    path.write_bytes(raw.rstrip(b"\n"))
    path.chmod(0o600)
    unterminated = CollectionCheckpoint.open(path, header, resume=True, fsync_every=1)
    assert set(unterminated.completed) == {0, 1}
    unterminated.close()

    linked = tmp_path / "linked-checkpoint.jsonl"
    linked.symlink_to(path)
    with pytest.raises(ArtifactError, match="symbolic"):
        CollectionCheckpoint.open(linked, header, resume=True, fsync_every=1)

    if os.name == "posix":
        path.chmod(0o644)
        with pytest.raises(ArtifactError, match="only to its owner"):
            CollectionCheckpoint.open(path, header, resume=True, fsync_every=1)


@pytest.mark.parametrize(
    "record",
    [
        [],
        {"type": "wrong"},
        {
            "type": "observation",
            "job_index": 9,
            "prompt_id": "p",
            "answer_id": "a",
            "score": 0.5,
            "features": [],
            "response_text": None,
        },
        {
            "type": "observation",
            "job_index": 0,
            "prompt_id": "p",
            "answer_id": "a",
            "score": 0.5,
            "features": "invalid",
            "response_text": None,
        },
        {
            "type": "observation",
            "job_index": 0,
            "prompt_id": "",
            "answer_id": "a",
            "score": 0.5,
            "features": [],
            "response_text": None,
        },
    ],
)
def test_checkpoint_rejects_invalid_records(tmp_path, record) -> None:
    path = tmp_path / "invalid.jsonl"
    path.write_text(
        json.dumps(_checkpoint_header().to_dict()) + "\n" + json.dumps(record) + "\n",
        encoding="utf-8",
    )
    path.chmod(0o600)
    with pytest.raises(ValidationError):
        CollectionCheckpoint.open(
            path,
            _checkpoint_header(),
            resume=True,
            fsync_every=1,
        )


def test_checkpoint_rejects_duplicate_json_keys(tmp_path) -> None:
    path = tmp_path / "duplicate.jsonl"
    path.write_text(
        json.dumps(_checkpoint_header().to_dict())
        + "\n"
        + '{"type":"observation","job_index":0,"job_index":1}\n',
        encoding="utf-8",
    )
    path.chmod(0o600)
    with pytest.raises(ValidationError, match="strict UTF-8 JSON"):
        CollectionCheckpoint.open(path, _checkpoint_header(), resume=True, fsync_every=1)


def _collection_config(tmp_path: Path) -> Path:
    prompts = tmp_path / "prompts.jsonl"
    prompts.write_text(
        "".join(
            json.dumps({"prompt_id": f"p{index}", "prompt": f"question {index}"}) + "\n"
            for index in range(3)
        ),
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
  api_key_env: null
  request_logprobs: false
signals:
  score: verbalized_confidence
  token_statistics: false
collection:
  max_concurrency: 1
  checkpoint_interval: 1
""".lstrip(),
        encoding="utf-8",
    )
    return config


def test_collection_resumes_exact_checkpoint_and_writes_private_manifest(
    tmp_path,
    monkeypatch,
) -> None:
    config = _collection_config(tmp_path)
    interrupted = _CollectionBackend(fail_on_call=2)
    resumed = _CollectionBackend()
    backends = iter((interrupted, resumed))
    monkeypatch.setattr(collection_workflow, "build_backend", lambda _: next(backends))

    with pytest.raises(RuntimeError, match="interrupted"):
        asyncio.run(collect_async(config))
    checkpoint = tmp_path / "observations.csv.checkpoint.jsonl"
    assert checkpoint.is_file()
    assert interrupted.closed

    result = asyncio.run(collect_async(config, resume=True))
    assert result.summary["resumed_observation_count"] == 1
    assert resumed.calls == ["p1", "p2"]
    assert resumed.closed
    assert not checkpoint.exists()
    assert result.manifest_path == tmp_path / "observations.csv.manifest.json"
    manifest = json.loads(result.manifest_path.read_text(encoding="utf-8"))
    assert manifest["schema"] == "radar-collection-manifest-v1"
    assert manifest["credentials_persisted"] is False
    assert manifest["response_text_included"] is False
    output_bytes = result.output_path.read_bytes()
    assert manifest["output"] == {
        "bytes": len(output_bytes),
        "sha256": hashlib.sha256(output_bytes).hexdigest(),
    }
    assert "response" not in output_bytes.decode("utf-8").splitlines()[0]
    if os.name == "posix":
        assert result.output_path.stat().st_mode & 0o077 == 0
        assert result.manifest_path.stat().st_mode & 0o077 == 0


def test_collection_checkpoint_rejects_changed_input(tmp_path, monkeypatch) -> None:
    config = _collection_config(tmp_path)
    interrupted = _CollectionBackend(fail_on_call=2)
    monkeypatch.setattr(collection_workflow, "build_backend", lambda _: interrupted)
    with pytest.raises(RuntimeError):
        asyncio.run(collect_async(config))
    prompts = tmp_path / "prompts.jsonl"
    prompts.write_text(
        prompts.read_text(encoding="utf-8")
        + json.dumps({"prompt_id": "new", "prompt": "new question"})
        + "\n",
        encoding="utf-8",
    )
    with pytest.raises(ValidationError, match="does not match"):
        asyncio.run(collect_async(config, resume=True))


def test_collection_resume_finalizes_exact_partial_publication(tmp_path, monkeypatch) -> None:
    config = _collection_config(tmp_path)
    initial = _CollectionBackend()
    invalid_recovery = _CollectionBackend()
    recovery = _CollectionBackend()
    backends = iter((initial, invalid_recovery, recovery))
    built: list[_CollectionBackend] = []

    def build_backend(_):
        backend = next(backends)
        built.append(backend)
        return backend

    monkeypatch.setattr(collection_workflow, "build_backend", build_backend)

    completed = asyncio.run(collect_async(config, keep_checkpoint=True))
    checkpoint = tmp_path / "observations.csv.checkpoint.jsonl"
    assert checkpoint.is_file()
    original_output = completed.output_path.read_bytes()
    assert completed.manifest_path is not None
    completed.manifest_path.unlink()

    completed.output_path.write_text("not the completed output\n", encoding="utf-8")
    completed.output_path.chmod(0o600)
    with pytest.raises(ArtifactError, match="existing collection output"):
        asyncio.run(collect_async(config, resume=True))
    assert invalid_recovery.calls == []
    assert checkpoint.is_file()

    completed.output_path.write_bytes(original_output)
    completed.output_path.chmod(0o600)
    finalized = asyncio.run(collect_async(config, resume=True))
    assert recovery.calls == []
    assert built == [initial]
    assert finalized.summary["resumed_observation_count"] == 3
    assert finalized.manifest_path is not None and finalized.manifest_path.is_file()
    assert not checkpoint.exists()
