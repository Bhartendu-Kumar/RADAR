"""One-command inference collection orchestration."""

from __future__ import annotations

import asyncio
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from radar._version import __version__
from radar.artifacts import atomic_write_json
from radar.errors import ArtifactError, InferenceError
from radar.inference.backends import TransformersConfig
from radar.inference.checkpoint import CheckpointHeader, CollectionCheckpoint, checkpoint_path
from radar.inference.config import (
    CollectionConfig,
    backend_identity,
    build_backend,
    build_feature_extractors,
    build_score_extractor,
    load_collection_config,
)
from radar.inference.io import (
    read_prompt_jsonl_with_fingerprint,
    verify_observations_csv,
    write_observations_csv,
)
from radar.inference.runner import run_collection
from radar.io import fingerprint_file


@dataclass(frozen=True, slots=True)
class CollectionResult:
    output_path: Path
    summary: dict[str, Any]
    manifest_path: Path | None = None


def _manifest_path(output_path: Path) -> Path:
    return output_path.with_name(f"{output_path.name}.manifest.json")


async def execute_collection(
    config: CollectionConfig,
    *,
    resume: bool = False,
    keep_checkpoint: bool = False,
) -> CollectionResult:
    manifest_path = _manifest_path(config.output_path)
    if manifest_path.exists():
        raise ArtifactError(f"refusing to overwrite collection manifest: {manifest_path}")
    recovery_path = checkpoint_path(config.output_path)
    partial_output = config.output_path.exists()
    if partial_output and (not resume or not recovery_path.exists()):
        raise ArtifactError(f"refusing to overwrite collection output: {config.output_path}")
    requests, input_fingerprint = read_prompt_jsonl_with_fingerprint(config.input_path)
    job_count = len(requests) * config.collection.samples_per_prompt
    header = CheckpointHeader(
        package_version=__version__,
        config_sha256=config.source_sha256,
        input_fingerprint=input_fingerprint,
        job_count=job_count,
        samples_per_prompt=config.collection.samples_per_prompt,
        response_text_included=config.collection.include_response_text,
    )
    checkpoint = CollectionCheckpoint.open(
        recovery_path,
        header,
        resume=resume,
        fsync_every=config.collection.checkpoint_interval,
    )
    resumed_count = len(checkpoint.completed)
    if partial_output and resumed_count != job_count:
        checkpoint.close()
        raise ArtifactError(
            "existing collection output cannot be finalized from an incomplete checkpoint"
        )
    output_published = False
    backend_name, provider = backend_identity(config.backend)
    try:
        if resumed_count == job_count:
            observations = tuple(checkpoint.completed[index] for index in range(job_count))
        else:
            backend = build_backend(config.backend)
            backend_name = backend.name
            observations = await run_collection(
                requests,
                backend=backend,
                generation=config.generation,
                score_extractor=build_score_extractor(config.signals),
                feature_extractors=build_feature_extractors(config.signals),
                settings=config.collection,
                completed=dict(checkpoint.completed),
                on_observation=checkpoint.append,
            )
        checkpoint.sync()
        feature_count = len(observations[0].features)
        if partial_output:
            verify_observations_csv(config.output_path, observations)
        else:
            write_observations_csv(config.output_path, observations)
            output_published = True
        output_fingerprint = fingerprint_file(config.output_path)
        collection_manifest = {
            "schema": "radar-collection-manifest-v1",
            "package_version": __version__,
            "created_at": datetime.now(timezone.utc).isoformat(),
            "config_sha256": config.source_sha256,
            "input": input_fingerprint.to_dict(),
            "output": output_fingerprint.to_dict(),
            "backend": backend_name,
            "provider": provider,
            "generation": {
                "max_new_tokens": config.generation.max_new_tokens,
                "temperature": config.generation.temperature,
                "top_p": config.generation.top_p,
                "seed": config.generation.seed,
                "stop": list(config.generation.stop),
            },
            "signals": {
                "score": config.signals.score,
                "token_statistics": config.signals.token_statistics,
                "hidden_projection": config.signals.hidden_projection is not None,
            },
            "prompt_count": len(requests),
            "observation_count": len(observations),
            "resumed_observation_count": resumed_count,
            "feature_count": feature_count,
            "response_text_included": config.collection.include_response_text,
            "network_access": (
                not isinstance(config.backend, TransformersConfig)
                or not config.backend.local_files_only
            ),
            "credentials_persisted": False,
            "checkpoint_retained": keep_checkpoint,
        }
        atomic_write_json(manifest_path, collection_manifest, require_new=True)
    except BaseException:
        checkpoint.close()
        try:
            if output_published:
                config.output_path.unlink()
        except OSError as cleanup_error:
            raise ArtifactError(
                "collection failed and its newly published output could not be removed"
            ) from cleanup_error
        raise
    if keep_checkpoint:
        checkpoint.close()
    else:
        checkpoint.remove()
    summary = {
        "schema": "radar-collection-summary-v1",
        "package_version": __version__,
        "config_sha256": config.source_sha256,
        "input_sha256": input_fingerprint.sha256,
        "output_sha256": output_fingerprint.sha256,
        "backend": backend_name,
        "provider": provider,
        "score_signal": config.signals.score,
        "prompt_count": len(requests),
        "observation_count": len(observations),
        "resumed_observation_count": resumed_count,
        "feature_count": feature_count,
        "response_text_included": config.collection.include_response_text,
        "network_access": collection_manifest["network_access"],
        "credentials_persisted": False,
        "checkpoint_retained": keep_checkpoint,
    }
    return CollectionResult(
        output_path=config.output_path,
        summary=summary,
        manifest_path=manifest_path,
    )


async def collect_async(
    config: str | Path | CollectionConfig,
    *,
    resume: bool = False,
    keep_checkpoint: bool = False,
) -> CollectionResult:
    """Load and execute one collection configuration asynchronously."""

    resolved = load_collection_config(config) if isinstance(config, (str, Path)) else config
    return await execute_collection(
        resolved,
        resume=resume,
        keep_checkpoint=keep_checkpoint,
    )


def collect(
    config: str | Path | CollectionConfig,
    *,
    resume: bool = False,
    keep_checkpoint: bool = False,
) -> CollectionResult:
    """Load and execute one collection configuration from synchronous code."""

    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return asyncio.run(
            collect_async(
                config,
                resume=resume,
                keep_checkpoint=keep_checkpoint,
            )
        )
    raise InferenceError("collect() cannot run inside an event loop; use collect_async()")
