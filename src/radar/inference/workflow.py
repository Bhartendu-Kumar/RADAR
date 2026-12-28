"""One-command inference collection orchestration."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

from radar.errors import ArtifactError
from radar.inference.backends import GoogleConfig, OpenAICompatibleConfig, TransformersConfig
from radar.inference.config import (
    CollectionConfig,
    build_backend,
    build_feature_extractors,
    build_score_extractor,
)
from radar.inference.io import read_prompt_jsonl, write_observations_csv
from radar.inference.runner import run_collection


@dataclass(frozen=True, slots=True)
class CollectionResult:
    output_path: Path
    summary: dict[str, Any]


async def execute_collection(config: CollectionConfig) -> CollectionResult:
    if config.output_path.exists():
        raise ArtifactError(f"refusing to overwrite collection output: {config.output_path}")
    requests = read_prompt_jsonl(config.input_path)
    backend = build_backend(config.backend)
    observations = await run_collection(
        requests,
        backend=backend,
        generation=config.generation,
        score_extractor=build_score_extractor(config.signals),
        feature_extractors=build_feature_extractors(config.signals),
        settings=config.collection,
    )
    write_observations_csv(config.output_path, observations)
    feature_count = len(observations[0].features)
    provider = (
        config.backend.provider
        if isinstance(config.backend, (OpenAICompatibleConfig, GoogleConfig))
        else backend.name
    )
    summary = {
        "schema": "radar-collection-summary-v1",
        "config_sha256": config.source_sha256,
        "backend": backend.name,
        "provider": provider,
        "score_signal": config.signals.score,
        "prompt_count": len(requests),
        "observation_count": len(observations),
        "feature_count": feature_count,
        "response_text_included": config.collection.include_response_text,
        "network_access": (
            not isinstance(config.backend, TransformersConfig)
            or not config.backend.local_files_only
        ),
        "credentials_persisted": False,
    }
    return CollectionResult(output_path=config.output_path, summary=summary)
