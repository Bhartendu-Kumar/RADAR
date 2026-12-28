"""Deterministic asynchronous collection into the RADAR tabular contract."""

from __future__ import annotations

import asyncio
from dataclasses import dataclass, replace

from radar.errors import InferenceError, ValidationError
from radar.inference.protocols import FeatureExtractor, InferenceBackend, ScoreExtractor
from radar.inference.types import GenerationConfig, InferenceRequest, Observation


@dataclass(frozen=True, slots=True)
class CollectionSettings:
    samples_per_prompt: int = 1
    max_concurrency: int = 4
    include_response_text: bool = True

    def __post_init__(self) -> None:
        if (
            isinstance(self.samples_per_prompt, bool)
            or not isinstance(self.samples_per_prompt, int)
            or not 1 <= self.samples_per_prompt <= 128
        ):
            raise ValidationError("samples_per_prompt must be an integer between 1 and 128")
        if (
            isinstance(self.max_concurrency, bool)
            or not isinstance(self.max_concurrency, int)
            or not 1 <= self.max_concurrency <= 1024
        ):
            raise ValidationError("max_concurrency must be an integer between 1 and 1024")
        if not isinstance(self.include_response_text, bool):
            raise ValidationError("include_response_text must be Boolean")


async def collect_observations(
    requests: tuple[InferenceRequest, ...],
    *,
    backend: InferenceBackend,
    generation: GenerationConfig,
    score_extractor: ScoreExtractor,
    feature_extractors: tuple[FeatureExtractor, ...] = (),
    settings: CollectionSettings | None = None,
) -> tuple[Observation, ...]:
    """Collect outputs concurrently while preserving declared prompt/sample order."""

    if not requests:
        raise ValidationError("collection requires at least one inference request")
    prompt_ids = [request.prompt_id for request in requests]
    if len(set(prompt_ids)) != len(prompt_ids):
        raise ValidationError("input prompt_id values must be unique")
    extractor_names = [extractor.name for extractor in feature_extractors]
    if len(set(extractor_names)) != len(extractor_names):
        raise ValidationError("feature extractor names must be unique")
    options = CollectionSettings() if settings is None else settings

    async def collect_one(request: InferenceRequest, sample_index: int) -> Observation:
        sample_generation = (
            generation
            if generation.seed is None
            else replace(generation, seed=generation.seed + sample_index)
        )
        output = await backend.generate(request, sample_generation)
        score = score_extractor.extract(output)
        features: list[tuple[str, float]] = []
        observed_names: set[str] = set()
        for extractor in feature_extractors:
            for name, value in extractor.extract(output):
                if name in observed_names:
                    raise InferenceError(f"feature extractors produced duplicate feature {name!r}")
                observed_names.add(name)
                features.append((name, value))
        return Observation(
            prompt_id=request.prompt_id,
            answer_id=f"{request.prompt_id}::sample-{sample_index + 1}",
            score=score,
            features=tuple(features),
            response_text=output.text if options.include_response_text else None,
        )

    job_count = len(requests) * options.samples_per_prompt
    results: list[Observation | None] = [None] * job_count
    next_job = 0

    async def worker() -> None:
        nonlocal next_job
        while next_job < job_count:
            job_index = next_job
            next_job += 1
            request_index, sample_index = divmod(job_index, options.samples_per_prompt)
            results[job_index] = await collect_one(requests[request_index], sample_index)

    tasks = [asyncio.create_task(worker()) for _ in range(min(options.max_concurrency, job_count))]
    try:
        await asyncio.gather(*tasks)
    except BaseException:
        for task in tasks:
            if not task.done():
                task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
        raise
    if any(result is None for result in results):
        raise InferenceError("collection ended before every inference job completed")
    return tuple(result for result in results if result is not None)


async def run_collection(
    requests: tuple[InferenceRequest, ...],
    *,
    backend: InferenceBackend,
    generation: GenerationConfig,
    score_extractor: ScoreExtractor,
    feature_extractors: tuple[FeatureExtractor, ...] = (),
    settings: CollectionSettings | None = None,
) -> tuple[Observation, ...]:
    """Collect observations and always release backend resources."""

    try:
        return await collect_observations(
            requests,
            backend=backend,
            generation=generation,
            score_extractor=score_extractor,
            feature_extractors=feature_extractors,
            settings=settings,
        )
    finally:
        await backend.close()
