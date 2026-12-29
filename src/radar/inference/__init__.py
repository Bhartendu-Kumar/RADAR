"""Opt-in inference collection for open, hosted, and custom language models."""

from radar.inference.config import (
    CollectionConfig,
    SignalConfig,
    load_collection_config,
)
from radar.inference.io import read_prompt_jsonl, write_observations_csv
from radar.inference.protocols import FeatureExtractor, InferenceBackend, ScoreExtractor
from radar.inference.providers import provider_catalog, provider_status_catalog
from radar.inference.runner import CollectionSettings, collect_observations, run_collection
from radar.inference.signals import (
    HiddenStateProjectionFeatures,
    TokenProbabilityScore,
    TokenStatisticsFeatures,
    VerbalizedConfidenceScore,
)
from radar.inference.types import (
    GenerationConfig,
    InferenceOutput,
    InferenceRequest,
    Observation,
)
from radar.inference.workflow import CollectionResult, collect, collect_async, execute_collection

__all__ = [
    "CollectionConfig",
    "CollectionResult",
    "CollectionSettings",
    "FeatureExtractor",
    "GenerationConfig",
    "HiddenStateProjectionFeatures",
    "InferenceBackend",
    "InferenceOutput",
    "InferenceRequest",
    "Observation",
    "ScoreExtractor",
    "SignalConfig",
    "TokenProbabilityScore",
    "TokenStatisticsFeatures",
    "VerbalizedConfidenceScore",
    "collect_observations",
    "collect",
    "collect_async",
    "execute_collection",
    "load_collection_config",
    "read_prompt_jsonl",
    "provider_catalog",
    "provider_status_catalog",
    "run_collection",
    "write_observations_csv",
]
