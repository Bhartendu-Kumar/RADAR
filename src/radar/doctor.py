"""Offline configuration and environment diagnostics."""

from __future__ import annotations

import importlib.util
import os
from dataclasses import asdict, dataclass, fields, is_dataclass
from pathlib import Path
from typing import Literal

from radar.config import PipelineConfig, load_config
from radar.config_utils import read_yaml
from radar.data import RadarDataset
from radar.errors import RadarError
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
from radar.inference.checkpoint import checkpoint_path
from radar.inference.config import BackendConfig, CollectionConfig, load_collection_config
from radar.inference.io import read_prompt_jsonl
from radar.io import load_dataset
from radar.validation import require_distinct_prompt_roles

CheckStatus = Literal["pass", "warning", "error"]


@dataclass(frozen=True, slots=True)
class DiagnosticCheck:
    name: str
    status: CheckStatus
    message: str


@dataclass(frozen=True, slots=True)
class DoctorReport:
    kind: Literal["pipeline", "collection", "unknown"]
    checks: tuple[DiagnosticCheck, ...]

    @property
    def ready(self) -> bool:
        return not any(check.status == "error" for check in self.checks)

    def to_dict(self) -> dict[str, object]:
        return {
            "schema": "radar-doctor-report-v1",
            "kind": self.kind,
            "ready": self.ready,
            "checks": [asdict(check) for check in self.checks],
        }


def _module_available(name: str) -> bool:
    try:
        return importlib.util.find_spec(name) is not None
    except (ImportError, ModuleNotFoundError, ValueError):
        return False


def _dependency_requirements(config: BackendConfig) -> tuple[str, tuple[str, ...]]:
    if isinstance(config, (BedrockConfig, SageMakerConfig)):
        return "providers", ("boto3",)
    if isinstance(config, TransformersConfig):
        return "transformers", ("safetensors", "torch", "transformers")
    if isinstance(config, (GoogleConfig, VertexEndpointConfig)):
        modules = (
            ("httpx", "google.auth")
            if (isinstance(config, VertexEndpointConfig) or config.provider == "vertex_ai")
            else ("httpx",)
        )
        return "providers", modules
    return "providers", ("httpx",)


def _dependency_check(config: BackendConfig) -> DiagnosticCheck:
    extra, modules = _dependency_requirements(config)
    missing = tuple(module for module in modules if not _module_available(module))
    if missing:
        return DiagnosticCheck(
            "dependencies",
            "error",
            f"install the radar-calibration[{extra}] extra; missing modules: {', '.join(missing)}",
        )
    return DiagnosticCheck(
        "dependencies",
        "pass",
        f"required optional modules are installed ({', '.join(modules)})",
    )


def _environment_check(name: str) -> DiagnosticCheck:
    return DiagnosticCheck(
        f"environment:{name}",
        "pass" if os.environ.get(name) else "error",
        f"{name} is set" if os.environ.get(name) else f"{name} is not set",
    )


def _credential_checks(config: BackendConfig) -> tuple[DiagnosticCheck, ...]:
    if isinstance(config, OpenAICompatibleConfig):
        names = tuple(
            name for name in (config.api_key_env, config.organization_env) if name is not None
        )
        checks = tuple(_environment_check(name) for name in names)
        return checks + tuple(_environment_check(name) for _, name in config.extra_headers_env)
    if isinstance(config, AzureOpenAIConfig):
        names = tuple(
            name for name in (config.api_key_env, config.bearer_token_env) if name is not None
        )
        available = tuple(name for name in names if os.environ.get(name))
        return (
            DiagnosticCheck(
                "credentials",
                "pass" if available else "error",
                (
                    f"credential source is set: {available[0]}"
                    if available
                    else f"set one credential environment: {', '.join(names)}"
                ),
            ),
        )
    if isinstance(config, AnthropicConfig):
        return (_environment_check(config.api_key_env),)
    if isinstance(config, GoogleConfig):
        if config.provider == "gemini":
            return (_environment_check(config.api_key_env),)
        if os.environ.get(config.access_token_env):
            return (_environment_check(config.access_token_env),)
        return (
            DiagnosticCheck(
                "credentials",
                "warning",
                "Google access token is unset; Application Default Credentials "
                "will be resolved at request time",
            ),
        )
    if isinstance(config, (BedrockConfig, SageMakerConfig)):
        return (
            DiagnosticCheck(
                "credentials",
                "warning",
                "AWS credential chain will be resolved at request time",
            ),
        )
    if isinstance(config, AzureMLConfig):
        return (_environment_check(config.credential_env),)
    if isinstance(config, VertexEndpointConfig):
        if os.environ.get(config.access_token_env):
            return (_environment_check(config.access_token_env),)
        return (
            DiagnosticCheck(
                "credentials",
                "warning",
                "Google access token is unset; Application Default Credentials "
                "will be resolved at request time",
            ),
        )
    return ()


def _placeholder_check(config: BackendConfig) -> DiagnosticCheck:
    placeholders: list[str] = []
    if is_dataclass(config):
        for field in fields(config):
            value = getattr(config, field.name)
            if isinstance(value, str) and "replace" in value.lower():
                placeholders.append(field.name)
    if placeholders:
        return DiagnosticCheck(
            "placeholders",
            "error",
            f"template values remain in fields: {', '.join(placeholders)}",
        )
    return DiagnosticCheck("placeholders", "pass", "configuration has no template placeholders")


def _transformers_model_check(config: BackendConfig) -> DiagnosticCheck | None:
    if not isinstance(config, TransformersConfig):
        return None
    if not config.local_files_only:
        return DiagnosticCheck(
            "model",
            "warning",
            "remote model resolution is enabled and will occur at collection time",
        )
    expanded = Path(config.model).expanduser()
    path_like = expanded.is_absolute() or config.model.startswith(("./", "../", "~"))
    if not path_like:
        return DiagnosticCheck(
            "model",
            "warning",
            "local model-cache availability will be checked when the backend loads",
        )
    if expanded.is_dir():
        return DiagnosticCheck("model", "pass", "local model directory exists")
    return DiagnosticCheck(
        "model",
        "error",
        "configured local model directory does not exist",
    )


def _collection_checks(config: CollectionConfig) -> tuple[DiagnosticCheck, ...]:
    checks: list[DiagnosticCheck] = [
        DiagnosticCheck("configuration", "pass", "collection configuration is valid"),
        _dependency_check(config.backend),
        _placeholder_check(config.backend),
        *_credential_checks(config.backend),
    ]
    if (
        isinstance(config.backend, OpenAICompatibleConfig)
        and config.backend.allow_insecure_http
        and config.backend.base_url.startswith("http://")
    ):
        checks.append(
            DiagnosticCheck(
                "transport",
                "warning",
                "cleartext non-local HTTP is explicitly enabled; use only on an isolated, "
                "trusted network and never attach credentials",
            )
        )
    model_check = _transformers_model_check(config.backend)
    if model_check is not None:
        checks.append(model_check)
    try:
        prompts = read_prompt_jsonl(config.input_path)
    except RadarError as exc:
        checks.append(DiagnosticCheck("input", "error", str(exc)))
    else:
        checks.append(
            DiagnosticCheck(
                "input",
                "pass",
                f"prompt input is valid ({len(prompts)} prompts)",
            )
        )
    manifest_path = config.output_path.with_name(f"{config.output_path.name}.manifest.json")
    output_exists = config.output_path.exists() or manifest_path.exists()
    checks.append(
        DiagnosticCheck(
            "output",
            "error" if output_exists else "pass",
            (
                "collection output or manifest already exists and will not be overwritten"
                if output_exists
                else "collection output and manifest paths are available"
            ),
        )
    )
    existing_checkpoint = checkpoint_path(config.output_path)
    if existing_checkpoint.exists():
        checks.append(
            DiagnosticCheck(
                "checkpoint",
                "warning",
                "a private collection checkpoint is available; use radar collect --resume",
            )
        )
    return tuple(checks)


def _load_pipeline_roles(config: PipelineConfig) -> dict[str, RadarDataset]:
    columns = config.columns
    output: dict[str, RadarDataset] = {}
    if config.data.probe_train is not None:
        output["probe_train"] = load_dataset(
            config.data.probe_train,
            columns,
            include_labels=True,
            include_features=True,
        )
    output["repair"] = load_dataset(
        config.data.repair,
        columns,
        include_labels=config.repair.method != "paic",
        include_probe=config.probe.mode == "column" and config.repair.method == "paic",
        include_features=config.probe.mode == "logistic",
    )
    output["adoption"] = load_dataset(
        config.data.adoption,
        columns,
        include_labels=True,
    )
    if config.data.policy is not None:
        output["policy"] = load_dataset(
            config.data.policy,
            columns,
            include_labels=True,
        )
    output["audit"] = load_dataset(
        config.data.audit,
        columns,
        include_labels=True,
        include_features=True,
    )
    if config.data.reference is not None:
        output["reference"] = load_dataset(
            config.data.reference,
            columns,
            include_probe=config.probe.mode == "column" and config.repair.method == "paic",
            include_features=config.probe.mode == "logistic",
        )
    require_distinct_prompt_roles(
        probe_train=(
            None if output.get("probe_train") is None else output["probe_train"].prompt_ids
        ),
        repair=output["repair"].prompt_ids,
        adoption=output["adoption"].prompt_ids,
        policy=(None if output.get("policy") is None else output["policy"].prompt_ids),
        audit=output["audit"].prompt_ids,
    )
    return output


def _pipeline_checks(config: PipelineConfig) -> tuple[DiagnosticCheck, ...]:
    checks = [DiagnosticCheck("configuration", "pass", "pipeline configuration is valid")]
    try:
        roles = _load_pipeline_roles(config)
    except RadarError as exc:
        checks.append(DiagnosticCheck("data", "error", str(exc)))
    else:
        total = sum(dataset.prompt_count for dataset in roles.values())
        checks.append(
            DiagnosticCheck(
                "data",
                "pass",
                f"all role datasets are valid ({len(roles)} roles, {total} prompts)",
            )
        )
    checks.append(
        DiagnosticCheck(
            "output",
            "error" if config.output_dir.exists() else "pass",
            (
                "run output already exists and will not be overwritten"
                if config.output_dir.exists()
                else "run output path is available"
            ),
        )
    )
    return tuple(checks)


def doctor(path: str | Path) -> DoctorReport:
    """Validate a pipeline or collection project without network access."""

    try:
        _, _, raw = read_yaml(path)
        if isinstance(raw, dict) and "backend" in raw:
            return DoctorReport("collection", _collection_checks(load_collection_config(path)))
        return DoctorReport("pipeline", _pipeline_checks(load_config(path)))
    except RadarError as exc:
        return DoctorReport(
            "unknown",
            (DiagnosticCheck("configuration", "error", str(exc)),),
        )
