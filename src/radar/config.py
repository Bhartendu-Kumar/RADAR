"""Strict YAML configuration for the single-command RADAR pipeline."""

from __future__ import annotations

import hashlib
from collections.abc import Set
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import yaml
from yaml.events import AliasEvent

from radar.adoption import DEFAULT_STAKES
from radar.audit import AuditConfig
from radar.errors import ConfigurationError
from radar.io import ColumnSpec


class _NoAliasSafeLoader(yaml.SafeLoader):
    def compose_node(self, parent: Any, index: Any) -> Any:
        if self.check_event(AliasEvent):
            raise ConfigurationError("YAML aliases are not allowed in RADAR configuration")
        return super().compose_node(parent, index)


@dataclass(frozen=True, slots=True)
class DataPaths:
    repair: Path
    adoption: Path
    audit: Path
    probe_train: Path | None = None
    reference: Path | None = None

    def as_roles(self) -> dict[str, Path]:
        values = {
            "probe_train": self.probe_train,
            "reference": self.reference,
            "repair": self.repair,
            "adoption": self.adoption,
            "audit": self.audit,
        }
        return {name: path for name, path in values.items() if path is not None}


@dataclass(frozen=True, slots=True)
class ProbeConfig:
    mode: str = "column"
    l2: float = 1.0


@dataclass(frozen=True, slots=True)
class RepairConfig:
    method: str = "paic"


@dataclass(frozen=True, slots=True)
class AdoptionConfig:
    alpha: float = 0.05
    stakes: tuple[float, ...] = DEFAULT_STAKES


@dataclass(frozen=True, slots=True)
class MetricConfig:
    bins: int = 10
    review_costs: tuple[float, ...] = (0.05, 0.10, 0.20)


@dataclass(frozen=True, slots=True)
class DriftConfig:
    enabled: bool = True
    bins: int = 10


@dataclass(frozen=True, slots=True)
class PipelineConfig:
    source_path: Path
    source_sha256: str
    output_dir: Path
    data: DataPaths
    columns: ColumnSpec
    probe: ProbeConfig
    repair: RepairConfig
    adoption: AdoptionConfig
    audit: AuditConfig
    metrics: MetricConfig
    drift: DriftConfig


def _mapping(
    value: Any,
    name: str,
    *,
    allowed: set[str],
    required: Set[str] = frozenset(),
) -> dict[str, Any]:
    if value is None:
        value = {}
    if not isinstance(value, dict) or not all(isinstance(key, str) for key in value):
        raise ConfigurationError(f"{name} must be a mapping")
    unknown = set(value) - allowed
    missing = required - set(value)
    if unknown:
        raise ConfigurationError(f"{name} has unknown keys: {sorted(unknown)}")
    if missing:
        raise ConfigurationError(f"{name} is missing keys: {sorted(missing)}")
    return value


def _number(value: Any, name: str, *, low: float, high: float, inclusive: bool) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ConfigurationError(f"{name} must be numeric")
    result = float(value)
    valid = low <= result <= high if inclusive else low < result < high
    if not np.isfinite(result) or not valid:
        brackets = "[...]" if inclusive else "(...)"
        raise ConfigurationError(f"{name} must lie in {brackets} between {low} and {high}")
    return result


def _integer(value: Any, name: str, *, minimum: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
        raise ConfigurationError(f"{name} must be an integer of at least {minimum}")
    return value


def _path(value: Any, name: str, base: Path) -> Path:
    if not isinstance(value, str) or not value.strip():
        raise ConfigurationError(f"{name} must be a nonempty path string")
    path = Path(value)
    return (base / path).resolve() if not path.is_absolute() else path.resolve()


def load_config(path: str | Path) -> PipelineConfig:
    source = Path(path).resolve()
    try:
        payload = source.read_bytes()
    except OSError as exc:
        raise ConfigurationError(f"cannot read configuration: {source}") from exc
    if len(payload) > 1024 * 1024:
        raise ConfigurationError("configuration exceeds the 1 MiB size limit")
    try:
        # This loader subclasses SafeLoader and additionally rejects YAML aliases.
        raw = yaml.load(payload.decode("utf-8"), Loader=_NoAliasSafeLoader)  # noqa: S506
    except (UnicodeDecodeError, yaml.YAMLError) as exc:
        raise ConfigurationError("configuration is not valid UTF-8 YAML") from exc
    root = _mapping(
        raw,
        "configuration",
        allowed={
            "version",
            "output_dir",
            "data",
            "columns",
            "probe",
            "repair",
            "adoption",
            "audit",
            "metrics",
            "drift",
        },
        required={"version", "output_dir", "data"},
    )
    if root["version"] != 1:
        raise ConfigurationError("configuration.version must equal 1")
    base = source.parent
    output_dir = _path(root["output_dir"], "output_dir", base)

    data_raw = _mapping(
        root["data"],
        "data",
        allowed={"probe_train", "reference", "repair", "adoption", "audit"},
        required={"repair", "adoption", "audit"},
    )
    data = DataPaths(
        probe_train=(
            None
            if data_raw.get("probe_train") is None
            else _path(data_raw["probe_train"], "data.probe_train", base)
        ),
        reference=(
            None
            if data_raw.get("reference") is None
            else _path(data_raw["reference"], "data.reference", base)
        ),
        repair=_path(data_raw["repair"], "data.repair", base),
        adoption=_path(data_raw["adoption"], "data.adoption", base),
        audit=_path(data_raw["audit"], "data.audit", base),
    )

    columns_raw = _mapping(
        root.get("columns"),
        "columns",
        allowed={"prompt_id", "score", "label", "probe", "features", "row_id"},
    )
    try:
        columns = ColumnSpec.from_mapping(columns_raw)
    except Exception as exc:
        if isinstance(exc, ConfigurationError):
            raise
        raise ConfigurationError(str(exc)) from exc
    if columns.label is None:
        raise ConfigurationError("columns.label is required for adoption and audit data")
    if not columns.features:
        raise ConfigurationError("columns.features are required for residual auditing")

    probe_raw = _mapping(root.get("probe"), "probe", allowed={"mode", "l2"})
    probe_mode = probe_raw.get("mode", "column")
    if probe_mode not in {"column", "logistic"}:
        raise ConfigurationError("probe.mode must be 'column' or 'logistic'")
    l2 = _number(probe_raw.get("l2", 1.0), "probe.l2", low=0.0, high=1e9, inclusive=True)
    probe = ProbeConfig(mode=probe_mode, l2=l2)
    if probe.mode == "logistic" and data.probe_train is None:
        raise ConfigurationError("data.probe_train is required for a logistic probe")

    repair_raw = _mapping(root.get("repair"), "repair", allowed={"method"})
    method = repair_raw.get("method", "paic")
    if method not in {"paic", "isotonic", "temperature", "platt"}:
        raise ConfigurationError("repair.method must be paic, isotonic, temperature, or platt")
    repair = RepairConfig(method=method)
    if repair.method == "paic" and probe.mode == "column" and columns.probe is None:
        raise ConfigurationError("columns.probe is required for column-mode PAIC")

    adoption_raw = _mapping(root.get("adoption"), "adoption", allowed={"alpha", "stakes"})
    alpha = _number(
        adoption_raw.get("alpha", 0.05),
        "adoption.alpha",
        low=0.0,
        high=1.0,
        inclusive=False,
    )
    stakes_value = adoption_raw.get("stakes", list(DEFAULT_STAKES))
    if not isinstance(stakes_value, list) or not stakes_value:
        raise ConfigurationError("adoption.stakes must be a nonempty list")
    stakes = tuple(
        _number(value, "adoption.stakes item", low=0.0, high=1.0, inclusive=False)
        for value in stakes_value
    )
    if len(set(stakes)) != len(stakes):
        raise ConfigurationError("adoption.stakes must be unique")
    adoption = AdoptionConfig(alpha=alpha, stakes=stakes)

    audit_raw = _mapping(
        root.get("audit"),
        "audit",
        allowed={
            "kernel",
            "rbf_gamma",
            "random_features",
            "bootstrap_draws",
            "alpha",
            "seed",
        },
    )
    audit = AuditConfig(
        kernel=audit_raw.get("kernel", "rbf_rff"),
        rbf_gamma=_number(
            audit_raw.get("rbf_gamma", 1.0),
            "audit.rbf_gamma",
            low=0.0,
            high=1e12,
            inclusive=False,
        ),
        random_features=_integer(
            audit_raw.get("random_features", 512),
            "audit.random_features",
            minimum=2,
        ),
        bootstrap_draws=_integer(
            audit_raw.get("bootstrap_draws", 1999),
            "audit.bootstrap_draws",
            minimum=99,
        ),
        alpha=_number(
            audit_raw.get("alpha", 0.05),
            "audit.alpha",
            low=0.0,
            high=1.0,
            inclusive=False,
        ),
        seed=_integer(audit_raw.get("seed", 2027), "audit.seed", minimum=0),
    )

    metrics_raw = _mapping(root.get("metrics"), "metrics", allowed={"bins", "review_costs"})
    bins = _integer(metrics_raw.get("bins", 10), "metrics.bins", minimum=2)
    costs_value = metrics_raw.get("review_costs", [0.05, 0.10, 0.20])
    if not isinstance(costs_value, list) or not costs_value:
        raise ConfigurationError("metrics.review_costs must be a nonempty list")
    costs = tuple(
        _number(value, "metrics.review_costs item", low=0.0, high=1.0, inclusive=True)
        for value in costs_value
    )
    if len(set(costs)) != len(costs):
        raise ConfigurationError("metrics.review_costs must be unique")
    metrics = MetricConfig(bins=bins, review_costs=costs)

    drift_raw = _mapping(root.get("drift"), "drift", allowed={"enabled", "bins"})
    enabled = drift_raw.get("enabled", True)
    if not isinstance(enabled, bool):
        raise ConfigurationError("drift.enabled must be Boolean")
    drift = DriftConfig(
        enabled=enabled,
        bins=_integer(drift_raw.get("bins", 10), "drift.bins", minimum=2),
    )
    if drift.enabled and data.reference is None:
        raise ConfigurationError(
            "data.reference is required when descriptive drift reporting is enabled"
        )
    return PipelineConfig(
        source_path=source,
        source_sha256=hashlib.sha256(payload).hexdigest(),
        output_dir=output_dir,
        data=data,
        columns=columns,
        probe=probe,
        repair=repair,
        adoption=adoption,
        audit=audit,
        metrics=metrics,
        drift=drift,
    )
