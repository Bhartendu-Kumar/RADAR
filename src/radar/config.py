"""Strict YAML configuration for the single-command RADAR pipeline."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path

from radar.adoption import DEFAULT_STAKES
from radar.audit import AuditConfig
from radar.config_utils import integer as _integer
from radar.config_utils import mapping as _mapping
from radar.config_utils import number as _number
from radar.config_utils import read_yaml
from radar.config_utils import resolve_path as _path
from radar.errors import ConfigurationError
from radar.io import ColumnSpec


@dataclass(frozen=True, slots=True)
class DataPaths:
    repair: Path
    adoption: Path
    audit: Path
    probe_train: Path | None = None
    reference: Path | None = None
    policy: Path | None = None

    def as_roles(self) -> dict[str, Path]:
        values = {
            "probe_train": self.probe_train,
            "reference": self.reference,
            "policy": self.policy,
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
class PolicyConfig:
    thresholds: tuple[float, ...]
    review_cost: float
    loss_limit: float
    alpha: float = 0.05
    stakes: tuple[float, ...] = DEFAULT_STAKES


@dataclass(frozen=True, slots=True)
class MetricConfig:
    bins: int = 10
    bin_strategy: str = "uniform"
    bootstrap_draws: int = 0
    bootstrap_seed: int = 2027
    confidence_level: float = 0.95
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
    policy: PolicyConfig | None
    audit: AuditConfig
    metrics: MetricConfig
    drift: DriftConfig


def load_config(path: str | Path) -> PipelineConfig:
    source, payload, raw = read_yaml(path)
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
            "policy",
            "audit",
            "metrics",
            "drift",
        },
        required={"version", "output_dir", "data"},
    )
    if isinstance(root["version"], bool) or not isinstance(root["version"], int):
        raise ConfigurationError("configuration.version must equal integer 1")
    if root["version"] != 1:
        raise ConfigurationError("configuration.version must equal 1")
    base = source.parent
    output_dir = _path(root["output_dir"], "output_dir", base)

    data_raw = _mapping(
        root["data"],
        "data",
        allowed={"probe_train", "reference", "policy", "repair", "adoption", "audit"},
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
        policy=(
            None
            if data_raw.get("policy") is None
            else _path(data_raw["policy"], "data.policy", base)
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

    policy: PolicyConfig | None = None
    if "policy" in root:
        policy_raw = _mapping(
            root["policy"],
            "policy",
            allowed={"thresholds", "review_cost", "loss_limit", "alpha", "stakes"},
            required={"thresholds", "review_cost", "loss_limit"},
        )
        if data.policy is None:
            raise ConfigurationError("data.policy is required when policy is configured")
        thresholds_value = policy_raw["thresholds"]
        if not isinstance(thresholds_value, list) or not thresholds_value:
            raise ConfigurationError("policy.thresholds must be a nonempty list")
        thresholds = tuple(
            _number(
                value,
                "policy.thresholds item",
                low=0.0,
                high=1.0,
                inclusive=True,
            )
            for value in thresholds_value
        )
        if len(set(thresholds)) != len(thresholds):
            raise ConfigurationError("policy.thresholds must be unique")
        policy_stakes_value = policy_raw.get("stakes", list(DEFAULT_STAKES))
        if not isinstance(policy_stakes_value, list) or not policy_stakes_value:
            raise ConfigurationError("policy.stakes must be a nonempty list")
        policy_stakes = tuple(
            _number(
                value,
                "policy.stakes item",
                low=0.0,
                high=1.0,
                inclusive=False,
            )
            for value in policy_stakes_value
        )
        if len(set(policy_stakes)) != len(policy_stakes):
            raise ConfigurationError("policy.stakes must be unique")
        policy = PolicyConfig(
            thresholds=thresholds,
            review_cost=_number(
                policy_raw["review_cost"],
                "policy.review_cost",
                low=0.0,
                high=1.0,
                inclusive=True,
            ),
            loss_limit=_number(
                policy_raw["loss_limit"],
                "policy.loss_limit",
                low=0.0,
                high=1.0,
                inclusive=False,
            ),
            alpha=_number(
                policy_raw.get("alpha", 0.05),
                "policy.alpha",
                low=0.0,
                high=1.0,
                inclusive=False,
            ),
            stakes=policy_stakes,
        )
    elif data.policy is not None:
        raise ConfigurationError("policy configuration is required when data.policy is set")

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

    metrics_raw = _mapping(
        root.get("metrics"),
        "metrics",
        allowed={
            "bins",
            "bin_strategy",
            "bootstrap_draws",
            "bootstrap_seed",
            "confidence_level",
            "review_costs",
        },
    )
    bins = _integer(metrics_raw.get("bins", 10), "metrics.bins", minimum=2)
    bin_strategy = metrics_raw.get("bin_strategy", "uniform")
    if bin_strategy not in {"uniform", "quantile", "cube_root"}:
        raise ConfigurationError(
            "metrics.bin_strategy must be 'uniform', 'quantile', or 'cube_root'"
        )
    bootstrap_draws = _integer(
        metrics_raw.get("bootstrap_draws", 0),
        "metrics.bootstrap_draws",
        minimum=0,
        maximum=100_000,
    )
    if 0 < bootstrap_draws < 99:
        raise ConfigurationError("metrics.bootstrap_draws must be zero or at least 99")
    costs_value = metrics_raw.get("review_costs", [0.05, 0.10, 0.20])
    if not isinstance(costs_value, list) or not costs_value:
        raise ConfigurationError("metrics.review_costs must be a nonempty list")
    costs = tuple(
        _number(value, "metrics.review_costs item", low=0.0, high=1.0, inclusive=True)
        for value in costs_value
    )
    if len(set(costs)) != len(costs):
        raise ConfigurationError("metrics.review_costs must be unique")
    metrics = MetricConfig(
        bins=bins,
        bin_strategy=bin_strategy,
        bootstrap_draws=bootstrap_draws,
        bootstrap_seed=_integer(
            metrics_raw.get("bootstrap_seed", 2027),
            "metrics.bootstrap_seed",
            minimum=0,
        ),
        confidence_level=_number(
            metrics_raw.get("confidence_level", 0.95),
            "metrics.confidence_level",
            low=0.5,
            high=1.0,
            inclusive=True,
        ),
        review_costs=costs,
    )
    if metrics.confidence_level == 1.0:
        raise ConfigurationError("metrics.confidence_level must be less than 1")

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
        policy=policy,
        audit=audit,
        metrics=metrics,
        drift=drift,
    )
