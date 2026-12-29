"""End-to-end RADAR orchestration with one public entry point."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from radar._version import __version__
from radar.adoption import paired_betting_adoption
from radar.artifacts import ArtifactBundle
from radar.audit import clustered_kernel_audit
from radar.calibrators import (
    BaseCalibrator,
    IdentityCalibrator,
    IsotonicCalibrator,
    PAICCalibrator,
    PlattCalibrator,
    TemperatureCalibrator,
)
from radar.config import PipelineConfig, load_config
from radar.data import RadarDataset
from radar.drift import drift_report
from radar.errors import ConfigurationError
from radar.io import load_dataset_with_fingerprint
from radar.metrics import calibration_report, review_policy_report
from radar.policy import certify_review_policy
from radar.probes import LogisticProbe
from radar.validation import require_distinct_prompt_roles


@dataclass(frozen=True, slots=True)
class RunResult:
    output_dir: Path
    summary: dict[str, Any]


def _fit_repair(config: PipelineConfig, data: RadarDataset) -> BaseCalibrator:
    method = config.repair.method
    if method == "paic":
        return PAICCalibrator().fit(
            data.scores,
            data.require_probe(),
            prompt_ids=data.prompt_ids,
        )
    targets = data.require_labels()
    if method == "isotonic":
        model: BaseCalibrator = IsotonicCalibrator()
    elif method == "temperature":
        model = TemperatureCalibrator()
    elif method == "platt":
        model = PlattCalibrator()
    else:
        raise ConfigurationError(f"unsupported repair method: {method}")
    return model.fit(data.scores, targets, sample_weight=data.weights)


class RadarPipeline:
    """Run repair, adoption, and diagnosis from a strict YAML configuration."""

    def __init__(self, config: PipelineConfig) -> None:
        self.config = config

    @classmethod
    def from_yaml(cls, path: str | Path) -> RadarPipeline:
        return cls(load_config(path))

    def run(self, *, output_dir: str | Path | None = None) -> RunResult:
        config = self.config
        columns = config.columns
        repair_needs_labels = config.repair.method != "paic"
        use_external_probe = config.probe.mode == "column"
        role_paths = config.data.as_roles()
        input_manifest: dict[str, dict[str, str | int]] = {}

        def load_role(
            role: str,
            *,
            include_labels: bool = False,
            include_probe: bool = False,
            include_features: bool = False,
        ) -> RadarDataset:
            dataset, fingerprint = load_dataset_with_fingerprint(
                role_paths[role],
                columns,
                include_labels=include_labels,
                include_probe=include_probe,
                include_features=include_features,
            )
            input_manifest[role] = fingerprint.to_dict()
            return dataset

        probe_train = (
            None
            if config.data.probe_train is None
            else load_role(
                "probe_train",
                include_labels=True,
                include_features=True,
            )
        )
        repair = load_role(
            "repair",
            include_labels=repair_needs_labels,
            include_probe=use_external_probe and config.repair.method == "paic",
            include_features=config.probe.mode == "logistic",
        )
        adoption = load_role(
            "adoption",
            include_labels=True,
        )
        policy = (
            None
            if config.data.policy is None
            else load_role(
                "policy",
                include_labels=True,
            )
        )
        audit = load_role(
            "audit",
            include_labels=True,
            include_features=True,
        )
        reference = (
            None
            if config.data.reference is None
            else load_role(
                "reference",
                include_probe=use_external_probe and config.repair.method == "paic",
                include_features=config.probe.mode == "logistic",
            )
        )
        require_distinct_prompt_roles(
            probe_train=None if probe_train is None else probe_train.prompt_ids,
            repair=repair.prompt_ids,
            adoption=adoption.prompt_ids,
            policy=None if policy is None else policy.prompt_ids,
            audit=audit.prompt_ids,
        )

        probe_model: LogisticProbe | None = None
        if config.probe.mode == "logistic":
            if probe_train is None:
                raise ConfigurationError("logistic probe data are unavailable")
            probe_model = LogisticProbe(l2=config.probe.l2).fit(
                probe_train.require_features(),
                probe_train.require_labels(),
                sample_weight=probe_train.weights,
            )
            repair = repair.with_probe(probe_model.predict(repair.require_features()))
            if reference is not None:
                reference = reference.with_probe(probe_model.predict(reference.require_features()))

        repair_model = _fit_repair(config, repair)
        repair_scores = repair_model.predict(adoption.scores)
        adoption_report = paired_betting_adoption(
            adoption,
            baseline_scores=adoption.scores,
            candidates={"repair": repair_scores},
            max_score_changes={"repair": repair_model.max_deviation()},
            alpha=config.adoption.alpha,
            stakes=config.adoption.stakes,
        )
        selected_model: BaseCalibrator = (
            repair_model if adoption_report.adopted else IdentityCalibrator()
        )
        policy_report = (
            None
            if policy is None or config.policy is None
            else certify_review_policy(
                policy,
                selected_model.predict(policy.scores),
                thresholds=config.policy.thresholds,
                review_cost=config.policy.review_cost,
                loss_limit=config.policy.loss_limit,
                alpha=config.policy.alpha,
                stakes=config.policy.stakes,
            )
        )
        audit_scores = selected_model.predict(audit.scores)
        diagnosis = clustered_kernel_audit(audit, audit_scores, config=config.audit)

        calibration_options: dict[str, Any] = {
            "bins": config.metrics.bins,
            "bin_strategy": config.metrics.bin_strategy,
            "bootstrap_draws": config.metrics.bootstrap_draws,
            "bootstrap_seed": config.metrics.bootstrap_seed,
            "confidence_level": config.metrics.confidence_level,
        }
        calibration = {
            "adoption_baseline": calibration_report(
                adoption, adoption.scores, **calibration_options
            ),
            "adoption_repair": calibration_report(adoption, repair_scores, **calibration_options),
            "audit_selected": calibration_report(audit, audit_scores, **calibration_options),
        }
        decisions = {
            str(cost): review_policy_report(audit, audit_scores, review_cost=cost)
            for cost in config.metrics.review_costs
        }
        drift = (
            None
            if not config.drift.enabled or reference is None
            else drift_report(reference, repair, bins=config.drift.bins)
        )
        summary = {
            "schema": "radar-run-summary-v1",
            "version": __version__,
            "framework": "Repair, Adopt, and Diagnose After Recalibration",
            "repair_method": config.repair.method,
            "probe_mode": config.probe.mode,
            "selected": adoption_report.selected,
            "adopted": adoption_report.adopted,
            "diagnosis_rejected": diagnosis.rejected,
            "diagnosis_p_value": diagnosis.p_value,
            "policy_certified": None if policy_report is None else policy_report.certified,
            "policy_threshold": (
                None if policy_report is None else policy_report.selected_threshold
            ),
            "counts": {
                "probe_train_prompts": (None if probe_train is None else probe_train.prompt_count),
                "repair_prompts": repair.prompt_count,
                "adoption_prompts": adoption.prompt_count,
                "policy_prompts": None if policy is None else policy.prompt_count,
                "audit_prompts": audit.prompt_count,
            },
        }
        manifest = {
            "schema": "radar-run-manifest-v1",
            "package_version": __version__,
            "created_at": datetime.now(timezone.utc).isoformat(),
            "config_sha256": config.source_sha256,
            "inputs": input_manifest,
            "privacy": {
                "network_access": False,
                "telemetry": False,
                "raw_rows_copied": False,
                "paths_recorded": False,
            },
        }
        destination = config.output_dir if output_dir is None else Path(output_dir).resolve()
        with ArtifactBundle(destination) as bundle:
            bundle.write_json("manifest.json", manifest)
            bundle.write_json("summary.json", summary)
            bundle.write_json("models/repair.json", repair_model.to_dict())
            bundle.write_json("models/selected.json", selected_model.to_dict())
            if probe_model is not None:
                bundle.write_json("models/probe.json", probe_model.to_dict())
            bundle.write_json("reports/adoption.json", adoption_report.to_dict())
            if policy_report is not None:
                bundle.write_json("reports/policy.json", policy_report.to_dict())
            bundle.write_json("reports/diagnosis.json", diagnosis.to_dict())
            bundle.write_json("reports/calibration.json", calibration)
            bundle.write_json("reports/decisions.json", decisions)
            if drift is not None:
                bundle.write_json("reports/drift.json", drift)
            bundle.write_integrity_manifest()
        return RunResult(output_dir=destination, summary=summary)
