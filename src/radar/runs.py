"""Verification and deterministic comparison of immutable RADAR runs."""

from __future__ import annotations

import hashlib
import json
import os
import re
import stat
from dataclasses import dataclass
from math import isfinite
from pathlib import Path, PurePosixPath
from typing import Any

from radar.calibrators import calibrator_from_dict
from radar.errors import ArtifactError, RadarError
from radar.probes import LogisticProbe

_MAX_JSON_BYTES = 16 * 1024 * 1024
_MAX_TOTAL_BYTES = 64 * 1024 * 1024
_MAX_JSON_DEPTH = 64
_MAX_JSON_NODES = 250_000
_SHA256 = re.compile(r"[0-9a-f]{64}")
_MANDATORY_FILES = {
    "manifest.json",
    "summary.json",
    "models/repair.json",
    "models/selected.json",
    "reports/adoption.json",
    "reports/calibration.json",
    "reports/decisions.json",
    "reports/diagnosis.json",
}
_OPTIONAL_FILES = {
    "models/probe.json",
    "reports/drift.json",
    "reports/policy.json",
}
_KNOWN_FILES = _MANDATORY_FILES | _OPTIONAL_FILES


def _reject_constant(value: str) -> None:
    raise ValueError(f"non-finite JSON number: {value}")


def _object_without_duplicates(items: list[tuple[str, Any]]) -> dict[str, Any]:
    output: dict[str, Any] = {}
    for key, value in items:
        if key in output:
            raise ValueError(f"duplicate JSON key: {key}")
        output[key] = value
    return output


def _validate_json_tree(value: Any) -> None:
    nodes = 0
    pending: list[tuple[Any, int]] = [(value, 0)]
    while pending:
        current, depth = pending.pop()
        nodes += 1
        if nodes > _MAX_JSON_NODES:
            raise ValueError("JSON document exceeds the node limit")
        if depth > _MAX_JSON_DEPTH:
            raise ValueError("JSON document exceeds the depth limit")
        if isinstance(current, float) and not isfinite(current):
            raise ValueError("JSON document contains a non-finite number")
        if isinstance(current, dict):
            if not all(isinstance(key, str) for key in current):
                raise ValueError("JSON object keys must be strings")
            pending.extend((item, depth + 1) for item in current.values())
        elif isinstance(current, list):
            pending.extend((item, depth + 1) for item in current)
        elif current is not None and not isinstance(current, (str, int, float, bool)):
            raise ValueError("JSON document contains an unsupported value")


def _read_json_file(path: Path) -> tuple[Any, bytes]:
    if path.is_symlink():
        raise ArtifactError(f"run artifact is not a regular file: {path.name}")
    flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0)
    try:
        descriptor = os.open(path, flags)
    except OSError as exc:
        raise ArtifactError(f"cannot open run artifact safely: {path.name}") from exc
    try:
        with os.fdopen(descriptor, "rb") as handle:
            metadata = os.fstat(handle.fileno())
            if not stat.S_ISREG(metadata.st_mode):
                raise ArtifactError(f"run artifact is not a regular file: {path.name}")
            if metadata.st_size > _MAX_JSON_BYTES:
                raise ArtifactError(f"run artifact exceeds the 16 MiB limit: {path.name}")
            if os.name == "posix" and stat.S_IMODE(metadata.st_mode) & 0o077:
                raise ArtifactError(f"run artifact is accessible outside its owner: {path.name}")
            raw = handle.read(_MAX_JSON_BYTES + 1)
        if len(raw) > _MAX_JSON_BYTES:
            raise ArtifactError(f"run artifact exceeds the 16 MiB limit: {path.name}")
        value = json.loads(
            raw.decode("utf-8"),
            parse_constant=_reject_constant,
            object_pairs_hook=_object_without_duplicates,
        )
        _validate_json_tree(value)
        return value, raw
    except ArtifactError:
        raise
    except (OSError, UnicodeDecodeError, json.JSONDecodeError, ValueError) as exc:
        raise ArtifactError(f"run artifact is not valid bounded JSON: {path.name}") from exc


def _record_path(value: object) -> str:
    if not isinstance(value, str):
        raise ArtifactError("integrity paths must be strings")
    normalized = PurePosixPath(value)
    if (
        normalized.is_absolute()
        or not normalized.parts
        or ".." in normalized.parts
        or normalized.as_posix() != value
    ):
        raise ArtifactError("integrity paths must be normalized relative POSIX paths")
    return value


def _require_private(path: Path) -> None:
    if os.name != "posix":
        return
    try:
        mode = stat.S_IMODE(path.stat().st_mode)
    except OSError as exc:
        raise ArtifactError(f"cannot inspect artifact permissions: {path.name}") from exc
    if mode & 0o077:
        raise ArtifactError(f"run artifact is accessible outside its owner: {path.name}")


def _mapping(value: Any, name: str) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise ArtifactError(f"{name} must be a JSON object")
    return value


def _validate_semantics(payloads: dict[str, Any]) -> tuple[str, str]:
    manifest = _mapping(payloads["manifest.json"], "manifest")
    if manifest.get("schema") != "radar-run-manifest-v1":
        raise ArtifactError("unsupported run manifest schema")
    package_version = manifest.get("package_version")
    config_sha256 = manifest.get("config_sha256")
    if not isinstance(package_version, str) or not package_version:
        raise ArtifactError("run manifest package_version must be a nonempty string")
    if not isinstance(config_sha256, str) or _SHA256.fullmatch(config_sha256) is None:
        raise ArtifactError("run manifest config_sha256 is invalid")
    inputs = _mapping(manifest.get("inputs"), "manifest.inputs")
    for role, record in inputs.items():
        if not isinstance(role, str):
            raise ArtifactError("manifest input role names must be strings")
        values = _mapping(record, f"manifest.inputs.{role}")
        if set(values) != {"bytes", "sha256"}:
            raise ArtifactError(f"manifest input fingerprint is invalid for role {role!r}")
        if (
            isinstance(values["bytes"], bool)
            or not isinstance(values["bytes"], int)
            or values["bytes"] < 0
            or not isinstance(values["sha256"], str)
            or _SHA256.fullmatch(values["sha256"]) is None
        ):
            raise ArtifactError(f"manifest input fingerprint is invalid for role {role!r}")
    summary = _mapping(payloads["summary.json"], "summary")
    if summary.get("schema") != "radar-run-summary-v1":
        raise ArtifactError("unsupported run summary schema")
    for model_name in ("models/repair.json", "models/selected.json"):
        calibrator_from_dict(_mapping(payloads[model_name], model_name))
    if "models/probe.json" in payloads:
        LogisticProbe.from_dict(_mapping(payloads["models/probe.json"], "models/probe.json"))
    calibration = _mapping(payloads["reports/calibration.json"], "calibration report")
    for stage in ("adoption_baseline", "adoption_repair", "audit_selected"):
        report = _mapping(calibration.get(stage), f"calibration report {stage}")
        if report.get("schema") != "radar-calibration-report-v2":
            raise ArtifactError(f"unsupported calibration schema for {stage}")
    policy = payloads.get("reports/policy.json")
    if policy is not None and _mapping(policy, "policy report").get("schema") != (
        "radar-policy-report-v1"
    ):
        raise ArtifactError("unsupported policy report schema")
    if _mapping(payloads["reports/adoption.json"], "adoption report").get("schema") != (
        "radar-adoption-report-v1"
    ):
        raise ArtifactError("unsupported adoption report schema")
    if _mapping(payloads["reports/diagnosis.json"], "diagnosis report").get("schema") != (
        "radar-diagnosis-report-v1"
    ):
        raise ArtifactError("unsupported diagnosis report schema")
    drift = payloads.get("reports/drift.json")
    if drift is not None and _mapping(drift, "drift report").get("schema") != (
        "radar-drift-report-v1"
    ):
        raise ArtifactError("unsupported drift report schema")
    return package_version, config_sha256


@dataclass(frozen=True, slots=True)
class RunVerification:
    package_version: str
    config_sha256: str
    file_count: int
    total_bytes: int
    private_permissions: bool = True

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema": "radar-run-verification-v1",
            "valid": True,
            "package_version": self.package_version,
            "config_sha256": self.config_sha256,
            "file_count": self.file_count,
            "total_bytes": self.total_bytes,
            "private_permissions": self.private_permissions,
            "integrity": "sha256",
        }


def _verified_run(path: str | Path) -> tuple[RunVerification, dict[str, Any]]:
    candidate = Path(path)
    if candidate.is_symlink() or not candidate.is_dir():
        raise ArtifactError("run path must be a regular directory, not a symbolic link")
    root = candidate.resolve()
    _require_private(root)
    integrity_path = root / "integrity.json"
    integrity_value, integrity_raw = _read_json_file(integrity_path)
    integrity = _mapping(integrity_value, "integrity manifest")
    if set(integrity) != {"schema", "algorithm", "files"}:
        raise ArtifactError("integrity manifest has unknown or missing fields")
    if integrity["schema"] != "radar-artifact-integrity-v1" or integrity["algorithm"] != "sha256":
        raise ArtifactError("unsupported artifact integrity manifest")
    raw_records = integrity["files"]
    if not isinstance(raw_records, list) or not raw_records:
        raise ArtifactError("integrity manifest must contain file records")
    records: dict[str, tuple[str, int]] = {}
    for raw_record in raw_records:
        record = _mapping(raw_record, "integrity file record")
        if set(record) != {"path", "sha256", "bytes"}:
            raise ArtifactError("integrity file record has unknown or missing fields")
        relative = _record_path(record["path"])
        sha256 = record["sha256"]
        size = record["bytes"]
        if relative in records:
            raise ArtifactError(f"integrity manifest repeats path: {relative}")
        if relative not in _KNOWN_FILES:
            raise ArtifactError(f"integrity manifest contains unknown artifact: {relative}")
        if not isinstance(sha256, str) or _SHA256.fullmatch(sha256) is None:
            raise ArtifactError(f"integrity manifest has an invalid digest: {relative}")
        if isinstance(size, bool) or not isinstance(size, int) or size < 0:
            raise ArtifactError(f"integrity manifest has an invalid byte size: {relative}")
        records[relative] = (sha256, size)
    missing = _MANDATORY_FILES - set(records)
    if missing:
        raise ArtifactError(f"run is missing mandatory artifacts: {sorted(missing)}")
    actual: set[str] = set()
    for artifact in root.rglob("*"):
        if artifact.is_symlink():
            raise ArtifactError("run directories cannot contain symbolic links")
        if artifact.is_dir():
            _require_private(artifact)
            continue
        if not artifact.is_file():
            raise ArtifactError("run directories can contain only regular files")
        relative = artifact.relative_to(root).as_posix()
        if relative != "integrity.json":
            actual.add(relative)
        _require_private(artifact)
    if actual != set(records):
        unexpected = sorted(actual - set(records))
        omitted = sorted(set(records) - actual)
        raise ArtifactError(
            f"run artifact set does not match integrity manifest; "
            f"unexpected={unexpected}, missing={omitted}"
        )
    total_bytes = 0
    payloads: dict[str, Any] = {}
    for relative, (expected_digest, expected_size) in records.items():
        artifact = root.joinpath(*PurePosixPath(relative).parts)
        payload, raw = _read_json_file(artifact)
        digest = hashlib.sha256(raw).hexdigest()
        size = len(raw)
        if digest != expected_digest or size != expected_size:
            raise ArtifactError(f"run artifact failed integrity verification: {relative}")
        total_bytes += size
        if total_bytes > _MAX_TOTAL_BYTES:
            raise ArtifactError("run artifacts exceed the 64 MiB total limit")
        payloads[relative] = payload
    try:
        package_version, config_sha256 = _validate_semantics(payloads)
    except ArtifactError:
        raise
    except RadarError as exc:
        raise ArtifactError("run contains an invalid serialized model") from exc
    return (
        RunVerification(
            package_version=package_version,
            config_sha256=config_sha256,
            file_count=len(records) + 1,
            total_bytes=total_bytes + len(integrity_raw),
        ),
        payloads,
    )


def verify_run(path: str | Path) -> RunVerification:
    """Verify one untrusted run directory before reading its reports or models."""

    verification, _ = _verified_run(path)
    return verification


def _numeric_deltas(
    baseline: dict[str, Any],
    target: dict[str, Any],
    names: tuple[str, ...],
) -> dict[str, float]:
    output: dict[str, float] = {}
    for name in names:
        left = baseline.get(name)
        right = target.get(name)
        if (
            not isinstance(left, bool)
            and isinstance(left, (int, float))
            and not isinstance(right, bool)
            and isinstance(right, (int, float))
        ):
            output[name] = float(right - left)
    return output


def _run_snapshot(payloads: dict[str, Any]) -> dict[str, Any]:
    summary = _mapping(payloads["summary.json"], "summary")
    calibration = _mapping(payloads["reports/calibration.json"], "calibration report")
    adoption = _mapping(payloads["reports/adoption.json"], "adoption report")
    diagnosis = _mapping(payloads["reports/diagnosis.json"], "diagnosis report")
    policy_payload = payloads.get("reports/policy.json")
    policy = None if policy_payload is None else _mapping(policy_payload, "policy report")
    drift_payload = payloads.get("reports/drift.json")
    drift = None if drift_payload is None else _mapping(drift_payload, "drift report")
    decisions = _mapping(payloads["reports/decisions.json"], "decision report")
    return {
        "summary": summary,
        "calibration": calibration,
        "adoption": adoption,
        "diagnosis": diagnosis,
        "policy": policy,
        "drift": drift,
        "decisions": decisions,
    }


def _candidate(report: dict[str, Any], name: str) -> dict[str, Any]:
    candidates = report.get("candidates")
    if not isinstance(candidates, list):
        return {}
    for candidate in candidates:
        if isinstance(candidate, dict) and candidate.get("name") == name:
            return candidate
    return {}


def compare_runs(baseline: str | Path, target: str | Path) -> dict[str, Any]:
    """Compare two verified runs without treating descriptive deltas as tests."""

    baseline_verification, baseline_payloads = _verified_run(baseline)
    target_verification, target_payloads = _verified_run(target)
    left = _run_snapshot(baseline_payloads)
    right = _run_snapshot(target_payloads)
    left_summary = left["summary"]
    right_summary = right["summary"]
    warnings: list[str] = []
    if baseline_verification.config_sha256 != target_verification.config_sha256:
        warnings.append("configuration hashes differ")
    for name in ("repair_method", "probe_mode"):
        if left_summary.get(name) != right_summary.get(name):
            warnings.append(f"{name} differs")
    left_manifest = _mapping(baseline_payloads["manifest.json"], "baseline manifest")
    right_manifest = _mapping(target_payloads["manifest.json"], "target manifest")
    left_inputs = _mapping(left_manifest["inputs"], "baseline inputs")
    right_inputs = _mapping(right_manifest["inputs"], "target inputs")
    input_matches = {
        role: left_inputs.get(role) == right_inputs.get(role)
        for role in sorted(set(left_inputs) | set(right_inputs))
    }
    if not all(input_matches.values()):
        warnings.append("one or more role inputs differ")
    calibration_deltas = {
        stage: _numeric_deltas(
            _mapping(left["calibration"].get(stage), f"baseline {stage}"),
            _mapping(right["calibration"].get(stage), f"target {stage}"),
            ("brier", "ece", "mce", "mean_bias"),
        )
        for stage in ("adoption_baseline", "adoption_repair", "audit_selected")
    }
    policy_delta = None
    if left["policy"] is not None and right["policy"] is not None:
        policy_delta = {
            "certified_changed": left["policy"].get("certified")
            != right["policy"].get("certified"),
            "baseline_threshold": left["policy"].get("selected_threshold"),
            "target_threshold": right["policy"].get("selected_threshold"),
        }
    elif left["policy"] is not None or right["policy"] is not None:
        warnings.append("policy report is present in only one run")
    decision_deltas = {
        cost: _numeric_deltas(
            _mapping(left["decisions"][cost], f"baseline decision {cost}"),
            _mapping(right["decisions"][cost], f"target decision {cost}"),
            ("loss", "coverage", "review_fraction", "accepted_error"),
        )
        for cost in sorted(set(left["decisions"]) & set(right["decisions"]))
    }
    drift_delta = None
    if left["drift"] is not None and right["drift"] is not None:
        drift_delta = _numeric_deltas(
            left["drift"],
            right["drift"],
            (
                "score_mean_reference",
                "score_mean_target",
                "score_wasserstein",
                "score_population_stability_index",
                "probe_mean_reference",
                "probe_mean_target",
                "probe_wasserstein",
            ),
        )
    elif left["drift"] is not None or right["drift"] is not None:
        warnings.append("drift report is present in only one run")
    left_repair = _candidate(left["adoption"], "repair")
    right_repair = _candidate(right["adoption"], "repair")
    return {
        "schema": "radar-run-comparison-v1",
        "status": "descriptive_only",
        "warning": (
            "Run deltas are descriptive and are not adoption certificates or hypothesis tests."
        ),
        "compatible": not any(
            warning in {"repair_method differs", "probe_mode differs"} for warning in warnings
        ),
        "warnings": warnings,
        "input_matches": input_matches,
        "baseline": {
            "package_version": baseline_verification.package_version,
            "selected": left_summary.get("selected"),
            "adopted": left_summary.get("adopted"),
            "diagnosis_rejected": left_summary.get("diagnosis_rejected"),
            "diagnosis_p_value": left_summary.get("diagnosis_p_value"),
            "policy_certified": left_summary.get("policy_certified"),
            "policy_threshold": left_summary.get("policy_threshold"),
        },
        "target": {
            "package_version": target_verification.package_version,
            "selected": right_summary.get("selected"),
            "adopted": right_summary.get("adopted"),
            "diagnosis_rejected": right_summary.get("diagnosis_rejected"),
            "diagnosis_p_value": right_summary.get("diagnosis_p_value"),
            "policy_certified": right_summary.get("policy_certified"),
            "policy_threshold": right_summary.get("policy_threshold"),
        },
        "calibration_deltas": calibration_deltas,
        "adoption": {
            "baseline_selected": left["adoption"].get("selected"),
            "target_selected": right["adoption"].get("selected"),
            "repair_deltas": _numeric_deltas(
                left_repair,
                right_repair,
                ("mean_loss_difference", "log_e_value", "first_certified_prompt"),
            ),
        },
        "diagnosis_deltas": _numeric_deltas(
            _mapping(left["diagnosis"], "baseline diagnosis"),
            _mapping(right["diagnosis"], "target diagnosis"),
            ("statistic", "scaled_statistic", "p_value", "critical_value"),
        ),
        "policy_delta": policy_delta,
        "decision_deltas": decision_deltas,
        "drift_deltas": drift_delta,
    }
