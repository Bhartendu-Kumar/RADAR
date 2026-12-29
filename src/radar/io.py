"""Tabular input/output with an explicit, provider-neutral column contract."""

from __future__ import annotations

import csv
import hashlib
import io
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import IO, Any

import numpy as np

from radar.data import RadarDataset
from radar.errors import ValidationError


@dataclass(frozen=True, slots=True)
class ColumnSpec:
    prompt_id: str = "prompt_id"
    score: str = "score"
    label: str | None = "label"
    probe: str | None = "probe"
    features: tuple[str, ...] = ()
    row_id: str | None = "answer_id"

    @classmethod
    def from_mapping(cls, value: dict[str, Any]) -> ColumnSpec:
        allowed = {"prompt_id", "score", "label", "probe", "features", "row_id"}
        unknown = set(value) - allowed
        if unknown:
            raise ValidationError(f"unknown column configuration: {sorted(unknown)}")
        features = value.get("features", ())
        if not isinstance(features, (list, tuple)) or not all(
            isinstance(item, str) and item for item in features
        ):
            raise ValidationError("columns.features must be a list of column names")
        if len(set(features)) != len(features):
            raise ValidationError("columns.features must not contain duplicates")
        fields = {
            "prompt_id": value.get("prompt_id", "prompt_id"),
            "score": value.get("score", "score"),
            "label": value.get("label", "label"),
            "probe": value.get("probe", "probe"),
            "features": tuple(features),
            "row_id": value.get("row_id", "answer_id"),
        }
        for name in ("prompt_id", "score"):
            if not isinstance(fields[name], str) or not fields[name]:
                raise ValidationError(f"columns.{name} must be a nonempty string")
        for name in ("label", "probe", "row_id"):
            if fields[name] is not None and (not isinstance(fields[name], str) or not fields[name]):
                raise ValidationError(f"columns.{name} must be null or a column name")
        if fields["label"] is not None and fields["label"] in features:
            raise ValidationError("columns.label cannot also appear in columns.features")
        return cls(**fields)


@dataclass(frozen=True, slots=True)
class InputFingerprint:
    sha256: str
    size_bytes: int

    def to_dict(self) -> dict[str, str | int]:
        return {"sha256": self.sha256, "bytes": self.size_bytes}


def _snapshot_file(path: Path) -> tuple[IO[bytes], InputFingerprint]:
    digest = hashlib.sha256()
    size = 0
    snapshot: IO[bytes] = tempfile.TemporaryFile(mode="w+b")
    try:
        source = path.open("rb")
    except OSError as exc:
        snapshot.close()
        raise ValidationError(f"cannot read input table {path}") from exc
    try:
        with source:
            for block in iter(lambda: source.read(1024 * 1024), b""):
                digest.update(block)
                size += len(block)
                snapshot.write(block)
        snapshot.seek(0)
        return snapshot, InputFingerprint(sha256=digest.hexdigest(), size_bytes=size)
    except Exception:
        snapshot.close()
        raise


def fingerprint_file(path: str | Path) -> InputFingerprint:
    """Hash the exact bytes of one regular file without retaining its contents."""

    snapshot, fingerprint = _snapshot_file(Path(path))
    snapshot.close()
    return fingerprint


def _read_csv(
    handle: IO[bytes],
    source: Path,
    columns: tuple[str, ...],
) -> dict[str, list[Any]]:
    text = io.TextIOWrapper(handle, encoding="utf-8", newline="")
    try:
        reader = csv.DictReader(text)
        if reader.fieldnames is None:
            raise ValidationError(f"{source} has no CSV header")
        missing = set(columns) - set(reader.fieldnames)
        if missing:
            raise ValidationError(f"{source} is missing columns: {sorted(missing)}")
        output: dict[str, list[Any]] = {column: [] for column in columns}
        for row in reader:
            for column in columns:
                output[column].append(row[column])
    except UnicodeDecodeError as exc:
        raise ValidationError(f"{source} is not valid UTF-8 CSV") from exc
    finally:
        text.detach()
    if not output or not next(iter(output.values())):
        raise ValidationError(f"{source} contains no data rows")
    return output


def _read_parquet(
    handle: IO[bytes],
    source: Path,
    columns: tuple[str, ...],
) -> dict[str, list[Any]]:
    try:
        import pandas as pd
    except ImportError as exc:
        raise ValidationError(
            "Parquet input requires the 'radar-calibration[parquet]' extra"
        ) from exc
    try:
        frame = pd.read_parquet(handle, columns=list(columns))
    except Exception as exc:
        raise ValidationError(f"cannot read Parquet input {source}") from exc
    if frame.empty:
        raise ValidationError(f"{source} contains no data rows")
    missing = set(columns) - set(frame.columns)
    if missing:
        raise ValidationError(f"{source} is missing columns: {sorted(missing)}")
    return {column: frame[column].tolist() for column in columns}


def read_columns_with_fingerprint(
    path: str | Path,
    columns: tuple[str, ...],
) -> tuple[dict[str, list[Any]], InputFingerprint]:
    table_path = Path(path)
    if not table_path.is_file():
        raise ValidationError(f"input table does not exist: {table_path}")
    normalized = tuple(dict.fromkeys(columns))
    suffix = table_path.suffix.lower()
    if suffix not in {".csv", ".parquet", ".pq"}:
        raise ValidationError("input tables must use .csv, .parquet, or .pq")
    snapshot, fingerprint = _snapshot_file(table_path)
    with snapshot:
        if suffix == ".csv":
            output = _read_csv(snapshot, table_path, normalized)
        else:
            output = _read_parquet(snapshot, table_path, normalized)
    return output, fingerprint


def load_dataset(
    path: str | Path,
    columns: ColumnSpec,
    *,
    include_labels: bool = False,
    include_probe: bool = False,
    include_features: bool = False,
) -> RadarDataset:
    dataset, _ = load_dataset_with_fingerprint(
        path,
        columns,
        include_labels=include_labels,
        include_probe=include_probe,
        include_features=include_features,
    )
    return dataset


def load_dataset_with_fingerprint(
    path: str | Path,
    columns: ColumnSpec,
    *,
    include_labels: bool = False,
    include_probe: bool = False,
    include_features: bool = False,
) -> tuple[RadarDataset, InputFingerprint]:
    selected = [columns.prompt_id, columns.score]
    if include_labels:
        if columns.label is None:
            raise ValidationError("a label column is required for this data role")
        selected.append(columns.label)
    if include_probe:
        if columns.probe is None:
            raise ValidationError("a probe column is required for this data role")
        selected.append(columns.probe)
    if include_features:
        if not columns.features:
            raise ValidationError("feature columns are required for this data role")
        selected.extend(columns.features)
    if columns.row_id is not None:
        selected.append(columns.row_id)
    raw, fingerprint = read_columns_with_fingerprint(path, tuple(selected))
    try:
        scores = np.asarray(raw[columns.score], dtype=np.float64)
        labels = (
            None
            if not include_labels or columns.label is None
            else np.asarray(raw[columns.label], dtype=np.float64)
        )
        probe = (
            None
            if not include_probe or columns.probe is None
            else np.asarray(raw[columns.probe], dtype=np.float64)
        )
        features = (
            None
            if not include_features
            else np.column_stack(
                [np.asarray(raw[column], dtype=np.float64) for column in columns.features]
            )
        )
    except (TypeError, ValueError) as exc:
        raise ValidationError(f"{path} contains a nonnumeric requested value") from exc
    dataset = RadarDataset.from_arrays(
        prompt_ids=raw[columns.prompt_id],
        scores=scores,
        labels=labels,
        probe_predictions=probe,
        features=features,
        feature_names=columns.features if include_features else (),
        row_ids=None if columns.row_id is None else raw[columns.row_id],
    )
    return dataset, fingerprint


def append_csv_predictions(
    input_path: str | Path,
    output_path: str | Path,
    predictions: np.ndarray,
    *,
    column_name: str = "radar_score",
    expected_fingerprint: InputFingerprint | None = None,
) -> None:
    source = Path(input_path)
    destination = Path(output_path)
    if source.suffix.lower() != ".csv" or destination.suffix.lower() != ".csv":
        raise ValidationError("the apply command currently writes CSV input to CSV output")
    if destination.exists():
        raise ValidationError(f"refusing to overwrite existing output: {destination}")
    snapshot, fingerprint = _snapshot_file(source)
    if expected_fingerprint is not None and fingerprint != expected_fingerprint:
        snapshot.close()
        raise ValidationError("input table changed while predictions were being computed")
    with snapshot:
        text = io.TextIOWrapper(snapshot, encoding="utf-8", newline="")
        try:
            reader = csv.DictReader(text)
            if reader.fieldnames is None:
                raise ValidationError(f"{source} has no CSV header")
            if column_name in reader.fieldnames:
                raise ValidationError(f"output column already exists: {column_name}")
            rows = list(reader)
        except UnicodeDecodeError as exc:
            raise ValidationError(f"{source} is not valid UTF-8 CSV") from exc
        finally:
            text.detach()
    if len(rows) != len(predictions):
        raise ValidationError("prediction count does not match input row count")
    destination.parent.mkdir(parents=True, exist_ok=True)
    with destination.open("x", encoding="utf-8", newline="") as output_handle:
        writer = csv.DictWriter(output_handle, fieldnames=[*reader.fieldnames, column_name])
        writer.writeheader()
        for row, prediction in zip(rows, predictions, strict=True):
            writer.writerow({**row, column_name: format(float(prediction), ".17g")})
    destination.chmod(0o600)
