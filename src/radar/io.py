"""Tabular input/output with an explicit, provider-neutral column contract."""

from __future__ import annotations

import csv
import hashlib
from dataclasses import dataclass
from pathlib import Path
from typing import Any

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
        return cls(**fields)


def _read_csv(path: Path, columns: tuple[str, ...]) -> dict[str, list[Any]]:
    try:
        handle = path.open("r", encoding="utf-8", newline="")
    except OSError as exc:
        raise ValidationError(f"cannot read input table {path}") from exc
    with handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames is None:
            raise ValidationError(f"{path} has no CSV header")
        missing = set(columns) - set(reader.fieldnames)
        if missing:
            raise ValidationError(f"{path} is missing columns: {sorted(missing)}")
        output: dict[str, list[Any]] = {column: [] for column in columns}
        for row in reader:
            for column in columns:
                output[column].append(row[column])
    if not output or not next(iter(output.values())):
        raise ValidationError(f"{path} contains no data rows")
    return output


def _read_parquet(path: Path, columns: tuple[str, ...]) -> dict[str, list[Any]]:
    try:
        import pandas as pd
    except ImportError as exc:
        raise ValidationError(
            "Parquet input requires the 'radar-calibration[parquet]' extra"
        ) from exc
    try:
        frame = pd.read_parquet(path, columns=list(columns))
    except Exception as exc:
        raise ValidationError(f"cannot read Parquet input {path}") from exc
    if frame.empty:
        raise ValidationError(f"{path} contains no data rows")
    missing = set(columns) - set(frame.columns)
    if missing:
        raise ValidationError(f"{path} is missing columns: {sorted(missing)}")
    return {column: frame[column].tolist() for column in columns}


def read_columns(path: str | Path, columns: tuple[str, ...]) -> dict[str, list[Any]]:
    table_path = Path(path)
    if not table_path.is_file():
        raise ValidationError(f"input table does not exist: {table_path}")
    normalized = tuple(dict.fromkeys(columns))
    suffix = table_path.suffix.lower()
    if suffix == ".csv":
        return _read_csv(table_path, normalized)
    if suffix in {".parquet", ".pq"}:
        return _read_parquet(table_path, normalized)
    raise ValidationError("input tables must use .csv, .parquet, or .pq")


def load_dataset(
    path: str | Path,
    columns: ColumnSpec,
    *,
    include_labels: bool = False,
    include_probe: bool = False,
    include_features: bool = False,
) -> RadarDataset:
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
    raw = read_columns(path, tuple(selected))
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
    return RadarDataset.from_arrays(
        prompt_ids=raw[columns.prompt_id],
        scores=scores,
        labels=labels,
        probe_predictions=probe,
        features=features,
        feature_names=columns.features if include_features else (),
        row_ids=None if columns.row_id is None else raw[columns.row_id],
    )


def append_csv_predictions(
    input_path: str | Path,
    output_path: str | Path,
    predictions: np.ndarray,
    *,
    column_name: str = "radar_score",
) -> None:
    source = Path(input_path)
    destination = Path(output_path)
    if source.suffix.lower() != ".csv" or destination.suffix.lower() != ".csv":
        raise ValidationError("the apply command currently writes CSV input to CSV output")
    if destination.exists():
        raise ValidationError(f"refusing to overwrite existing output: {destination}")
    with source.open("r", encoding="utf-8", newline="") as input_handle:
        reader = csv.DictReader(input_handle)
        if reader.fieldnames is None:
            raise ValidationError(f"{source} has no CSV header")
        if column_name in reader.fieldnames:
            raise ValidationError(f"output column already exists: {column_name}")
        rows = list(reader)
    if len(rows) != len(predictions):
        raise ValidationError("prediction count does not match input row count")
    destination.parent.mkdir(parents=True, exist_ok=True)
    with destination.open("x", encoding="utf-8", newline="") as output_handle:
        writer = csv.DictWriter(output_handle, fieldnames=[*reader.fieldnames, column_name])
        writer.writeheader()
        for row, prediction in zip(rows, predictions, strict=True):
            writer.writerow({**row, column_name: format(float(prediction), ".17g")})
    destination.chmod(0o600)


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()
