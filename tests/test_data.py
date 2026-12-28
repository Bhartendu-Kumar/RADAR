from __future__ import annotations

import csv

import numpy as np
import pytest

from radar.data import RadarDataset
from radar.errors import ValidationError
from radar.io import ColumnSpec, load_dataset
from radar.validation import equal_prompt_weights, require_distinct_prompt_roles


def test_equal_prompt_weights_handle_unequal_siblings() -> None:
    prompt_ids = ["a", "a", "b"]
    weights = equal_prompt_weights(prompt_ids)
    assert weights.sum() == pytest.approx(1.0)
    assert weights[:2].sum() == pytest.approx(0.5)
    assert weights[2] == pytest.approx(0.5)


def test_dataset_prompt_reduction_and_generated_feature_names() -> None:
    data = RadarDataset.from_arrays(
        prompt_ids=["b", "a", "a"],
        scores=[0.1, 0.2, 0.3],
        labels=[0.0, 1.0, 0.0],
        features=[[1.0], [2.0], [4.0]],
    )
    prompt_ids, means = data.reduce_by_prompt([3.0, 2.0, 4.0])
    assert prompt_ids.tolist() == ["b", "a"]
    assert means.tolist() == [3.0, 3.0]
    assert data.feature_names == ("feature_0",)


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("scores", [0.1, np.nan]),
        ("scores", [0.1, 1.1]),
        ("labels", [0.0, -0.1]),
        ("prompt_ids", ["ok", ""]),
        ("row_ids", ["same", "same"]),
    ],
)
def test_dataset_rejects_invalid_fields(field: str, value: list[object]) -> None:
    arguments = {
        "prompt_ids": ["p1", "p2"],
        "scores": [0.1, 0.2],
        "labels": [0.0, 1.0],
        "row_ids": ["r1", "r2"],
    }
    arguments[field] = value
    with pytest.raises(ValidationError):
        RadarDataset.from_arrays(**arguments)


def test_disjoint_role_validation_reports_overlap() -> None:
    with pytest.raises(ValidationError, match="overlap"):
        require_distinct_prompt_roles(repair=["a", "b"], adoption=["b", "c"])


def test_csv_loader_reads_only_requested_columns(tmp_path) -> None:
    path = tmp_path / "data.csv"
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=["pid", "rid", "confidence", "outcome", "private_text"],
        )
        writer.writeheader()
        writer.writerow(
            {
                "pid": "p1",
                "rid": "a1",
                "confidence": "0.8",
                "outcome": "1",
                "private_text": "not loaded",
            }
        )
    data = load_dataset(
        path,
        ColumnSpec(
            prompt_id="pid",
            row_id="rid",
            score="confidence",
            label="outcome",
        ),
        include_labels=True,
    )
    assert data.scores.tolist() == [0.8]
    assert data.labels is not None and data.labels.tolist() == [1.0]


def test_loader_rejects_missing_column(tmp_path) -> None:
    path = tmp_path / "data.csv"
    path.write_text("prompt_id\np1\n", encoding="utf-8")
    with pytest.raises(ValidationError, match="missing columns"):
        load_dataset(path, ColumnSpec(row_id=None))


def test_parquet_loader_is_optional_and_column_scoped(tmp_path) -> None:
    pd = pytest.importorskip("pandas")
    pytest.importorskip("pyarrow")
    path = tmp_path / "data.parquet"
    pd.DataFrame(
        {
            "prompt_id": ["p1", "p2"],
            "score": [0.2, 0.8],
            "label": [0.0, 1.0],
            "unused": ["private", "private"],
        }
    ).to_parquet(path)
    data = load_dataset(path, ColumnSpec(row_id=None), include_labels=True)
    assert data.prompt_count == 2
    assert data.scores.tolist() == [0.2, 0.8]


def test_column_mapping_rejects_unknown_and_invalid_features() -> None:
    with pytest.raises(ValidationError, match="unknown"):
        ColumnSpec.from_mapping({"not_a_column": "x"})
    with pytest.raises(ValidationError, match="features"):
        ColumnSpec.from_mapping({"features": "feature"})
