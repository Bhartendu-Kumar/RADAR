from __future__ import annotations

import csv
import hashlib
import json

import pytest

from radar.cli import main
from radar.config import load_config
from radar.errors import ArtifactError, ConfigurationError
from radar.pipeline import RadarPipeline


def test_pipeline_writes_path_free_immutable_artifacts(workflow_files) -> None:
    config_path, output_path = workflow_files
    result = RadarPipeline.from_yaml(config_path).run()
    assert result.output_dir == output_path
    assert result.summary["adopted"] is True
    assert result.summary["diagnosis_rejected"] is True
    manifest = json.loads((output_path / "manifest.json").read_text(encoding="utf-8"))
    serialized = json.dumps(manifest)
    assert str(config_path.parent) not in serialized
    assert all(set(record) == {"bytes", "sha256"} for record in manifest["inputs"].values())
    for role, record in manifest["inputs"].items():
        payload = (config_path.parent / f"{role}.csv").read_bytes()
        assert record == {
            "bytes": len(payload),
            "sha256": hashlib.sha256(payload).hexdigest(),
        }
    assert (output_path / "models" / "repair.json").is_file()
    assert not (output_path / "models" / "probe.json").exists()
    with pytest.raises(ArtifactError):
        RadarPipeline.from_yaml(config_path).run()


def test_cli_validate_run_fit_and_apply(workflow_files, tmp_path, capsys) -> None:
    config_path, _ = workflow_files
    assert main(["validate", str(config_path)]) == 0
    validated = json.loads(capsys.readouterr().out)
    assert validated["valid"] is True

    cli_run = tmp_path / "cli-run"
    assert main(["run", str(config_path), "--output", str(cli_run)]) == 0
    run_output = json.loads(capsys.readouterr().out)
    assert run_output["summary"]["selected"] == "repair"

    repair_data = config_path.parent / "repair.csv"
    model = tmp_path / "paic.json"
    assert (
        main(
            [
                "fit",
                str(repair_data),
                str(model),
                "--method",
                "paic",
                "--target-column",
                "probe",
            ]
        )
        == 0
    )
    capsys.readouterr()
    applied = tmp_path / "applied.csv"
    assert main(["apply", str(model), str(repair_data), str(applied)]) == 0
    assert "radar_score" in applied.read_text(encoding="utf-8").splitlines()[0]


def test_configuration_rejects_aliases_unknown_keys_and_missing_reference(tmp_path) -> None:
    alias = tmp_path / "alias.yaml"
    alias.write_text(
        "version: 1\noutput_dir: run\ndata: &data\n  repair: a.csv\n"
        "  adoption: b.csv\n  audit: c.csv\nextra: *data\n",
        encoding="utf-8",
    )
    with pytest.raises(ConfigurationError):
        load_config(alias)

    duplicate = tmp_path / "duplicate.yaml"
    duplicate.write_text("version: 1\nversion: 1\n", encoding="utf-8")
    with pytest.raises(ConfigurationError, match="duplicate"):
        load_config(duplicate)

    missing = tmp_path / "missing.yaml"
    missing.write_text(
        "version: 1\noutput_dir: run\ndata:\n  repair: a.csv\n"
        "  adoption: b.csv\n  audit: c.csv\ncolumns:\n  features: [feature]\n",
        encoding="utf-8",
    )
    with pytest.raises(ConfigurationError, match="reference"):
        load_config(missing)


@pytest.mark.parametrize(
    ("columns", "message"),
    [
        ("label: null\n  features: [feature]", "columns.label"),
        ("features: []", "columns.features"),
        ("probe: null\n  features: [feature]", "columns.probe"),
        ("label: label\n  features: [label]", "columns.label"),
    ],
)
def test_configuration_rejects_inconsistent_column_roles(
    tmp_path,
    columns: str,
    message: str,
) -> None:
    config = tmp_path / "invalid.yaml"
    config.write_text(
        "version: 1\n"
        "output_dir: run\n"
        "data:\n"
        "  repair: repair.csv\n"
        "  adoption: adoption.csv\n"
        "  audit: audit.csv\n"
        "columns:\n"
        f"  {columns}\n"
        "drift:\n"
        "  enabled: false\n",
        encoding="utf-8",
    )
    with pytest.raises(ConfigurationError, match=message):
        load_config(config)


def test_cli_expected_error_returns_two(tmp_path, capsys) -> None:
    assert main(["validate", str(tmp_path / "missing.yaml")]) == 2
    assert capsys.readouterr().err.startswith("error:")


def test_pipeline_can_train_and_serialize_builtin_probe(workflow_files) -> None:
    config_path, output_path = workflow_files
    probe_train = config_path.parent / "probe_train.csv"
    with probe_train.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=["prompt_id", "answer_id", "score", "label", "probe", "feature"],
        )
        writer.writeheader()
        for index in range(100):
            feature = float(index % 2)
            writer.writerow(
                {
                    "prompt_id": f"probe-p-{index}",
                    "answer_id": f"probe-a-{index}",
                    "score": 0.5,
                    "label": feature,
                    "probe": "",
                    "feature": feature,
                }
            )
    text = config_path.read_text(encoding="utf-8")
    text = text.replace("data:\n", "data:\n  probe_train: probe_train.csv\n", 1)
    text = text.replace("mode: column", "mode: logistic\n  l2: 0.1")
    config_path.write_text(text, encoding="utf-8")
    result = RadarPipeline.from_yaml(config_path).run()
    assert result.output_dir == output_path
    probe = json.loads((output_path / "models" / "probe.json").read_text(encoding="utf-8"))
    assert probe["model_type"] == "logistic"
