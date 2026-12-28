from __future__ import annotations

import csv
from pathlib import Path

import pytest


@pytest.fixture
def workflow_files(tmp_path: Path) -> tuple[Path, Path]:
    fields = ["prompt_id", "answer_id", "score", "label", "probe", "feature"]

    def write(
        name: str,
        *,
        prompts: int,
        score: float,
        label,
        probe: float,
        feature,
    ) -> Path:
        path = tmp_path / f"{name}.csv"
        with path.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=fields)
            writer.writeheader()
            for index in range(prompts):
                current_label = label(index) if callable(label) else label
                current_feature = feature(index) if callable(feature) else feature
                writer.writerow(
                    {
                        "prompt_id": f"{name}-p-{index}",
                        "answer_id": f"{name}-a-{index}",
                        "score": score,
                        "label": "" if current_label is None else current_label,
                        "probe": probe,
                        "feature": current_feature,
                    }
                )
        return path

    reference = write("reference", prompts=40, score=0.4, label=None, probe=0.2, feature=0.0)
    repair = write("repair", prompts=80, score=0.9, label=None, probe=0.2, feature=0.0)
    adoption = write("adoption", prompts=80, score=0.9, label=0.0, probe=0.2, feature=0.0)
    audit = write(
        "audit",
        prompts=120,
        score=0.9,
        label=lambda index: float(index % 2),
        probe=0.2,
        feature=lambda index: float(index % 2),
    )
    config = tmp_path / "radar.yaml"
    config.write_text(
        f"""
version: 1
output_dir: run
data:
  reference: {reference.name}
  repair: {repair.name}
  adoption: {adoption.name}
  audit: {audit.name}
columns:
  prompt_id: prompt_id
  row_id: answer_id
  score: score
  label: label
  probe: probe
  features: [feature]
probe:
  mode: column
repair:
  method: paic
adoption:
  alpha: 0.05
audit:
  kernel: linear
  bootstrap_draws: 499
  seed: 17
metrics:
  bins: 5
  review_costs: [0.1]
drift:
  enabled: true
  bins: 5
""".strip()
        + "\n",
        encoding="utf-8",
    )
    return config, tmp_path / "run"
