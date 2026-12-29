"""Packaged, credential-free RADAR demonstration."""

from __future__ import annotations

import csv
import io
import shutil
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from radar.artifacts import atomic_write_text
from radar.errors import ArtifactError, ValidationError
from radar.pipeline import RadarPipeline, RunResult

_FIELDS = (
    "prompt_id",
    "answer_id",
    "score",
    "label",
    "group_feature",
    "difficulty",
)


@dataclass(frozen=True, slots=True)
class DemoSizes:
    probe_train: int = 800
    reference: int = 400
    repair: int = 800
    adoption: int = 600
    policy: int = 600
    audit: int = 600
    bootstrap_draws: int = 1999

    def __post_init__(self) -> None:
        for value, name in (
            (self.probe_train, "probe_train"),
            (self.reference, "reference"),
            (self.repair, "repair"),
            (self.adoption, "adoption"),
            (self.policy, "policy"),
            (self.audit, "audit"),
        ):
            if isinstance(value, bool) or not isinstance(value, int) or value < 2:
                raise ValidationError(
                    f"demo size {name} must be an integer of at least two prompts"
                )
        if (
            isinstance(self.bootstrap_draws, bool)
            or not isinstance(self.bootstrap_draws, int)
            or self.bootstrap_draws < 99
        ):
            raise ValidationError("demo bootstrap_draws must be an integer of at least 99")

    @classmethod
    def quick(cls) -> DemoSizes:
        return cls(
            probe_train=120,
            reference=80,
            repair=120,
            adoption=120,
            policy=120,
            audit=120,
            bootstrap_draws=199,
        )


@dataclass(frozen=True, slots=True)
class DemoResult:
    project_dir: Path
    config_path: Path
    run: RunResult


def _sigmoid(value: float) -> float:
    return float(1.0 / (1.0 + np.exp(-value)))


def _make_role(
    rng: np.random.Generator,
    *,
    role: str,
    prompts: int,
    target_shift: bool,
    include_labels: bool,
) -> tuple[dict[str, str], ...]:
    rows: list[dict[str, str]] = []
    for prompt_index in range(prompts):
        difficulty = float(rng.uniform(-1.0, 1.0))
        for sibling in range(2):
            group = float((prompt_index + sibling) % 4 == 0)
            latent = 1.6 - 1.1 * difficulty - 1.0 * group + float(rng.normal(0.0, 0.25))
            true_probability = _sigmoid(latent)
            score = _sigmoid(latent + (1.35 if target_shift else 0.15))
            label = float(rng.random() < true_probability)
            rows.append(
                {
                    "prompt_id": f"{role}-prompt-{prompt_index:05d}",
                    "answer_id": f"{role}-answer-{prompt_index:05d}-{sibling}",
                    "score": format(score, ".17g"),
                    "label": format(label, ".17g") if include_labels else "",
                    "group_feature": format(group, ".17g"),
                    "difficulty": format(difficulty, ".17g"),
                }
            )
    return tuple(rows)


def _csv_text(rows: tuple[dict[str, str], ...]) -> str:
    stream = io.StringIO(newline="")
    writer = csv.DictWriter(stream, fieldnames=_FIELDS, lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    return stream.getvalue()


def _config_text(sizes: DemoSizes) -> str:
    return f"""\
version: 1
output_dir: run

data:
  probe_train: data/probe_train.csv
  reference: data/reference.csv
  repair: data/repair.csv
  adoption: data/adoption.csv
  policy: data/policy.csv
  audit: data/audit.csv

columns:
  prompt_id: prompt_id
  row_id: answer_id
  score: score
  label: label
  features:
    - group_feature
    - difficulty

probe:
  mode: logistic
  l2: 0.1

repair:
  method: paic

adoption:
  alpha: 0.05
  stakes: [0.05, 0.10, 0.25, 0.50, 0.90]

policy:
  thresholds: [0.50, 0.60, 0.70, 0.80, 0.90]
  review_cost: 0.10
  loss_limit: 0.25
  alpha: 0.05

audit:
  kernel: rbf_rff
  rbf_gamma: 1.0
  random_features: 512
  bootstrap_draws: {sizes.bootstrap_draws}
  alpha: 0.05
  seed: 2027

metrics:
  bins: 10
  bin_strategy: quantile
  bootstrap_draws: {sizes.bootstrap_draws}
  bootstrap_seed: 2027
  confidence_level: 0.95
  review_costs: [0.05, 0.10, 0.20]

drift:
  enabled: true
  bins: 10
"""


def create_demo_project(
    directory: str | Path,
    *,
    seed: int = 2027,
    sizes: DemoSizes | None = None,
) -> Path:
    """Create a deterministic, self-contained RADAR project without network access."""

    if isinstance(seed, bool) or not isinstance(seed, int) or seed < 0:
        raise ArtifactError("demo seed must be a nonnegative integer")
    options = DemoSizes() if sizes is None else sizes
    destination = Path(directory).resolve()
    try:
        destination.mkdir(parents=True, mode=0o700)
    except FileExistsError as exc:
        raise ArtifactError(f"refusing to overwrite existing demo project: {destination}") from exc
    try:
        data_dir = destination / "data"
        data_dir.mkdir(mode=0o700)
        rng = np.random.default_rng(seed)
        roles = (
            ("probe_train", options.probe_train, False, True),
            ("reference", options.reference, False, False),
            ("repair", options.repair, True, False),
            ("adoption", options.adoption, True, True),
            ("policy", options.policy, True, True),
            ("audit", options.audit, True, True),
        )
        for role, prompts, target_shift, include_labels in roles:
            rows = _make_role(
                rng,
                role=role,
                prompts=prompts,
                target_shift=target_shift,
                include_labels=include_labels,
            )
            atomic_write_text(data_dir / f"{role}.csv", _csv_text(rows), require_new=True)
        config_path = destination / "radar.yaml"
        atomic_write_text(config_path, _config_text(options), require_new=True)
        return config_path
    except Exception:
        shutil.rmtree(destination, ignore_errors=True)
        raise


def run_demo(
    directory: str | Path,
    *,
    seed: int = 2027,
    quick: bool = False,
) -> DemoResult:
    """Create and execute a deterministic offline RADAR demonstration."""

    config_path = create_demo_project(
        directory,
        seed=seed,
        sizes=DemoSizes.quick() if quick else DemoSizes(),
    )
    run = RadarPipeline.from_yaml(config_path).run()
    return DemoResult(
        project_dir=config_path.parent,
        config_path=config_path,
        run=run,
    )
