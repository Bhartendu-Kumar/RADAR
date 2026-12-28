#!/usr/bin/env python3
"""Generate a deterministic synthetic shift with a hidden error family."""

from __future__ import annotations

import csv
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"


def sigmoid(value: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-value))


def make_role(
    rng: np.random.Generator,
    *,
    role: str,
    prompts: int,
    target_shift: bool,
    include_labels: bool,
) -> list[dict[str, str]]:
    rows: list[dict[str, str]] = []
    for prompt_index in range(prompts):
        difficulty = rng.uniform(-1.0, 1.0)
        for sibling in range(2):
            group = float((prompt_index + sibling) % 4 == 0)
            latent = 1.6 - 1.1 * difficulty - 1.0 * group + rng.normal(0.0, 0.25)
            true_probability = sigmoid(np.asarray(latent)).item()
            score_logit = latent + (1.35 if target_shift else 0.15)
            score = sigmoid(np.asarray(score_logit)).item()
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
    return rows


def write(name: str, rows: list[dict[str, str]]) -> None:
    path = DATA / f"{name}.csv"
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    DATA.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(2027)
    write(
        "probe_train",
        make_role(
            rng,
            role="probe",
            prompts=800,
            target_shift=False,
            include_labels=True,
        ),
    )
    write(
        "reference",
        make_role(
            rng,
            role="reference",
            prompts=400,
            target_shift=False,
            include_labels=False,
        ),
    )
    write(
        "repair",
        make_role(
            rng,
            role="repair",
            prompts=800,
            target_shift=True,
            include_labels=False,
        ),
    )
    write(
        "adoption",
        make_role(
            rng,
            role="adoption",
            prompts=600,
            target_shift=True,
            include_labels=True,
        ),
    )
    write(
        "audit",
        make_role(
            rng,
            role="audit",
            prompts=600,
            target_shift=True,
            include_labels=True,
        ),
    )
    print(f"wrote synthetic data to {DATA}")


if __name__ == "__main__":
    main()
