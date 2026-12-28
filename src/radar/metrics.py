"""Prompt-weighted calibration and decision metrics."""

from __future__ import annotations

from typing import Any

import numpy as np
from numpy.typing import ArrayLike

from radar.data import RadarDataset
from radar.errors import ValidationError
from radar.validation import probability_vector


def calibration_report(
    dataset: RadarDataset,
    predictions: ArrayLike,
    *,
    bins: int = 10,
) -> dict[str, Any]:
    if isinstance(bins, bool) or not isinstance(bins, int) or bins < 2:
        raise ValidationError("bins must be an integer of at least two")
    y = dataset.require_labels()
    p = probability_vector(predictions, "predictions")
    if len(p) != dataset.row_count:
        raise ValidationError("prediction count does not match the dataset")
    weights = dataset.weights
    brier = float(np.sum(weights * (y - p) ** 2))
    bin_id = np.minimum((p * bins).astype(np.int64), bins - 1)
    rows = []
    ece = 0.0
    for index in range(bins):
        selected = bin_id == index
        mass = float(weights[selected].sum())
        if mass == 0.0:
            continue
        confidence = float(np.sum(weights[selected] * p[selected]) / mass)
        outcome = float(np.sum(weights[selected] * y[selected]) / mass)
        gap = abs(confidence - outcome)
        ece += mass * gap
        rows.append(
            {
                "bin": index,
                "left": index / bins,
                "right": (index + 1) / bins,
                "prompt_weight": mass,
                "rows": int(selected.sum()),
                "mean_score": confidence,
                "mean_label": outcome,
                "absolute_gap": gap,
            }
        )
    return {
        "brier": brier,
        "ece": float(ece),
        "bins": rows,
        "prompt_count": dataset.prompt_count,
        "row_count": dataset.row_count,
        "weighting": "equal_prompt",
    }


def review_policy_report(
    dataset: RadarDataset,
    predictions: ArrayLike,
    *,
    review_cost: float,
) -> dict[str, float | None]:
    if not np.isfinite(review_cost) or not 0.0 <= review_cost <= 1.0:
        raise ValidationError("review_cost must lie in [0, 1]")
    y = dataset.require_labels()
    p = probability_vector(predictions, "predictions")
    if len(p) != dataset.row_count:
        raise ValidationError("prediction count does not match the dataset")
    weights = dataset.weights
    accepted = p >= 1.0 - review_cost
    wrong_mass = accepted.astype(np.float64) * (1.0 - y)
    loss = wrong_mass + (~accepted).astype(np.float64) * review_cost
    coverage = float(np.sum(weights * accepted))
    accepted_weight = float(np.sum(weights * accepted))
    conditional_error = (
        None if accepted_weight == 0.0 else float(np.sum(weights * wrong_mass) / accepted_weight)
    )
    return {
        "review_cost": float(review_cost),
        "loss": float(np.sum(weights * loss)),
        "coverage": coverage,
        "review_fraction": 1.0 - coverage,
        "accepted_error": conditional_error,
        "always_accept_loss": float(np.sum(weights * (1.0 - y))),
        "always_review_loss": float(review_cost),
    }
