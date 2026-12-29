"""Descriptive label-free drift summaries; never an adoption certificate."""

from __future__ import annotations

from typing import Any

import numpy as np
from scipy.stats import wasserstein_distance

from radar.data import RadarDataset
from radar.errors import ValidationError


def _weighted_histogram(values: np.ndarray, weights: np.ndarray, bins: int) -> np.ndarray:
    mass, _ = np.histogram(values, bins=np.linspace(0.0, 1.0, bins + 1), weights=weights)
    epsilon = 1e-12
    adjusted = mass.astype(np.float64) + epsilon
    return adjusted / adjusted.sum()


def drift_report(
    reference: RadarDataset,
    target: RadarDataset,
    *,
    bins: int = 10,
) -> dict[str, Any]:
    if isinstance(bins, bool) or not isinstance(bins, int) or bins < 2:
        raise ValidationError("drift bins must be an integer of at least two")
    source_hist = _weighted_histogram(reference.scores, reference.weights, bins)
    target_hist = _weighted_histogram(target.scores, target.weights, bins)
    psi = float(np.sum((target_hist - source_hist) * np.log(target_hist / source_hist)))
    output: dict[str, Any] = {
        "schema": "radar-drift-report-v1",
        "score_mean_reference": float(np.sum(reference.weights * reference.scores)),
        "score_mean_target": float(np.sum(target.weights * target.scores)),
        "score_wasserstein": float(
            wasserstein_distance(
                reference.scores,
                target.scores,
                u_weights=reference.weights,
                v_weights=target.weights,
            )
        ),
        "score_population_stability_index": psi,
        "bins": bins,
        "reference_prompt_count": reference.prompt_count,
        "target_prompt_count": target.prompt_count,
        "status": "descriptive_only",
        "warning": (
            "Distributional drift does not show that a repair helps. Use held-out "
            "labels and the adoption stage before deployment."
        ),
    }
    if reference.probe_predictions is not None and target.probe_predictions is not None:
        output["probe_mean_reference"] = float(
            np.sum(reference.weights * reference.probe_predictions)
        )
        output["probe_mean_target"] = float(np.sum(target.weights * target.probe_predictions))
        output["probe_wasserstein"] = float(
            wasserstein_distance(
                reference.probe_predictions,
                target.probe_predictions,
                u_weights=reference.weights,
                v_weights=target.weights,
            )
        )
    return output
