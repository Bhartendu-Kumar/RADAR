"""Prompt-weighted calibration and decision metrics."""

from __future__ import annotations

from math import ceil
from typing import Any, Literal

import numpy as np
from numpy.typing import ArrayLike

from radar.data import RadarDataset
from radar.errors import ValidationError
from radar.validation import probability_vector

BinStrategy = Literal["uniform", "quantile", "cube_root"]


def _bin_edges(
    predictions: np.ndarray,
    weights: np.ndarray,
    *,
    bins: int,
    strategy: BinStrategy,
    prompt_count: int,
) -> tuple[np.ndarray, int]:
    realized_bins = bins
    if strategy == "cube_root":
        realized_bins = max(2, ceil(prompt_count ** (1.0 / 3.0)))
        edges = np.linspace(0.0, 1.0, realized_bins + 1)
    elif strategy == "uniform":
        edges = np.linspace(0.0, 1.0, realized_bins + 1)
    elif strategy == "quantile":
        order = np.argsort(predictions, kind="stable")
        ordered_predictions = predictions[order]
        ordered_weights = weights[order]
        cumulative = np.cumsum(ordered_weights)
        centers = cumulative - 0.5 * ordered_weights
        quantiles = np.linspace(0.0, 1.0, realized_bins + 1)
        edges = np.interp(
            quantiles,
            np.concatenate(([0.0], centers, [1.0])),
            np.concatenate(
                ([ordered_predictions[0]], ordered_predictions, [ordered_predictions[-1]])
            ),
        )
        edges[0] = 0.0
        edges[-1] = 1.0
        edges = np.unique(edges)
        if len(edges) < 2:
            edges = np.asarray([0.0, 1.0], dtype=np.float64)
        realized_bins = len(edges) - 1
    else:
        raise ValidationError("bin_strategy must be 'uniform', 'quantile', or 'cube_root'")
    return np.asarray(edges, dtype=np.float64), realized_bins


def _calibration_values(
    labels: np.ndarray,
    predictions: np.ndarray,
    weights: np.ndarray,
    edges: np.ndarray,
) -> tuple[float, float, float, float, list[dict[str, Any]], float]:
    brier = float(np.sum(weights * (labels - predictions) ** 2))
    bias = float(np.sum(weights * (predictions - labels)))
    bin_id = np.searchsorted(edges[1:-1], predictions, side="right")
    rows: list[dict[str, Any]] = []
    ece = 0.0
    mce = 0.0
    masses: list[float] = []
    for index in range(len(edges) - 1):
        selected = bin_id == index
        mass = float(weights[selected].sum())
        if mass == 0.0:
            continue
        confidence = float(np.sum(weights[selected] * predictions[selected]) / mass)
        outcome = float(np.sum(weights[selected] * labels[selected]) / mass)
        signed_gap = confidence - outcome
        gap = abs(signed_gap)
        ece += mass * gap
        mce = max(mce, gap)
        masses.append(mass)
        rows.append(
            {
                "bin": index,
                "left": float(edges[index]),
                "right": float(edges[index + 1]),
                "prompt_weight": mass,
                "rows": int(selected.sum()),
                "mean_score": confidence,
                "mean_label": outcome,
                "signed_gap": signed_gap,
                "absolute_gap": gap,
            }
        )
    return brier, float(ece), float(mce), bias, rows, min(masses)


def _cluster_bootstrap_intervals(
    dataset: RadarDataset,
    labels: np.ndarray,
    predictions: np.ndarray,
    edges: np.ndarray,
    *,
    draws: int,
    seed: int,
    confidence_level: float,
) -> dict[str, dict[str, float]]:
    _, inverse = np.unique(dataset.prompt_ids, return_inverse=True)
    prompt_count = dataset.prompt_count
    rng = np.random.default_rng(seed)
    values = np.empty((draws, 4), dtype=np.float64)
    probabilities = np.full(prompt_count, 1.0 / prompt_count, dtype=np.float64)
    base_weights = dataset.weights
    for draw in range(draws):
        prompt_multiplicity = rng.multinomial(prompt_count, probabilities)
        weights = base_weights * prompt_multiplicity[inverse]
        brier, ece, mce, bias, _, _ = _calibration_values(
            labels,
            predictions,
            weights,
            edges,
        )
        values[draw] = (brier, ece, mce, bias)
    tail = (1.0 - confidence_level) / 2.0
    lower, upper = np.quantile(values, (tail, 1.0 - tail), axis=0)
    names = ("brier", "ece", "mce", "mean_bias")
    return {
        name: {
            "lower": float(lower[index]),
            "upper": float(upper[index]),
            "confidence_level": confidence_level,
        }
        for index, name in enumerate(names)
    }


def calibration_report(
    dataset: RadarDataset,
    predictions: ArrayLike,
    *,
    bins: int = 10,
    bin_strategy: BinStrategy = "uniform",
    bootstrap_draws: int = 0,
    bootstrap_seed: int = 2027,
    confidence_level: float = 0.95,
) -> dict[str, Any]:
    if isinstance(bins, bool) or not isinstance(bins, int) or bins < 2:
        raise ValidationError("bins must be an integer of at least two")
    if bootstrap_draws != 0 and (
        isinstance(bootstrap_draws, bool)
        or not isinstance(bootstrap_draws, int)
        or not 99 <= bootstrap_draws <= 100_000
    ):
        raise ValidationError("bootstrap_draws must be zero or an integer from 99 to 100000")
    if (
        isinstance(bootstrap_seed, bool)
        or not isinstance(bootstrap_seed, int)
        or bootstrap_seed < 0
    ):
        raise ValidationError("bootstrap_seed must be a nonnegative integer")
    if (
        isinstance(confidence_level, bool)
        or not isinstance(confidence_level, (int, float))
        or not np.isfinite(confidence_level)
        or not 0.5 <= confidence_level < 1.0
    ):
        raise ValidationError("confidence_level must lie in [0.5, 1)")
    y = dataset.require_labels()
    p = probability_vector(predictions, "predictions")
    if len(p) != dataset.row_count:
        raise ValidationError("prediction count does not match the dataset")
    weights = dataset.weights
    edges, realized_bins = _bin_edges(
        p,
        weights,
        bins=bins,
        strategy=bin_strategy,
        prompt_count=dataset.prompt_count,
    )
    brier, ece, mce, bias, rows, minimum_mass = _calibration_values(y, p, weights, edges)
    intervals = (
        None
        if bootstrap_draws == 0
        else _cluster_bootstrap_intervals(
            dataset,
            y,
            p,
            edges,
            draws=bootstrap_draws,
            seed=bootstrap_seed,
            confidence_level=float(confidence_level),
        )
    )
    return {
        "schema": "radar-calibration-report-v2",
        "brier": brier,
        "ece": float(ece),
        "mce": mce,
        "mean_bias": bias,
        "bins": rows,
        "bin_strategy": bin_strategy,
        "requested_bins": bins,
        "realized_bins": realized_bins,
        "bin_edges": [float(value) for value in edges],
        "nonempty_bins": len(rows),
        "minimum_prompt_weight": minimum_mass,
        "bootstrap_intervals": intervals,
        "bootstrap_draws": bootstrap_draws,
        "bootstrap_seed": bootstrap_seed if bootstrap_draws else None,
        "prompt_count": dataset.prompt_count,
        "row_count": dataset.row_count,
        "weighting": "equal_prompt",
        "status": "descriptive_only",
    }


def review_policy_report(
    dataset: RadarDataset,
    predictions: ArrayLike,
    *,
    review_cost: float,
) -> dict[str, float | None]:
    if (
        isinstance(review_cost, bool)
        or not np.isfinite(review_cost)
        or not 0.0 <= review_cost <= 1.0
    ):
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
