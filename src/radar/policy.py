"""Finite-sample certification for fixed review-policy families."""

from __future__ import annotations

from dataclasses import dataclass
from math import log
from typing import Any

import numpy as np
from numpy.typing import ArrayLike

from radar.adoption import DEFAULT_STAKES
from radar.data import RadarDataset
from radar.errors import PolicyError, ValidationError
from radar.validation import FloatArray, probability_vector


def _logsumexp(values: FloatArray) -> float:
    maximum = float(np.max(values))
    return maximum + float(np.log(np.sum(np.exp(values - maximum))))


def _stake_array(stakes: tuple[float, ...]) -> FloatArray:
    output = np.asarray(stakes, dtype=np.float64)
    if (
        output.ndim != 1
        or not len(output)
        or not np.all(np.isfinite(output))
        or np.any((output <= 0.0) | (output >= 1.0))
        or len(np.unique(output)) != len(output)
    ):
        raise ValidationError("stakes must be unique finite values strictly between 0 and 1")
    return output


def _policy_evalue(
    prompt_losses: FloatArray,
    *,
    loss_limit: float,
    stakes: FloatArray,
    log_threshold: float,
) -> tuple[float, int | None]:
    evidence = loss_limit - prompt_losses
    if np.any((prompt_losses < -1e-12) | (prompt_losses > 1.0 + 1e-12)):
        raise PolicyError("observed review-policy loss lies outside its certified [0, 1] bound")
    log_products = np.zeros(len(stakes), dtype=np.float64)
    first: int | None = None
    final = 0.0
    for index, value in enumerate(evidence, start=1):
        factors = 1.0 + stakes * value
        if np.any(factors <= 0.0):
            raise PolicyError("review-policy betting factor is nonpositive")
        log_products += np.log(factors)
        final = _logsumexp(log_products) - log(len(stakes))
        if first is None and final >= log_threshold:
            first = index
    return final, first


@dataclass(frozen=True, slots=True)
class PolicyCandidate:
    threshold: float
    empirical_loss: float
    coverage: float
    review_fraction: float
    accepted_error: float | None
    log_e_value: float
    log_threshold: float
    certified: bool
    first_certified_prompt: int | None

    def to_dict(self) -> dict[str, Any]:
        return {
            "threshold": self.threshold,
            "empirical_loss": self.empirical_loss,
            "coverage": self.coverage,
            "review_fraction": self.review_fraction,
            "accepted_error": self.accepted_error,
            "log_e_value": self.log_e_value,
            "log_threshold": self.log_threshold,
            "certified": self.certified,
            "first_certified_prompt": self.first_certified_prompt,
        }


@dataclass(frozen=True, slots=True)
class PolicyReport:
    loss_limit: float
    review_cost: float
    alpha: float
    stakes: tuple[float, ...]
    prompt_count: int
    candidates: tuple[PolicyCandidate, ...]
    selected_threshold: float | None

    @property
    def certified(self) -> bool:
        return self.selected_threshold is not None

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema": "radar-policy-report-v1",
            "certified": self.certified,
            "selected_threshold": self.selected_threshold,
            "loss_limit": self.loss_limit,
            "review_cost": self.review_cost,
            "alpha": self.alpha,
            "stakes": list(self.stakes),
            "prompt_count": self.prompt_count,
            "candidates": [candidate.to_dict() for candidate in self.candidates],
            "guarantee": (
                "Each certified fixed policy has expected prompt-level review loss below "
                "the declared limit under the independence, boundedness, fixed-family, "
                "and sampling assumptions in the RADAR documentation."
            ),
            "selection": (
                "The selected policy has maximum observed coverage among simultaneously "
                "certified policies; coverage depends only on frozen scores and thresholds."
            ),
            "sequential_order": (
                "First prompt occurrence in the policy table; this order must be fixed "
                "independently of outcomes for sequential interpretation."
            ),
        }


def certify_review_policy(
    dataset: RadarDataset,
    scores: ArrayLike,
    *,
    thresholds: tuple[float, ...],
    review_cost: float,
    loss_limit: float,
    alpha: float = 0.05,
    stakes: tuple[float, ...] = DEFAULT_STAKES,
) -> PolicyReport:
    """Certify a fixed family of review thresholds on a fresh labeled role.

    An answer is accepted when its frozen score is at least the candidate
    threshold. Accepted mistakes cost ``1 - label`` and reviewed answers cost
    ``review_cost``. The betting test targets prompt-level expected loss and
    applies a family-wise threshold over the declared candidate family.
    """

    labels = dataset.require_labels()
    predictions = probability_vector(scores, "policy scores")
    if len(predictions) != dataset.row_count:
        raise ValidationError("policy score count does not match the dataset")
    if not thresholds:
        raise ValidationError("policy thresholds must be nonempty")
    raw_thresholds = np.asarray(thresholds)
    if raw_thresholds.dtype.kind == "b":
        raise ValidationError("policy thresholds must be numeric, not Boolean")
    try:
        threshold_array = np.asarray(thresholds, dtype=np.float64)
    except (TypeError, ValueError) as exc:
        raise ValidationError("policy thresholds must be numeric") from exc
    if (
        threshold_array.ndim != 1
        or not np.all(np.isfinite(threshold_array))
        or np.any((threshold_array < 0.0) | (threshold_array > 1.0))
        or len(np.unique(threshold_array)) != len(threshold_array)
    ):
        raise ValidationError("policy thresholds must be unique finite values in [0, 1]")
    for value, name, inclusive in (
        (review_cost, "review_cost", True),
        (loss_limit, "loss_limit", False),
        (alpha, "alpha", False),
    ):
        if isinstance(value, bool) or not np.isfinite(value):
            raise ValidationError(f"{name} must be finite")
        if inclusive:
            valid = 0.0 <= value <= 1.0
        else:
            valid = 0.0 < value < 1.0
        if not valid:
            interval = "[0, 1]" if inclusive else "(0, 1)"
            raise ValidationError(f"{name} must lie in {interval}")
    stake_array = _stake_array(stakes)
    log_threshold = log(len(threshold_array) / alpha)
    results: list[PolicyCandidate] = []
    weights = dataset.weights
    for threshold in threshold_array:
        accepted = predictions >= threshold
        row_losses = np.where(accepted, 1.0 - labels, review_cost)
        _, prompt_losses = dataset.reduce_by_prompt(row_losses)
        log_e_value, first = _policy_evalue(
            prompt_losses,
            loss_limit=float(loss_limit),
            stakes=stake_array,
            log_threshold=log_threshold,
        )
        coverage = float(np.sum(weights * accepted))
        accepted_weight = float(np.sum(weights * accepted))
        accepted_error = (
            None
            if accepted_weight == 0.0
            else float(np.sum(weights * accepted * (1.0 - labels)) / accepted_weight)
        )
        results.append(
            PolicyCandidate(
                threshold=float(threshold),
                empirical_loss=float(prompt_losses.mean()),
                coverage=coverage,
                review_fraction=1.0 - coverage,
                accepted_error=accepted_error,
                log_e_value=log_e_value,
                log_threshold=log_threshold,
                certified=log_e_value >= log_threshold,
                first_certified_prompt=first,
            )
        )
    certified = [candidate for candidate in results if candidate.certified]
    selected = (
        None
        if not certified
        else min(
            certified,
            key=lambda candidate: (
                -candidate.coverage,
                candidate.threshold,
            ),
        ).threshold
    )
    return PolicyReport(
        loss_limit=float(loss_limit),
        review_cost=float(review_cost),
        alpha=float(alpha),
        stakes=tuple(float(value) for value in stake_array),
        prompt_count=dataset.prompt_count,
        candidates=tuple(results),
        selected_threshold=selected,
    )
