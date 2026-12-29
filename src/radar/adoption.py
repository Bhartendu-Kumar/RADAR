"""Finite-sample paired-betting gate for adopting confidence repairs."""

from __future__ import annotations

from dataclasses import dataclass
from math import log
from typing import Any

import numpy as np
from numpy.typing import ArrayLike

from radar.data import RadarDataset
from radar.errors import AdoptionError, ValidationError
from radar.validation import FloatArray, probability_vector

DEFAULT_STAKES = (0.05, 0.10, 0.25, 0.50, 0.90)


def _logsumexp(values: FloatArray) -> float:
    maximum = float(np.max(values))
    return maximum + float(np.log(np.sum(np.exp(values - maximum))))


@dataclass(frozen=True, slots=True)
class CandidateAdoption:
    name: str
    mean_loss_difference: float
    max_score_change: float
    loss_difference_bound: float
    log_e_value: float
    log_threshold: float
    certified: bool
    first_certified_prompt: int | None

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "mean_loss_difference": self.mean_loss_difference,
            "max_score_change": self.max_score_change,
            "loss_difference_bound": self.loss_difference_bound,
            "log_e_value": self.log_e_value,
            "log_threshold": self.log_threshold,
            "certified": self.certified,
            "first_certified_prompt": self.first_certified_prompt,
        }


@dataclass(frozen=True, slots=True)
class AdoptionReport:
    selected: str
    baseline: str
    alpha: float
    stakes: tuple[float, ...]
    prompt_count: int
    candidates: tuple[CandidateAdoption, ...]

    @property
    def adopted(self) -> bool:
        return self.selected != self.baseline

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema": "radar-adoption-report-v1",
            "selected": self.selected,
            "baseline": self.baseline,
            "adopted": self.adopted,
            "alpha": self.alpha,
            "stakes": list(self.stakes),
            "prompt_count": self.prompt_count,
            "candidates": [candidate.to_dict() for candidate in self.candidates],
            "guarantee": (
                "Controls false adoption for the fixed candidate family under the "
                "independence, boundedness, and sampling conditions in the RADAR paper."
            ),
            "sequential_order": (
                "First prompt occurrence in the adoption table; this order must be fixed "
                "independently of outcomes for sequential interpretation."
            ),
        }


def _candidate_evalue(
    prompt_differences: FloatArray,
    bound: float,
    stakes: FloatArray,
    threshold: float,
) -> tuple[float, int | None]:
    if bound == 0.0:
        if np.any(prompt_differences != 0.0):
            raise AdoptionError("zero certified bound contradicts nonzero loss differences")
        return 0.0, None
    if np.any(np.abs(prompt_differences) > bound + 1e-10):
        raise AdoptionError("observed contrast exceeds its certified whole-domain bound")
    normalized = prompt_differences / bound
    log_products = np.zeros(len(stakes), dtype=np.float64)
    first: int | None = None
    final = 0.0
    for index, value in enumerate(normalized, start=1):
        factors = 1.0 - stakes * value
        if np.any(factors <= 0.0):
            raise AdoptionError("betting factor is nonpositive under the supplied bound")
        log_products += np.log(factors)
        final = _logsumexp(log_products) - log(len(stakes))
        if first is None and final >= threshold:
            first = index
    return final, first


def paired_betting_adoption(
    dataset: RadarDataset,
    *,
    baseline_scores: ArrayLike,
    candidates: dict[str, ArrayLike],
    max_score_changes: dict[str, float],
    baseline_name: str = "original",
    alpha: float = 0.05,
    stakes: tuple[float, ...] = DEFAULT_STAKES,
) -> AdoptionReport:
    """Certify fixed candidate improvements over a fixed baseline.

    Candidate order is the insertion order of ``candidates`` and is the fixed
    tie order. Negative mean loss differences favor the candidate.
    """

    y = dataset.require_labels()
    baseline = probability_vector(baseline_scores, "baseline_scores")
    if len(baseline) != dataset.row_count:
        raise ValidationError("baseline score count does not match the dataset")
    if not candidates:
        raise ValidationError("at least one candidate is required")
    if not isinstance(baseline_name, str) or not baseline_name.strip():
        raise ValidationError("baseline_name must be a nonempty string")
    if any(not isinstance(name, str) or not name.strip() for name in candidates):
        raise ValidationError("candidate names must be nonempty strings")
    if baseline_name in candidates:
        raise ValidationError("baseline_name must be distinct from every candidate name")
    if set(candidates) != set(max_score_changes):
        raise ValidationError("max_score_changes must name exactly the candidate family")
    if not np.isfinite(alpha) or not 0.0 < alpha < 1.0:
        raise ValidationError("alpha must lie strictly between zero and one")
    stake_array = np.asarray(stakes, dtype=np.float64)
    if (
        stake_array.ndim != 1
        or not len(stake_array)
        or not np.all(np.isfinite(stake_array))
        or np.any((stake_array <= 0.0) | (stake_array >= 1.0))
        or len(np.unique(stake_array)) != len(stake_array)
    ):
        raise ValidationError("stakes must be unique finite values strictly between 0 and 1")
    threshold = log(len(candidates) / alpha)
    baseline_losses = (y - baseline) ** 2
    results: list[CandidateAdoption] = []
    for name, raw_scores in candidates.items():
        scores = probability_vector(raw_scores, f"candidate {name}")
        if len(scores) != dataset.row_count:
            raise ValidationError(f"candidate {name!r} has the wrong row count")
        delta = max_score_changes[name]
        if not np.isfinite(delta) or not 0.0 <= delta <= 1.0:
            raise ValidationError(f"max score change for {name!r} must lie in [0, 1]")
        observed_change = float(np.max(np.abs(scores - baseline)))
        if observed_change > delta + 1e-10:
            raise AdoptionError(f"candidate {name!r} exceeds its certified maximum score change")
        row_difference = (y - scores) ** 2 - baseline_losses
        _, prompt_difference = dataset.reduce_by_prompt(row_difference)
        bound = float(delta * (2.0 - delta))
        log_e_value, first = _candidate_evalue(prompt_difference, bound, stake_array, threshold)
        results.append(
            CandidateAdoption(
                name=name,
                mean_loss_difference=float(prompt_difference.mean()),
                max_score_change=float(delta),
                loss_difference_bound=bound,
                log_e_value=log_e_value,
                log_threshold=threshold,
                certified=log_e_value >= threshold,
                first_certified_prompt=first,
            )
        )
    eligible = [result for result in results if result.certified]
    selected = (
        baseline_name
        if not eligible
        else min(
            eligible,
            key=lambda result: (
                result.mean_loss_difference,
                next(index for index, item in enumerate(results) if item.name == result.name),
            ),
        ).name
    )
    return AdoptionReport(
        selected=selected,
        baseline=baseline_name,
        alpha=float(alpha),
        stakes=tuple(float(value) for value in stake_array),
        prompt_count=dataset.prompt_count,
        candidates=tuple(results),
    )
