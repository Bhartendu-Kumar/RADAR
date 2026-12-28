"""Weighted isotonic calibration and Probe-Anchored Isotonic Calibration."""

from __future__ import annotations

from typing import Any, ClassVar

import numpy as np
from numpy.typing import ArrayLike

from radar.calibrators.base import CALIBRATOR_SCHEMA, BaseCalibrator
from radar.errors import CalibrationError, ValidationError
from radar.validation import (
    FloatArray,
    equal_prompt_weights,
    positive_weights,
    probability_vector,
)


def _pava(values: FloatArray, weights: FloatArray) -> FloatArray:
    levels: list[float] = []
    masses: list[float] = []
    starts: list[int] = []
    ends: list[int] = []
    for index, (value, weight) in enumerate(zip(values, weights, strict=True)):
        levels.append(float(value))
        masses.append(float(weight))
        starts.append(index)
        ends.append(index + 1)
        while len(levels) >= 2 and levels[-2] > levels[-1]:
            mass = masses[-2] + masses[-1]
            level = (levels[-2] * masses[-2] + levels[-1] * masses[-1]) / mass
            levels[-2:] = [level]
            masses[-2:] = [mass]
            starts[-2:] = [starts[-2]]
            ends[-2:] = [ends[-1]]
    fitted = np.empty_like(values)
    for level, start, end in zip(levels, starts, ends, strict=True):
        fitted[start:end] = level
    return fitted


class IsotonicCalibrator(BaseCalibrator):
    """Bounded nondecreasing least-squares calibration."""

    model_type: ClassVar[str] = "isotonic"

    def __init__(self) -> None:
        self.x_thresholds: FloatArray | None = None
        self.y_thresholds: FloatArray | None = None

    def fit(
        self,
        scores: ArrayLike,
        targets: ArrayLike,
        *,
        sample_weight: ArrayLike | None = None,
    ) -> IsotonicCalibrator:
        x = probability_vector(scores, "scores")
        y = probability_vector(targets, "targets")
        if len(x) != len(y):
            raise ValidationError("scores and targets must have the same length")
        weights = (
            np.ones(len(x), dtype=np.float64)
            if sample_weight is None
            else positive_weights(sample_weight, len(x))
        )
        order = np.argsort(x, kind="mergesort")
        x_sorted = x[order]
        y_sorted = y[order]
        w_sorted = weights[order]
        unique, starts = np.unique(x_sorted, return_index=True)
        mass = np.add.reduceat(w_sorted, starts)
        target_sum = np.add.reduceat(w_sorted * y_sorted, starts)
        target_mean = target_sum / mass
        fitted = np.clip(_pava(target_mean, mass), 0.0, 1.0)
        self.x_thresholds = unique.astype(np.float64)
        self.y_thresholds = fitted.astype(np.float64)
        return self

    def _knots(self) -> tuple[FloatArray, FloatArray]:
        if self.x_thresholds is None or self.y_thresholds is None:
            raise CalibrationError("isotonic calibrator has not been fit")
        return self.x_thresholds, self.y_thresholds

    def predict(self, scores: ArrayLike) -> FloatArray:
        x, y = self._knots()
        values = probability_vector(scores, "scores")
        return np.interp(values, x, y, left=y[0], right=y[-1]).astype(np.float64)

    def to_dict(self) -> dict[str, Any]:
        x, y = self._knots()
        return {
            "schema": CALIBRATOR_SCHEMA,
            "model_type": self.model_type,
            "x_thresholds": x.tolist(),
            "y_thresholds": y.tolist(),
        }

    @classmethod
    def from_dict(cls, value: dict[str, Any]) -> IsotonicCalibrator:
        instance = cls()
        if "x_thresholds" not in value or "y_thresholds" not in value:
            raise CalibrationError("serialized isotonic thresholds are missing")
        x = probability_vector(value["x_thresholds"], "x_thresholds")
        y = probability_vector(value["y_thresholds"], "y_thresholds")
        if len(x) != len(y) or np.any(np.diff(x) <= 0.0) or np.any(np.diff(y) < 0.0):
            raise CalibrationError("serialized isotonic thresholds are not monotone")
        instance.x_thresholds = x
        instance.y_thresholds = y
        return instance

    def max_deviation(self) -> float:
        x, _ = self._knots()
        points = np.unique(np.concatenate(([0.0], x, [1.0])))
        return float(np.max(np.abs(self.predict(points) - points)))


class PAICCalibrator(IsotonicCalibrator):
    """PAIC with equal total weight for every calibration prompt."""

    model_type = "paic"

    def fit(
        self,
        scores: ArrayLike,
        targets: ArrayLike,
        *,
        sample_weight: ArrayLike | None = None,
        prompt_ids: ArrayLike | None = None,
    ) -> PAICCalibrator:
        if sample_weight is not None:
            raise ValidationError("PAIC computes its weights from prompt_ids")
        if prompt_ids is None:
            raise ValidationError("PAIC requires prompt_ids for equal-prompt weighting")
        weights = equal_prompt_weights(prompt_ids)
        super().fit(scores, targets, sample_weight=weights)
        return self

    @classmethod
    def from_dict(cls, value: dict[str, Any]) -> PAICCalibrator:
        base = IsotonicCalibrator.from_dict(value)
        instance = cls()
        instance.x_thresholds = base.x_thresholds
        instance.y_thresholds = base.y_thresholds
        return instance
