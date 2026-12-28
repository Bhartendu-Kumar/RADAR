"""Monotone temperature and Platt recalibration."""

from __future__ import annotations

from typing import Any, ClassVar

import numpy as np
from numpy.typing import ArrayLike
from scipy.optimize import minimize
from scipy.special import expit

from radar.calibrators.base import CALIBRATOR_SCHEMA, BaseCalibrator
from radar.errors import CalibrationError, ValidationError
from radar.validation import FloatArray, positive_weights, probability_vector

_EPSILON = 1e-12


def _logits(scores: FloatArray) -> FloatArray:
    clipped = np.clip(scores, _EPSILON, 1.0 - _EPSILON)
    return np.log(clipped) - np.log1p(-clipped)


def _fit_inputs(
    scores: ArrayLike,
    targets: ArrayLike,
    sample_weight: ArrayLike | None,
) -> tuple[FloatArray, FloatArray, FloatArray]:
    x = probability_vector(scores, "scores")
    y = probability_vector(targets, "targets")
    if len(x) != len(y):
        raise ValidationError("scores and targets must have the same length")
    weights = (
        np.ones(len(x), dtype=np.float64)
        if sample_weight is None
        else positive_weights(sample_weight, len(x))
    )
    weights = weights / weights.sum()
    return _logits(x), y, weights


def _cross_entropy(probability: FloatArray, target: FloatArray, weight: FloatArray) -> float:
    p = np.clip(probability, _EPSILON, 1.0 - _EPSILON)
    return float(-np.sum(weight * (target * np.log(p) + (1.0 - target) * np.log1p(-p))))


class TemperatureCalibrator(BaseCalibrator):
    model_type: ClassVar[str] = "temperature"

    def __init__(self, temperature: float | None = None) -> None:
        self.temperature = temperature

    def fit(
        self,
        scores: ArrayLike,
        targets: ArrayLike,
        *,
        sample_weight: ArrayLike | None = None,
    ) -> TemperatureCalibrator:
        logits, y, weights = _fit_inputs(scores, targets, sample_weight)

        def objective(parameters: np.ndarray) -> float:
            temperature = float(np.exp(parameters[0]))
            return _cross_entropy(expit(logits / temperature), y, weights)

        result = minimize(objective, np.zeros(1), method="L-BFGS-B", bounds=[(-8.0, 8.0)])
        if not result.success or not np.all(np.isfinite(result.x)):
            raise CalibrationError("temperature optimization did not converge")
        self.temperature = float(np.exp(result.x[0]))
        return self

    def predict(self, scores: ArrayLike) -> FloatArray:
        if self.temperature is None or not np.isfinite(self.temperature) or self.temperature <= 0:
            raise CalibrationError("temperature calibrator has not been fit")
        return np.asarray(expit(_logits(probability_vector(scores, "scores")) / self.temperature))

    def to_dict(self) -> dict[str, Any]:
        if self.temperature is None:
            raise CalibrationError("temperature calibrator has not been fit")
        return {
            "schema": CALIBRATOR_SCHEMA,
            "model_type": self.model_type,
            "temperature": self.temperature,
        }

    @classmethod
    def from_dict(cls, value: dict[str, Any]) -> TemperatureCalibrator:
        temperature = value.get("temperature")
        if (
            isinstance(temperature, bool)
            or not isinstance(temperature, (int, float))
            or not np.isfinite(temperature)
            or temperature <= 0
        ):
            raise CalibrationError("serialized temperature must be positive and finite")
        return cls(float(temperature))

    def max_deviation(self) -> float:
        if self.temperature is None:
            raise CalibrationError("temperature calibrator has not been fit")
        return 1.0


class PlattCalibrator(BaseCalibrator):
    model_type: ClassVar[str] = "platt"

    def __init__(self, scale: float | None = None, intercept: float | None = None) -> None:
        self.scale = scale
        self.intercept = intercept

    def fit(
        self,
        scores: ArrayLike,
        targets: ArrayLike,
        *,
        sample_weight: ArrayLike | None = None,
    ) -> PlattCalibrator:
        logits, y, weights = _fit_inputs(scores, targets, sample_weight)

        def objective(parameters: np.ndarray) -> float:
            scale = float(np.exp(parameters[0]))
            probability = expit(scale * logits + parameters[1])
            return _cross_entropy(probability, y, weights)

        result = minimize(
            objective,
            np.zeros(2),
            method="L-BFGS-B",
            bounds=[(-8.0, 8.0), (-20.0, 20.0)],
        )
        if not result.success or not np.all(np.isfinite(result.x)):
            raise CalibrationError("Platt optimization did not converge")
        self.scale = float(np.exp(result.x[0]))
        self.intercept = float(result.x[1])
        return self

    def predict(self, scores: ArrayLike) -> FloatArray:
        if self.scale is None or self.intercept is None:
            raise CalibrationError("Platt calibrator has not been fit")
        values = expit(self.scale * _logits(probability_vector(scores, "scores")) + self.intercept)
        return np.asarray(values, dtype=np.float64)

    def to_dict(self) -> dict[str, Any]:
        if self.scale is None or self.intercept is None:
            raise CalibrationError("Platt calibrator has not been fit")
        return {
            "schema": CALIBRATOR_SCHEMA,
            "model_type": self.model_type,
            "scale": self.scale,
            "intercept": self.intercept,
        }

    @classmethod
    def from_dict(cls, value: dict[str, Any]) -> PlattCalibrator:
        scale = value.get("scale")
        intercept = value.get("intercept")
        if (
            isinstance(scale, bool)
            or not isinstance(scale, (int, float))
            or not np.isfinite(scale)
            or scale <= 0
            or isinstance(intercept, bool)
            or not isinstance(intercept, (int, float))
            or not np.isfinite(intercept)
        ):
            raise CalibrationError("serialized Platt parameters are invalid")
        return cls(float(scale), float(intercept))

    def max_deviation(self) -> float:
        if self.scale is None or self.intercept is None:
            raise CalibrationError("Platt calibrator has not been fit")
        return 1.0
