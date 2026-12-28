"""A small provider-neutral correctness probe for end-to-end RADAR runs."""

from __future__ import annotations

from typing import Any

import numpy as np
from numpy.typing import ArrayLike
from scipy.optimize import minimize
from scipy.special import expit

from radar.errors import CalibrationError, ValidationError
from radar.validation import (
    FloatArray,
    feature_matrix,
    positive_weights,
    probability_vector,
)

PROBE_SCHEMA = "radar-probe-v1"


class LogisticProbe:
    """Weighted L2-regularized logistic probe with bounded predictions."""

    def __init__(self, *, l2: float = 1.0) -> None:
        if not np.isfinite(l2) or l2 < 0.0:
            raise ValidationError("probe l2 must be finite and nonnegative")
        self.l2 = float(l2)
        self.mean: FloatArray | None = None
        self.scale: FloatArray | None = None
        self.coef: FloatArray | None = None
        self.intercept: float | None = None

    def fit(
        self,
        features: ArrayLike,
        labels: ArrayLike,
        *,
        sample_weight: ArrayLike | None = None,
    ) -> LogisticProbe:
        x = feature_matrix(features)
        y = probability_vector(labels, "labels")
        if len(x) != len(y):
            raise ValidationError("features and labels must have the same length")
        weights = (
            np.ones(len(y), dtype=np.float64)
            if sample_weight is None
            else positive_weights(sample_weight, len(y))
        )
        weights = weights / weights.sum()
        mean = np.sum(weights[:, None] * x, axis=0)
        variance = np.sum(weights[:, None] * (x - mean) ** 2, axis=0)
        scale = np.sqrt(np.maximum(variance, 1e-12))
        standardized = (x - mean) / scale
        label_mean = float(np.sum(weights * y))
        if label_mean <= 1e-12 or label_mean >= 1.0 - 1e-12:
            self.mean = mean
            self.scale = scale
            self.coef = np.zeros(x.shape[1], dtype=np.float64)
            clipped = np.clip(label_mean, 1e-12, 1.0 - 1e-12)
            self.intercept = float(np.log(clipped) - np.log1p(-clipped))
            return self

        def objective(parameters: np.ndarray) -> tuple[float, np.ndarray]:
            coef = parameters[:-1]
            intercept = parameters[-1]
            logits = standardized @ coef + intercept
            probability = expit(logits)
            epsilon = 1e-12
            clipped = np.clip(probability, epsilon, 1.0 - epsilon)
            loss = -np.sum(weights * (y * np.log(clipped) + (1.0 - y) * np.log1p(-clipped)))
            loss += 0.5 * self.l2 * float(np.dot(coef, coef))
            residual = weights * (probability - y)
            gradient = np.concatenate(
                (standardized.T @ residual + self.l2 * coef, [residual.sum()])
            )
            return float(loss), gradient

        result = minimize(
            objective,
            np.zeros(x.shape[1] + 1, dtype=np.float64),
            method="L-BFGS-B",
            jac=True,
        )
        if not result.success or not np.all(np.isfinite(result.x)):
            raise CalibrationError("logistic probe optimization did not converge")
        self.mean = mean
        self.scale = scale
        self.coef = np.asarray(result.x[:-1], dtype=np.float64)
        self.intercept = float(result.x[-1])
        return self

    def predict(self, features: ArrayLike) -> FloatArray:
        if self.mean is None or self.scale is None or self.coef is None or self.intercept is None:
            raise CalibrationError("logistic probe has not been fit")
        x = feature_matrix(features)
        if x.shape[1] != len(self.coef):
            raise ValidationError(
                f"probe expected {len(self.coef)} features; received {x.shape[1]}"
            )
        return np.asarray(
            expit(((x - self.mean) / self.scale) @ self.coef + self.intercept),
            dtype=np.float64,
        )

    def to_dict(self) -> dict[str, Any]:
        if self.mean is None or self.scale is None or self.coef is None or self.intercept is None:
            raise CalibrationError("logistic probe has not been fit")
        return {
            "schema": PROBE_SCHEMA,
            "model_type": "logistic",
            "l2": self.l2,
            "mean": self.mean.tolist(),
            "scale": self.scale.tolist(),
            "coef": self.coef.tolist(),
            "intercept": self.intercept,
        }

    @classmethod
    def from_dict(cls, value: dict[str, Any]) -> LogisticProbe:
        if value.get("schema") != PROBE_SCHEMA or value.get("model_type") != "logistic":
            raise CalibrationError("unsupported probe schema")
        instance = cls(l2=float(value.get("l2", 1.0)))
        try:
            mean = np.asarray(value["mean"], dtype=np.float64)
            scale = np.asarray(value["scale"], dtype=np.float64)
            coef = np.asarray(value["coef"], dtype=np.float64)
            intercept = float(value["intercept"])
        except (KeyError, TypeError, ValueError) as exc:
            raise CalibrationError("serialized logistic probe is malformed") from exc
        if (
            mean.ndim != 1
            or not len(mean)
            or scale.shape != mean.shape
            or coef.shape != mean.shape
            or not np.all(np.isfinite(mean))
            or not np.all(np.isfinite(scale))
            or np.any(scale <= 0.0)
            or not np.all(np.isfinite(coef))
            or not np.isfinite(intercept)
        ):
            raise CalibrationError("serialized logistic probe parameters are invalid")
        instance.mean = mean
        instance.scale = scale
        instance.coef = coef
        instance.intercept = intercept
        return instance
