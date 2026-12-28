"""Calibrator interfaces and the unchanged-score baseline."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any, ClassVar

from numpy.typing import ArrayLike

from radar.validation import FloatArray, probability_vector

CALIBRATOR_SCHEMA = "radar-calibrator-v1"


class BaseCalibrator(ABC):
    """A serializable map from a score in [0, 1] to a score in [0, 1]."""

    model_type: ClassVar[str]

    @abstractmethod
    def fit(
        self,
        scores: ArrayLike,
        targets: ArrayLike,
        *,
        sample_weight: ArrayLike | None = None,
    ) -> BaseCalibrator:
        """Fit and return this calibrator."""

    @abstractmethod
    def predict(self, scores: ArrayLike) -> FloatArray:
        """Apply the fitted map."""

    @abstractmethod
    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-safe, non-executable model representation."""

    @abstractmethod
    def max_deviation(self) -> float:
        """Return a certified upper bound on sup_p |calibrator(p) - p|."""


class IdentityCalibrator(BaseCalibrator):
    model_type = "identity"

    def fit(
        self,
        scores: ArrayLike,
        targets: ArrayLike,
        *,
        sample_weight: ArrayLike | None = None,
    ) -> IdentityCalibrator:
        probability_vector(scores, "scores")
        probability_vector(targets, "targets")
        return self

    def predict(self, scores: ArrayLike) -> FloatArray:
        return probability_vector(scores, "scores").copy()

    def to_dict(self) -> dict[str, Any]:
        return {"schema": CALIBRATOR_SCHEMA, "model_type": self.model_type}

    def max_deviation(self) -> float:
        return 0.0
