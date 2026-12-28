"""Validated in-memory representation of RADAR data."""

from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np
from numpy.typing import ArrayLike

from radar.errors import ValidationError
from radar.validation import (
    FloatArray,
    StringArray,
    aligned_length,
    equal_prompt_weights,
    feature_matrix,
    id_vector,
    probability_vector,
    prompt_means,
)


@dataclass(frozen=True, slots=True)
class RadarDataset:
    """One answer-level table with prompts as the independent sampling units."""

    prompt_ids: StringArray
    scores: FloatArray
    labels: FloatArray | None = None
    probe_predictions: FloatArray | None = None
    features: FloatArray | None = None
    feature_names: tuple[str, ...] = ()
    row_ids: StringArray | None = None

    def __post_init__(self) -> None:
        prompt_ids = id_vector(self.prompt_ids, "prompt_ids")
        scores = probability_vector(self.scores, "scores")
        labels = None if self.labels is None else probability_vector(self.labels, "labels")
        probe = (
            None
            if self.probe_predictions is None
            else probability_vector(self.probe_predictions, "probe_predictions")
        )
        features = None if self.features is None else feature_matrix(self.features)
        row_ids = None if self.row_ids is None else id_vector(self.row_ids, "row_ids")
        aligned_length(
            len(scores),
            prompt_ids=prompt_ids,
            labels=labels,
            probe_predictions=probe,
            features=features,
            row_ids=row_ids,
        )
        if row_ids is not None and len(np.unique(row_ids)) != len(row_ids):
            raise ValidationError("row_ids must be unique")
        feature_names = tuple(self.feature_names)
        if features is None and feature_names:
            raise ValidationError("feature_names were supplied without features")
        if features is not None:
            if not feature_names:
                feature_names = tuple(f"feature_{index}" for index in range(features.shape[1]))
            if len(feature_names) != features.shape[1] or len(set(feature_names)) != len(
                feature_names
            ):
                raise ValidationError("feature_names must uniquely name every feature column")
        prompt_ids = prompt_ids.copy()
        scores = scores.copy()
        labels = None if labels is None else labels.copy()
        probe = None if probe is None else probe.copy()
        features = None if features is None else features.copy()
        row_ids = None if row_ids is None else row_ids.copy()
        for array in (prompt_ids, scores, labels, probe, features, row_ids):
            if array is not None:
                array.flags.writeable = False
        object.__setattr__(self, "prompt_ids", prompt_ids)
        object.__setattr__(self, "scores", scores)
        object.__setattr__(self, "labels", labels)
        object.__setattr__(self, "probe_predictions", probe)
        object.__setattr__(self, "features", features)
        object.__setattr__(self, "feature_names", feature_names)
        object.__setattr__(self, "row_ids", row_ids)

    @classmethod
    def from_arrays(
        cls,
        *,
        prompt_ids: ArrayLike,
        scores: ArrayLike,
        labels: ArrayLike | None = None,
        probe_predictions: ArrayLike | None = None,
        features: ArrayLike | None = None,
        feature_names: tuple[str, ...] = (),
        row_ids: ArrayLike | None = None,
    ) -> RadarDataset:
        return cls(
            prompt_ids=np.asarray(prompt_ids),
            scores=np.asarray(scores),
            labels=None if labels is None else np.asarray(labels),
            probe_predictions=(
                None if probe_predictions is None else np.asarray(probe_predictions)
            ),
            features=None if features is None else np.asarray(features),
            feature_names=feature_names,
            row_ids=None if row_ids is None else np.asarray(row_ids),
        )

    @property
    def row_count(self) -> int:
        return len(self.scores)

    @property
    def prompt_count(self) -> int:
        return len(np.unique(self.prompt_ids))

    @property
    def weights(self) -> FloatArray:
        return equal_prompt_weights(self.prompt_ids)

    def reduce_by_prompt(self, values: ArrayLike) -> tuple[StringArray, FloatArray]:
        return prompt_means(values, self.prompt_ids)

    def require_labels(self) -> FloatArray:
        if self.labels is None:
            raise ValidationError("this operation requires labels")
        return self.labels

    def require_probe(self) -> FloatArray:
        if self.probe_predictions is None:
            raise ValidationError("this operation requires probe predictions")
        return self.probe_predictions

    def require_features(self) -> FloatArray:
        if self.features is None:
            raise ValidationError("this operation requires numeric features")
        return self.features

    def with_probe(self, predictions: ArrayLike) -> RadarDataset:
        return replace(
            self,
            probe_predictions=probability_vector(predictions, "probe_predictions"),
        )
