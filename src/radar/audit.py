"""Prompt-clustered feature-aware residual audit."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Literal

import numpy as np
from numpy.typing import ArrayLike

from radar.data import RadarDataset
from radar.errors import AuditError, ValidationError
from radar.validation import FloatArray, probability_vector

MAX_RANDOM_FEATURES = 8192
MAX_BOOTSTRAP_DRAWS = 100_000
_MAX_RFF_ELEMENTS = 10_000_000
_MAX_MULTIPLIER_ELEMENTS = 1_000_000


@dataclass(frozen=True, slots=True)
class AuditConfig:
    kernel: Literal["linear", "rbf_rff"] = "rbf_rff"
    rbf_gamma: float = 1.0
    random_features: int = 512
    bootstrap_draws: int = 1999
    alpha: float = 0.05
    seed: int = 2027

    def __post_init__(self) -> None:
        if self.kernel not in {"linear", "rbf_rff"}:
            raise ValidationError("audit kernel must be 'linear' or 'rbf_rff'")
        if not np.isfinite(self.rbf_gamma) or self.rbf_gamma <= 0.0:
            raise ValidationError("rbf_gamma must be positive and finite")
        if (
            isinstance(self.random_features, bool)
            or not isinstance(self.random_features, int)
            or self.random_features < 2
            or self.random_features > MAX_RANDOM_FEATURES
        ):
            raise ValidationError(
                f"random_features must be an integer between 2 and {MAX_RANDOM_FEATURES}"
            )
        if (
            isinstance(self.bootstrap_draws, bool)
            or not isinstance(self.bootstrap_draws, int)
            or self.bootstrap_draws < 99
            or self.bootstrap_draws > MAX_BOOTSTRAP_DRAWS
        ):
            raise ValidationError(
                f"bootstrap_draws must be an integer between 99 and {MAX_BOOTSTRAP_DRAWS}"
            )
        if not np.isfinite(self.alpha) or not 0.0 < self.alpha < 1.0:
            raise ValidationError("audit alpha must lie strictly between zero and one")
        if isinstance(self.seed, bool) or not isinstance(self.seed, int) or self.seed < 0:
            raise ValidationError("audit seed must be a nonnegative integer")


@dataclass(frozen=True, slots=True)
class AuditReport:
    statistic: float
    scaled_statistic: float
    p_value: float
    critical_value: float
    rejected: bool
    prompt_count: int
    row_count: int
    kernel: str
    feature_moments: tuple[dict[str, float | str], ...]
    config: AuditConfig

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema": "radar-diagnosis-report-v1",
            "statistic": self.statistic,
            "scaled_statistic": self.scaled_statistic,
            "p_value": self.p_value,
            "critical_value": self.critical_value,
            "rejected": self.rejected,
            "prompt_count": self.prompt_count,
            "row_count": self.row_count,
            "kernel": self.kernel,
            "feature_moments": list(self.feature_moments),
            "config": {
                "kernel": self.config.kernel,
                "rbf_gamma": self.config.rbf_gamma,
                "random_features": self.config.random_features,
                "bootstrap_draws": self.config.bootstrap_draws,
                "alpha": self.config.alpha,
                "seed": self.config.seed,
            },
            "interpretation": (
                "Rejection identifies residual mean structure visible to the fixed feature "
                "kernel. Non-rejection is not a safety or semantic-correctness certificate."
            ),
        }


def _kernel_features(features: FloatArray, config: AuditConfig) -> FloatArray:
    if config.kernel == "linear":
        return features
    rff_elements = (features.shape[0] + features.shape[1]) * config.random_features
    if rff_elements > _MAX_RFF_ELEMENTS:
        raise AuditError("the RBF random-feature map exceeds the 10,000,000-element memory budget")
    rng = np.random.default_rng(config.seed)
    projection = rng.normal(
        loc=0.0,
        scale=np.sqrt(2.0 * config.rbf_gamma),
        size=(features.shape[1], config.random_features),
    )
    phase = rng.uniform(0.0, 2.0 * np.pi, size=config.random_features)
    return np.sqrt(2.0 / config.random_features) * np.cos(features @ projection + phase)


def clustered_kernel_audit(
    dataset: RadarDataset,
    predictions: ArrayLike,
    *,
    config: AuditConfig | None = None,
) -> AuditReport:
    """Test feature-aligned residual means with prompts as sampling units."""

    settings = AuditConfig() if config is None else config
    y = dataset.require_labels()
    features = dataset.require_features()
    scores = probability_vector(predictions, "predictions")
    if len(scores) != dataset.row_count:
        raise ValidationError("prediction count does not match the dataset")
    if dataset.prompt_count < 2:
        raise AuditError("the clustered audit requires at least two prompts")
    residual = y - scores
    phi = _kernel_features(features, settings)
    _, zeta = dataset.reduce_by_prompt(residual[:, None] * phi)
    prompt_count = len(zeta)
    summed = zeta.sum(axis=0)
    diagonal = float(np.sum(zeta * zeta))
    statistic = (float(np.dot(summed, summed)) - diagonal) / (prompt_count * (prompt_count - 1))
    centered = zeta - zeta.mean(axis=0, keepdims=True)
    if float(np.max(np.abs(centered))) <= 64.0 * np.finfo(np.float64).eps:
        raise AuditError("the prompt-level residual-feature covariance is degenerate")
    if prompt_count > _MAX_MULTIPLIER_ELEMENTS:
        raise AuditError("the prompt count exceeds the multiplier-bootstrap memory budget")
    rng = np.random.default_rng(settings.seed + 1)
    draws = np.empty(settings.bootstrap_draws, dtype=np.float64)
    row_norm = np.sum(centered * centered, axis=1)
    batch_size = min(256, max(1, _MAX_MULTIPLIER_ELEMENTS // prompt_count))
    for start in range(0, settings.bootstrap_draws, batch_size):
        size = min(batch_size, settings.bootstrap_draws - start)
        multipliers = rng.normal(size=(size, prompt_count))
        weighted_sum = multipliers @ centered
        off_diagonal = np.sum(weighted_sum * weighted_sum, axis=1)
        off_diagonal -= (multipliers * multipliers) @ row_norm
        draws[start : start + size] = off_diagonal / (prompt_count - 1)
    scaled = prompt_count * statistic
    critical = float(np.quantile(draws, 1.0 - settings.alpha, method="higher"))
    p_value = float((1 + np.count_nonzero(draws >= scaled)) / (len(draws) + 1))
    weights = dataset.weights
    moments = np.sum(weights[:, None] * residual[:, None] * features, axis=0)
    named_moment_list: list[dict[str, float | str]] = [
        {
            "feature": name,
            "residual_moment": float(value),
            "absolute_residual_moment": abs(float(value)),
        }
        for name, value in sorted(
            zip(dataset.feature_names, moments, strict=True),
            key=lambda item: (-abs(float(item[1])), item[0]),
        )
    ]
    return AuditReport(
        statistic=float(statistic),
        scaled_statistic=float(scaled),
        p_value=p_value,
        critical_value=critical,
        rejected=bool(scaled > critical),
        prompt_count=prompt_count,
        row_count=dataset.row_count,
        kernel=settings.kernel,
        feature_moments=tuple(named_moment_list),
        config=settings,
    )
