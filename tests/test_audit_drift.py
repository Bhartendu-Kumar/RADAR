from __future__ import annotations

import numpy as np
import pytest

from radar.audit import AuditConfig, clustered_kernel_audit
from radar.data import RadarDataset
from radar.drift import drift_report
from radar.errors import AuditError, ValidationError


def test_linear_clustered_audit_detects_feature_aligned_residual() -> None:
    prompts = 160
    feature = np.tile([0.0, 1.0], prompts // 2)
    labels = feature.copy()
    data = RadarDataset.from_arrays(
        prompt_ids=[f"p-{index}" for index in range(prompts)],
        scores=np.full(prompts, 0.5),
        labels=labels,
        features=feature[:, None],
        feature_names=("group",),
    )
    report = clustered_kernel_audit(
        data,
        np.full(prompts, 0.5),
        config=AuditConfig(kernel="linear", bootstrap_draws=499, seed=3),
    )
    assert report.rejected
    assert report.p_value <= 0.01
    assert report.feature_moments[0]["feature"] == "group"


def test_audit_rejects_degenerate_prompt_covariance() -> None:
    data = RadarDataset.from_arrays(
        prompt_ids=["p1", "p2", "p3"],
        scores=[0.0, 0.0, 0.0],
        labels=[0.0, 0.0, 0.0],
        features=[[1.0], [1.0], [1.0]],
    )
    with pytest.raises(AuditError, match="degenerate"):
        clustered_kernel_audit(
            data,
            data.scores,
            config=AuditConfig(kernel="linear", bootstrap_draws=99),
        )


def test_rbf_random_feature_audit_is_reproducible() -> None:
    rng = np.random.default_rng(7)
    features = rng.normal(size=(80, 2))
    labels = (features[:, 0] > 0).astype(float)
    data = RadarDataset.from_arrays(
        prompt_ids=[f"p-{index}" for index in range(80)],
        scores=np.full(80, 0.5),
        labels=labels,
        features=features,
    )
    config = AuditConfig(kernel="rbf_rff", random_features=64, bootstrap_draws=199, seed=9)
    first = clustered_kernel_audit(data, data.scores, config=config)
    second = clustered_kernel_audit(data, data.scores, config=config)
    assert first.to_dict() == second.to_dict()


def test_drift_report_is_descriptive_and_prompt_weighted() -> None:
    reference = RadarDataset.from_arrays(
        prompt_ids=["a", "b"], scores=[0.1, 0.2], probe_predictions=[0.2, 0.3]
    )
    target = RadarDataset.from_arrays(
        prompt_ids=["c", "d"], scores=[0.8, 0.9], probe_predictions=[0.7, 0.8]
    )
    report = drift_report(reference, target, bins=5)
    assert report["status"] == "descriptive_only"
    assert report["score_wasserstein"] > 0.5
    assert report["probe_wasserstein"] > 0.4


@pytest.mark.parametrize(
    "arguments",
    [
        {"kernel": "unknown"},
        {"rbf_gamma": 0.0},
        {"random_features": 1},
        {"random_features": 8193},
        {"bootstrap_draws": 10},
        {"bootstrap_draws": 100_001},
        {"alpha": 1.0},
        {"seed": -1},
    ],
)
def test_audit_configuration_rejects_invalid_values(arguments) -> None:
    with pytest.raises(ValidationError):
        AuditConfig(**arguments)


def test_rbf_audit_rejects_oversized_realized_feature_map() -> None:
    rows = 1300
    data = RadarDataset.from_arrays(
        prompt_ids=[f"p-{index}" for index in range(rows)],
        scores=np.full(rows, 0.5),
        labels=np.tile([0.0, 1.0], rows // 2),
        features=np.ones((rows, 1)),
    )
    with pytest.raises(AuditError, match="memory budget"):
        clustered_kernel_audit(
            data,
            data.scores,
            config=AuditConfig(random_features=8192, bootstrap_draws=99),
        )
