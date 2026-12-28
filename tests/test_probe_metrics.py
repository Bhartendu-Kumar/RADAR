from __future__ import annotations

import numpy as np
import pytest

from radar.data import RadarDataset
from radar.metrics import calibration_report, review_policy_report
from radar.probes import LogisticProbe


def test_logistic_probe_learns_bounded_feature_signal_and_roundtrips() -> None:
    features = np.column_stack([np.linspace(-2.0, 2.0, 200), np.tile([0.0, 1.0], 100)])
    labels = (features[:, 0] + features[:, 1] > 0.5).astype(float)
    model = LogisticProbe(l2=0.01).fit(features, labels)
    predictions = model.predict(features)
    assert np.all((0.0 <= predictions) & (predictions <= 1.0))
    assert predictions[labels == 1].mean() > predictions[labels == 0].mean()
    rebuilt = LogisticProbe.from_dict(model.to_dict())
    assert np.allclose(rebuilt.predict(features), predictions)


def test_logistic_probe_handles_constant_labels() -> None:
    model = LogisticProbe().fit([[0.0], [1.0]], [1.0, 1.0])
    assert np.all(model.predict([[2.0], [3.0]]) > 0.99)


def test_calibration_report_uses_equal_prompt_weight() -> None:
    data = RadarDataset.from_arrays(
        prompt_ids=["many", "many", "single"],
        scores=[0.0, 0.0, 1.0],
        labels=[0.0, 0.0, 0.0],
    )
    report = calibration_report(data, data.scores, bins=2)
    assert report["brier"] == pytest.approx(0.5)
    assert report["ece"] == pytest.approx(0.5)
    assert report["prompt_count"] == 2


def test_review_policy_retains_zero_coverage_as_undefined_error() -> None:
    data = RadarDataset.from_arrays(
        prompt_ids=["p1", "p2"],
        scores=[0.1, 0.2],
        labels=[0.0, 1.0],
    )
    report = review_policy_report(data, data.scores, review_cost=0.1)
    assert report["coverage"] == 0.0
    assert report["accepted_error"] is None
    assert report["loss"] == pytest.approx(0.1)
