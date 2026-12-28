from __future__ import annotations

import json

import numpy as np
import pytest

from radar.calibrators import (
    IdentityCalibrator,
    IsotonicCalibrator,
    PAICCalibrator,
    PlattCalibrator,
    TemperatureCalibrator,
    calibrator_from_dict,
    load_calibrator,
    save_calibrator,
)
from radar.errors import ArtifactError, CalibrationError


def test_isotonic_pools_decreasing_targets_and_clips_outside_range() -> None:
    model = IsotonicCalibrator().fit(
        [0.2, 0.4, 0.6, 0.8],
        [0.1, 0.9, 0.4, 1.0],
    )
    predictions = model.predict([0.0, 0.2, 0.5, 0.8, 1.0])
    assert np.all(np.diff(predictions) >= 0.0)
    assert predictions[0] == pytest.approx(0.1)
    assert predictions[-1] == pytest.approx(1.0)
    assert 0.0 <= model.max_deviation() <= 1.0


def test_duplicate_scores_receive_weighted_mean() -> None:
    model = IsotonicCalibrator().fit(
        [0.5, 0.5],
        [0.0, 1.0],
        sample_weight=[1.0, 3.0],
    )
    assert model.predict([0.5])[0] == pytest.approx(0.75)


def test_paic_assigns_equal_total_prompt_weight() -> None:
    model = PAICCalibrator().fit(
        [0.5, 0.5, 0.5],
        [0.0, 0.0, 1.0],
        prompt_ids=["many", "many", "single"],
    )
    assert model.predict([0.5])[0] == pytest.approx(0.5)


@pytest.mark.parametrize("model_class", [TemperatureCalibrator, PlattCalibrator])
def test_parametric_calibrators_fit_and_roundtrip(model_class) -> None:
    scores = np.linspace(0.05, 0.95, 100)
    targets = (scores > 0.65).astype(float)
    model = model_class().fit(scores, targets)
    predictions = model.predict(scores)
    assert np.all((0.0 <= predictions) & (predictions <= 1.0))
    rebuilt = calibrator_from_dict(model.to_dict())
    assert np.allclose(rebuilt.predict(scores), predictions)
    assert model.max_deviation() == 1.0


def test_json_model_roundtrip_and_overwrite_refusal(tmp_path) -> None:
    model = PAICCalibrator().fit(
        [0.2, 0.8],
        [0.1, 0.7],
        prompt_ids=["p1", "p2"],
    )
    path = tmp_path / "model.json"
    save_calibrator(model, path)
    loaded = load_calibrator(path)
    assert np.allclose(loaded.predict([0.1, 0.9]), model.predict([0.1, 0.9]))
    with pytest.raises(ArtifactError):
        save_calibrator(model, path)


def test_model_loader_rejects_executable_or_unknown_formats(tmp_path) -> None:
    path = tmp_path / "model.json"
    path.write_text(json.dumps({"schema": "other", "model_type": "pickle"}), encoding="utf-8")
    with pytest.raises(CalibrationError):
        load_calibrator(path)


def test_invalid_serialized_isotonic_knots_are_rejected() -> None:
    with pytest.raises(CalibrationError):
        calibrator_from_dict(
            {
                "schema": "radar-calibrator-v1",
                "model_type": "isotonic",
                "x_thresholds": [0.8, 0.2],
                "y_thresholds": [0.1, 0.9],
            }
        )


def test_identity_and_unfit_models_surface_errors() -> None:
    identity = IdentityCalibrator()
    assert identity.fit([0.2], [1.0]).predict([0.3]).tolist() == [0.3]
    assert identity.max_deviation() == 0.0
    assert calibrator_from_dict(identity.to_dict()).predict([0.4]).tolist() == [0.4]
    for model in (IsotonicCalibrator(), TemperatureCalibrator(), PlattCalibrator()):
        with pytest.raises(CalibrationError):
            model.predict([0.5])


def test_loader_rejects_invalid_json(tmp_path) -> None:
    path = tmp_path / "broken.json"
    path.write_text("{", encoding="utf-8")
    with pytest.raises(CalibrationError):
        load_calibrator(path)
