"""Public calibrator API and safe JSON reconstruction."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from radar.artifacts import atomic_write_json
from radar.calibrators.base import CALIBRATOR_SCHEMA, BaseCalibrator, IdentityCalibrator
from radar.calibrators.isotonic import IsotonicCalibrator, PAICCalibrator
from radar.calibrators.parametric import PlattCalibrator, TemperatureCalibrator
from radar.errors import CalibrationError

__all__ = [
    "BaseCalibrator",
    "IdentityCalibrator",
    "IsotonicCalibrator",
    "PAICCalibrator",
    "PlattCalibrator",
    "TemperatureCalibrator",
    "calibrator_from_dict",
    "load_calibrator",
    "save_calibrator",
]


def calibrator_from_dict(value: dict[str, Any]) -> BaseCalibrator:
    if not isinstance(value, dict) or value.get("schema") != CALIBRATOR_SCHEMA:
        raise CalibrationError("unsupported calibrator schema")
    model_type = value.get("model_type")
    if model_type == "identity":
        return IdentityCalibrator()
    if model_type == "isotonic":
        return IsotonicCalibrator.from_dict(value)
    if model_type == "paic":
        return PAICCalibrator.from_dict(value)
    if model_type == "temperature":
        return TemperatureCalibrator.from_dict(value)
    if model_type == "platt":
        return PlattCalibrator.from_dict(value)
    raise CalibrationError(f"unsupported calibrator type: {model_type!r}")


def save_calibrator(model: BaseCalibrator, path: str | Path) -> None:
    atomic_write_json(Path(path), model.to_dict(), require_new=True)


def load_calibrator(path: str | Path) -> BaseCalibrator:
    try:
        value = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise CalibrationError(f"cannot read calibrator model: {path}") from exc
    if not isinstance(value, dict):
        raise CalibrationError("calibrator model must be a JSON object")
    return calibrator_from_dict(value)
