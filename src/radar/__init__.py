"""RADAR: Repair, Adopt, and Diagnose After Recalibration."""

from radar._version import __version__
from radar.adoption import AdoptionReport, paired_betting_adoption
from radar.audit import AuditConfig, AuditReport, clustered_kernel_audit
from radar.calibrators import (
    BaseCalibrator,
    IdentityCalibrator,
    IsotonicCalibrator,
    PAICCalibrator,
    PlattCalibrator,
    TemperatureCalibrator,
    calibrator_from_dict,
)
from radar.data import RadarDataset
from radar.metrics import calibration_report
from radar.pipeline import RadarPipeline, RunResult
from radar.probes import LogisticProbe

__all__ = [
    "AdoptionReport",
    "AuditConfig",
    "AuditReport",
    "BaseCalibrator",
    "IdentityCalibrator",
    "IsotonicCalibrator",
    "LogisticProbe",
    "PAICCalibrator",
    "PlattCalibrator",
    "RadarDataset",
    "RadarPipeline",
    "RunResult",
    "TemperatureCalibrator",
    "__version__",
    "calibration_report",
    "calibrator_from_dict",
    "clustered_kernel_audit",
    "paired_betting_adoption",
]
