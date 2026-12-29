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
from radar.demo import DemoResult, DemoSizes, create_demo_project, run_demo
from radar.doctor import DiagnosticCheck, DoctorReport, doctor
from radar.errors import (
    AdoptionError,
    ArtifactError,
    AuditError,
    CalibrationError,
    ConfigurationError,
    InferenceError,
    RadarError,
    ValidationError,
)
from radar.inference.workflow import CollectionResult, collect, collect_async
from radar.metrics import calibration_report
from radar.pipeline import RadarPipeline, RunResult
from radar.probes import LogisticProbe

__all__ = [
    "AdoptionReport",
    "AdoptionError",
    "ArtifactError",
    "AuditConfig",
    "AuditError",
    "AuditReport",
    "BaseCalibrator",
    "CalibrationError",
    "CollectionResult",
    "ConfigurationError",
    "DemoResult",
    "DemoSizes",
    "DiagnosticCheck",
    "DoctorReport",
    "IdentityCalibrator",
    "InferenceError",
    "IsotonicCalibrator",
    "LogisticProbe",
    "PAICCalibrator",
    "PlattCalibrator",
    "RadarDataset",
    "RadarError",
    "RadarPipeline",
    "RunResult",
    "TemperatureCalibrator",
    "ValidationError",
    "__version__",
    "calibration_report",
    "calibrator_from_dict",
    "clustered_kernel_audit",
    "collect",
    "collect_async",
    "create_demo_project",
    "doctor",
    "paired_betting_adoption",
    "run_demo",
]
