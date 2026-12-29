"""Public exception hierarchy."""


class RadarError(Exception):
    """Base class for expected RADAR failures."""

    code = "radar_error"

    def to_dict(self) -> dict[str, str]:
        return {
            "code": self.code,
            "message": str(self),
            "type": type(self).__name__,
        }


class ValidationError(RadarError):
    """Input data violates the public data contract."""

    code = "validation_error"


class ConfigurationError(RadarError):
    """Configuration is missing, malformed, or internally inconsistent."""

    code = "configuration_error"


class CalibrationError(RadarError):
    """A calibrator cannot be fit or reconstructed."""

    code = "calibration_error"


class AdoptionError(RadarError):
    """The adoption test cannot provide its declared guarantee."""

    code = "adoption_error"


class AuditError(RadarError):
    """The residual audit is invalid for the supplied data or settings."""

    code = "audit_error"


class PolicyError(RadarError):
    """A review policy cannot receive its declared finite-sample certificate."""

    code = "policy_error"


class ArtifactError(RadarError):
    """Artifacts cannot be written without risking an existing run."""

    code = "artifact_error"


class InferenceError(RadarError):
    """Inference collection or signal extraction cannot produce valid RADAR data."""

    code = "inference_error"
