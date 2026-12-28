"""Public exception hierarchy."""


class RadarError(Exception):
    """Base class for expected RADAR failures."""


class ValidationError(RadarError):
    """Input data violates the public data contract."""


class ConfigurationError(RadarError):
    """Configuration is missing, malformed, or internally inconsistent."""


class CalibrationError(RadarError):
    """A calibrator cannot be fit or reconstructed."""


class AdoptionError(RadarError):
    """The adoption test cannot provide its declared guarantee."""


class AuditError(RadarError):
    """The residual audit is invalid for the supplied data or settings."""


class ArtifactError(RadarError):
    """Artifacts cannot be written without risking an existing run."""


class InferenceError(RadarError):
    """Inference collection or signal extraction cannot produce valid RADAR data."""
