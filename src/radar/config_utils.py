"""Shared strict YAML and scalar configuration helpers."""

from __future__ import annotations

from collections.abc import Set
from pathlib import Path
from typing import Any

import numpy as np
import yaml
from yaml.events import AliasEvent

from radar.errors import ConfigurationError


class NoAliasSafeLoader(yaml.SafeLoader):
    """SafeLoader variant that rejects aliases and duplicate mapping keys."""

    def compose_node(self, parent: Any, index: Any) -> Any:
        if self.check_event(AliasEvent):
            raise ConfigurationError("YAML aliases are not allowed in RADAR configuration")
        return super().compose_node(parent, index)

    def construct_mapping(self, node: Any, deep: bool = False) -> dict[Any, Any]:
        if not isinstance(node, yaml.MappingNode):
            raise ConfigurationError("YAML mapping structure is invalid")
        output: dict[Any, Any] = {}
        for key_node, value_node in node.value:
            key = self.construct_object(key_node, deep=deep)
            try:
                duplicate = key in output
            except TypeError as exc:
                raise ConfigurationError("YAML mapping keys must be scalar") from exc
            if duplicate:
                raise ConfigurationError(f"duplicate YAML mapping key: {key!r}")
            output[key] = self.construct_object(value_node, deep=deep)
        return output


def read_yaml(path: str | Path) -> tuple[Path, bytes, Any]:
    source = Path(path).resolve()
    try:
        payload = source.read_bytes()
    except OSError as exc:
        raise ConfigurationError(f"cannot read configuration: {source}") from exc
    if len(payload) > 1024 * 1024:
        raise ConfigurationError("configuration exceeds the 1 MiB size limit")
    try:
        # This loader subclasses SafeLoader and additionally rejects YAML aliases.
        raw = yaml.load(payload.decode("utf-8"), Loader=NoAliasSafeLoader)  # noqa: S506
    except (UnicodeDecodeError, yaml.YAMLError) as exc:
        raise ConfigurationError("configuration is not valid UTF-8 YAML") from exc
    return source, payload, raw


def mapping(
    value: Any,
    name: str,
    *,
    allowed: set[str],
    required: Set[str] = frozenset(),
) -> dict[str, Any]:
    if value is None:
        value = {}
    if not isinstance(value, dict) or not all(isinstance(key, str) for key in value):
        raise ConfigurationError(f"{name} must be a mapping")
    unknown = set(value) - allowed
    missing = required - set(value)
    if unknown:
        raise ConfigurationError(f"{name} has unknown keys: {sorted(unknown)}")
    if missing:
        raise ConfigurationError(f"{name} is missing keys: {sorted(missing)}")
    return value


def number(
    value: Any,
    name: str,
    *,
    low: float,
    high: float,
    inclusive: bool,
) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ConfigurationError(f"{name} must be numeric")
    result = float(value)
    valid = low <= result <= high if inclusive else low < result < high
    if not np.isfinite(result) or not valid:
        brackets = "[...]" if inclusive else "(...)"
        raise ConfigurationError(f"{name} must lie in {brackets} between {low} and {high}")
    return result


def integer(
    value: Any,
    name: str,
    *,
    minimum: int,
    maximum: int | None = None,
) -> int:
    if (
        isinstance(value, bool)
        or not isinstance(value, int)
        or value < minimum
        or (maximum is not None and value > maximum)
    ):
        if maximum is None:
            raise ConfigurationError(f"{name} must be an integer of at least {minimum}")
        raise ConfigurationError(f"{name} must be an integer between {minimum} and {maximum}")
    return value


def resolve_path(value: Any, name: str, base: Path) -> Path:
    if not isinstance(value, str) or not value.strip():
        raise ConfigurationError(f"{name} must be a nonempty path string")
    path = Path(value)
    return (base / path).resolve() if not path.is_absolute() else path.resolve()
