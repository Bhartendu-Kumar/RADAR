"""Shared validation and prompt-level reduction helpers."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
from numpy.typing import ArrayLike, NDArray

from radar.errors import ValidationError

FloatArray = NDArray[np.float64]
StringArray = NDArray[np.str_]


def probability_vector(values: ArrayLike, name: str) -> FloatArray:
    raw = np.asarray(values)
    if raw.dtype.kind == "b":
        raise ValidationError(f"{name} must be numeric, not Boolean")
    try:
        array = np.asarray(values, dtype=np.float64)
    except (TypeError, ValueError) as exc:
        raise ValidationError(f"{name} must be a numeric vector") from exc
    if array.ndim != 1 or array.size == 0:
        raise ValidationError(f"{name} must be a nonempty vector")
    if not np.all(np.isfinite(array)):
        raise ValidationError(f"{name} must contain only finite values")
    if np.any((array < 0.0) | (array > 1.0)):
        raise ValidationError(f"{name} must lie in [0, 1]")
    return array


def finite_vector(values: ArrayLike, name: str) -> FloatArray:
    try:
        array = np.asarray(values, dtype=np.float64)
    except (TypeError, ValueError) as exc:
        raise ValidationError(f"{name} must be a numeric vector") from exc
    if array.ndim != 1 or array.size == 0 or not np.all(np.isfinite(array)):
        raise ValidationError(f"{name} must be a nonempty finite vector")
    return array


def positive_weights(values: ArrayLike, size: int, name: str = "sample_weight") -> FloatArray:
    weights = finite_vector(values, name)
    if len(weights) != size or np.any(weights <= 0.0):
        raise ValidationError(f"{name} must contain {size} positive values")
    return weights


def id_vector(values: Sequence[object] | ArrayLike, name: str) -> StringArray:
    raw = np.asarray(values, dtype=object)
    if raw.ndim != 1 or raw.size == 0:
        raise ValidationError(f"{name} must be a nonempty vector")
    cleaned: list[str] = []
    for value in raw.tolist():
        if not isinstance(value, (str, np.str_)) or not str(value).strip():
            raise ValidationError(f"{name} must contain nonempty strings")
        cleaned.append(str(value))
    return np.asarray(cleaned, dtype=str)


def feature_matrix(values: ArrayLike, name: str = "features") -> FloatArray:
    try:
        array = np.asarray(values, dtype=np.float64)
    except (TypeError, ValueError) as exc:
        raise ValidationError(f"{name} must be a numeric matrix") from exc
    if array.ndim != 2 or not all(array.shape):
        raise ValidationError(f"{name} must be a nonempty two-dimensional matrix")
    if not np.all(np.isfinite(array)):
        raise ValidationError(f"{name} must contain only finite values")
    return array


def aligned_length(expected: int, **arrays: ArrayLike | None) -> None:
    for name, value in arrays.items():
        if value is None:
            continue
        array = np.asarray(value)
        actual = 0 if array.ndim == 0 else array.shape[0]
        if actual != expected:
            raise ValidationError(f"{name} has {actual} rows; expected {expected}")


def _prompt_encoding(ids: StringArray) -> tuple[StringArray, NDArray[np.int64], NDArray[np.int64]]:
    lookup: dict[str, int] = {}
    unique: list[str] = []
    inverse = np.empty(len(ids), dtype=np.int64)
    for row, prompt_id in enumerate(ids.tolist()):
        code = lookup.get(prompt_id)
        if code is None:
            code = len(unique)
            lookup[prompt_id] = code
            unique.append(prompt_id)
        inverse[row] = code
    counts = np.bincount(inverse, minlength=len(unique)).astype(np.int64)
    return np.asarray(unique, dtype=str), inverse, counts


def equal_prompt_weights(prompt_ids: Sequence[object] | ArrayLike) -> FloatArray:
    ids = id_vector(prompt_ids, "prompt_ids")
    _, inverse, counts = _prompt_encoding(ids)
    prompt_count = len(counts)
    return 1.0 / (prompt_count * counts[inverse].astype(np.float64))


def prompt_means(
    values: ArrayLike,
    prompt_ids: Sequence[object] | ArrayLike,
) -> tuple[StringArray, FloatArray]:
    ids = id_vector(prompt_ids, "prompt_ids")
    array = np.asarray(values, dtype=np.float64)
    if array.ndim not in (1, 2) or array.shape[0] != len(ids):
        raise ValidationError("prompt reduction requires an aligned vector or matrix")
    if not np.all(np.isfinite(array)):
        raise ValidationError("prompt reduction values must be finite")
    unique, inverse, counts = _prompt_encoding(ids)
    output_shape = (len(unique),) + array.shape[1:]
    totals = np.zeros(output_shape, dtype=np.float64)
    np.add.at(totals, inverse, array)
    divisor = counts.astype(np.float64)
    if array.ndim == 2:
        divisor = divisor[:, None]
    return unique, totals / divisor


def require_distinct_prompt_roles(**roles: Sequence[object] | ArrayLike | None) -> None:
    observed: dict[str, set[str]] = {}
    for name, values in roles.items():
        if values is not None:
            observed[name] = set(id_vector(values, f"{name}.prompt_ids").tolist())
    names = list(observed)
    for index, first in enumerate(names):
        for second in names[index + 1 :]:
            overlap = observed[first] & observed[second]
            if overlap:
                raise ValidationError(
                    f"prompt roles {first!r} and {second!r} overlap "
                    f"({len(overlap)} shared prompt IDs)"
                )
