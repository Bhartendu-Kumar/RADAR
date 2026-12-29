"""Local prompt ingestion and private-by-default observation output."""

from __future__ import annotations

import csv
import hashlib
import json
import os
import stat
import tempfile
from pathlib import Path
from typing import Any

from radar.errors import ArtifactError, ValidationError
from radar.inference.types import InferenceRequest, Observation
from radar.io import InputFingerprint

_MAX_PROMPT_FILE_BYTES = 256 * 1024 * 1024
_MAX_PROMPT_LINE_BYTES = 4 * 1024 * 1024
_MAX_OBSERVATION_FILE_BYTES = 2 * 1024 * 1024 * 1024


def _reject_constant(value: str) -> None:
    raise ValueError(f"non-finite JSON number: {value}")


def _object_without_duplicates(items: list[tuple[str, Any]]) -> dict[str, Any]:
    output: dict[str, Any] = {}
    for key, value in items:
        if key in output:
            raise ValueError(f"duplicate JSON key: {key}")
        output[key] = value
    return output


def read_prompt_jsonl_with_fingerprint(
    path: str | Path,
) -> tuple[tuple[InferenceRequest, ...], InputFingerprint]:
    """Read strict UTF-8 JSONL and fingerprint the exact parsed bytes."""

    source = Path(path)
    try:
        size = source.stat().st_size
    except OSError as exc:
        raise ValidationError(f"cannot read prompt file: {source}") from exc
    if not source.is_file():
        raise ValidationError(f"prompt input is not a regular file: {source}")
    if size > _MAX_PROMPT_FILE_BYTES:
        raise ValidationError("prompt input exceeds the 256 MiB size limit")
    requests: list[InferenceRequest] = []
    digest = hashlib.sha256()
    try:
        with source.open("rb") as handle:
            line_number = 0
            consumed = 0
            while raw_line := handle.readline(_MAX_PROMPT_LINE_BYTES + 1):
                line_number += 1
                consumed += len(raw_line)
                digest.update(raw_line)
                if len(raw_line) > _MAX_PROMPT_LINE_BYTES:
                    raise ValidationError(
                        f"prompt input line {line_number} exceeds the 4 MiB limit"
                    )
                if consumed > _MAX_PROMPT_FILE_BYTES:
                    raise ValidationError("prompt input exceeds the 256 MiB size limit")
                if not raw_line.strip():
                    continue
                try:
                    value: Any = json.loads(
                        raw_line.decode("utf-8"),
                        parse_constant=_reject_constant,
                        object_pairs_hook=_object_without_duplicates,
                    )
                except (UnicodeDecodeError, json.JSONDecodeError, ValueError) as exc:
                    raise ValidationError(
                        f"prompt input line {line_number} is not valid strict UTF-8 JSON"
                    ) from exc
                if not isinstance(value, dict) or not all(isinstance(key, str) for key in value):
                    raise ValidationError(f"prompt input line {line_number} must be an object")
                unknown = set(value) - {"prompt_id", "prompt", "system_prompt"}
                if unknown:
                    raise ValidationError(
                        f"prompt input line {line_number} has unknown keys: {sorted(unknown)}"
                    )
                prompt_id = value.get("prompt_id")
                prompt = value.get("prompt")
                system_prompt = value.get("system_prompt")
                if not isinstance(prompt_id, str) or not isinstance(prompt, str):
                    raise ValidationError(
                        f"prompt input line {line_number} requires string "
                        "prompt_id and prompt fields"
                    )
                if system_prompt is not None and not isinstance(system_prompt, str):
                    raise ValidationError(
                        f"prompt input line {line_number} system_prompt must be a string or null"
                    )
                try:
                    requests.append(
                        InferenceRequest(
                            prompt_id=prompt_id,
                            prompt=prompt,
                            system_prompt=system_prompt,
                        )
                    )
                except ValidationError as exc:
                    raise ValidationError(f"prompt input line {line_number}: {exc}") from exc
    except OSError as exc:
        raise ValidationError(f"cannot read prompt file: {source}") from exc
    if not requests:
        raise ValidationError("prompt input contains no requests")
    return tuple(requests), InputFingerprint(sha256=digest.hexdigest(), size_bytes=consumed)


def read_prompt_jsonl(path: str | Path) -> tuple[InferenceRequest, ...]:
    """Read strict UTF-8 JSONL without retaining arbitrary metadata."""

    requests, _ = read_prompt_jsonl_with_fingerprint(path)
    return requests


def write_observations_csv(
    path: str | Path,
    observations: tuple[Observation, ...],
) -> None:
    """Atomically publish collected row-level data with owner-only permissions."""

    fields, include_text = _observation_schema(observations)
    destination = Path(path).resolve()
    if destination.suffix.lower() != ".csv":
        raise ValidationError("collection output must use the .csv extension")
    if destination.exists():
        raise ArtifactError(f"refusing to overwrite collection output: {destination}")
    destination.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{destination.name}.tmp-",
        dir=destination.parent,
        text=True,
    )
    temporary = Path(temporary_name)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=fields)
            writer.writeheader()
            for observation in observations:
                writer.writerow(_observation_row(observation, include_text=include_text))
            handle.flush()
            os.fsync(handle.fileno())
        temporary.chmod(0o600)
        try:
            os.link(temporary, destination)
        except FileExistsError as exc:
            raise ArtifactError(f"refusing to overwrite collection output: {destination}") from exc
        except OSError as exc:
            raise ArtifactError(
                f"cannot atomically publish collection output: {destination}"
            ) from exc
        temporary.unlink()
    except Exception:
        temporary.unlink(missing_ok=True)
        raise


def _observation_schema(
    observations: tuple[Observation, ...],
) -> tuple[list[str], bool]:
    if not observations:
        raise ValidationError("cannot write an empty observation collection")
    answer_ids = [observation.answer_id for observation in observations]
    if len(set(answer_ids)) != len(answer_ids):
        raise ValidationError("observation answer_id values must be unique")
    feature_names = tuple(name for name, _ in observations[0].features)
    for observation in observations[1:]:
        current = tuple(name for name, _ in observation.features)
        if current != feature_names:
            raise ValidationError("all observations must have the same ordered feature schema")
    include_text = any(observation.response_text is not None for observation in observations)
    if include_text and any(observation.response_text is None for observation in observations):
        raise ValidationError("response_text must be present for every observation or none")
    return [
        "prompt_id",
        "answer_id",
        "score",
        *(["response"] if include_text else []),
        *feature_names,
    ], include_text


def _observation_row(observation: Observation, *, include_text: bool) -> dict[str, str]:
    row: dict[str, str] = {
        "prompt_id": observation.prompt_id,
        "answer_id": observation.answer_id,
        "score": format(observation.score, ".17g"),
    }
    if include_text:
        row["response"] = observation.response_text or ""
    row.update({name: format(value, ".17g") for name, value in observation.features})
    return row


def verify_observations_csv(
    path: str | Path,
    observations: tuple[Observation, ...],
) -> None:
    """Verify that an existing private CSV exactly matches completed jobs."""

    fields, include_text = _observation_schema(observations)
    source = Path(path)
    if source.is_symlink():
        raise ArtifactError("collection output must not be a symbolic link")
    flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0)
    try:
        descriptor = os.open(source, flags)
    except OSError as exc:
        raise ArtifactError("cannot open collection output safely") from exc
    try:
        metadata = os.fstat(descriptor)
        if not stat.S_ISREG(metadata.st_mode):
            raise ArtifactError("collection output must be a regular file")
        if metadata.st_size > _MAX_OBSERVATION_FILE_BYTES:
            raise ArtifactError("collection output exceeds the 2 GiB limit")
        if os.name == "posix" and stat.S_IMODE(metadata.st_mode) & 0o077:
            raise ArtifactError("collection output must be accessible only to its owner")
        with os.fdopen(descriptor, "r", encoding="utf-8", newline="") as handle:
            descriptor = -1
            reader = csv.DictReader(handle)
            if reader.fieldnames != fields:
                raise ArtifactError("existing collection output has an unexpected schema")
            for index, observation in enumerate(observations):
                row = next(reader, None)
                if row != _observation_row(observation, include_text=include_text):
                    raise ArtifactError(
                        f"existing collection output differs at observation {index + 1}"
                    )
            if next(reader, None) is not None:
                raise ArtifactError("existing collection output has unexpected extra rows")
    except (OSError, UnicodeDecodeError, csv.Error) as exc:
        raise ArtifactError("cannot verify existing collection output") from exc
    finally:
        if descriptor >= 0:
            os.close(descriptor)
