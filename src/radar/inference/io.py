"""Local prompt ingestion and private-by-default observation output."""

from __future__ import annotations

import csv
import json
import os
import tempfile
from pathlib import Path
from typing import Any

from radar.errors import ArtifactError, ValidationError
from radar.inference.types import InferenceRequest, Observation

_MAX_PROMPT_FILE_BYTES = 256 * 1024 * 1024
_MAX_PROMPT_LINE_BYTES = 4 * 1024 * 1024


def read_prompt_jsonl(path: str | Path) -> tuple[InferenceRequest, ...]:
    """Read strict UTF-8 JSONL without retaining arbitrary metadata."""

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
    try:
        with source.open("rb") as handle:
            line_number = 0
            consumed = 0
            while raw_line := handle.readline(_MAX_PROMPT_LINE_BYTES + 1):
                line_number += 1
                consumed += len(raw_line)
                if len(raw_line) > _MAX_PROMPT_LINE_BYTES:
                    raise ValidationError(
                        f"prompt input line {line_number} exceeds the 4 MiB limit"
                    )
                if consumed > _MAX_PROMPT_FILE_BYTES:
                    raise ValidationError("prompt input exceeds the 256 MiB size limit")
                if not raw_line.strip():
                    continue
                try:
                    value: Any = json.loads(raw_line.decode("utf-8"))
                except (UnicodeDecodeError, json.JSONDecodeError) as exc:
                    raise ValidationError(
                        f"prompt input line {line_number} is not valid UTF-8 JSON"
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
    return tuple(requests)


def write_observations_csv(
    path: str | Path,
    observations: tuple[Observation, ...],
) -> None:
    """Atomically publish collected row-level data with owner-only permissions."""

    if not observations:
        raise ValidationError("cannot write an empty observation collection")
    destination = Path(path).resolve()
    if destination.suffix.lower() != ".csv":
        raise ValidationError("collection output must use the .csv extension")
    if destination.exists():
        raise ArtifactError(f"refusing to overwrite collection output: {destination}")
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
    destination.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{destination.name}.tmp-",
        dir=destination.parent,
        text=True,
    )
    temporary = Path(temporary_name)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8", newline="") as handle:
            fields = [
                "prompt_id",
                "answer_id",
                "score",
                *(["response"] if include_text else []),
                *feature_names,
            ]
            writer = csv.DictWriter(handle, fieldnames=fields)
            writer.writeheader()
            for observation in observations:
                row: dict[str, str] = {
                    "prompt_id": observation.prompt_id,
                    "answer_id": observation.answer_id,
                    "score": format(observation.score, ".17g"),
                }
                if include_text:
                    row["response"] = observation.response_text or ""
                row.update({name: format(value, ".17g") for name, value in observation.features})
                writer.writerow(row)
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
