"""Private append-safe checkpoints for resumable inference collection."""

from __future__ import annotations

import json
import os
import stat
from dataclasses import dataclass
from pathlib import Path
from typing import IO, Any

from radar.errors import ArtifactError, ValidationError
from radar.inference.types import Observation
from radar.io import InputFingerprint

_MAX_CHECKPOINT_BYTES = 2 * 1024 * 1024 * 1024
_MAX_LINE_BYTES = 16 * 1024 * 1024


@dataclass(frozen=True, slots=True)
class CheckpointHeader:
    package_version: str
    config_sha256: str
    input_fingerprint: InputFingerprint
    job_count: int
    samples_per_prompt: int
    response_text_included: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema": "radar-collection-checkpoint-v1",
            "type": "header",
            "package_version": self.package_version,
            "config_sha256": self.config_sha256,
            "input": self.input_fingerprint.to_dict(),
            "job_count": self.job_count,
            "samples_per_prompt": self.samples_per_prompt,
            "response_text_included": self.response_text_included,
        }


def checkpoint_path(output_path: Path) -> Path:
    return output_path.with_name(f"{output_path.name}.checkpoint.jsonl")


def _json_line(value: object) -> bytes:
    return (
        json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False) + "\n"
    ).encode("utf-8")


def _reject_constant(value: str) -> None:
    raise ValueError(f"non-finite JSON number: {value}")


def _object_without_duplicates(items: list[tuple[str, Any]]) -> dict[str, Any]:
    output: dict[str, Any] = {}
    for key, value in items:
        if key in output:
            raise ValueError(f"duplicate JSON key: {key}")
        output[key] = value
    return output


def _parse_line(raw: bytes, line_number: int) -> dict[str, Any]:
    try:
        value = json.loads(
            raw.decode("utf-8"),
            parse_constant=_reject_constant,
            object_pairs_hook=_object_without_duplicates,
        )
    except (UnicodeDecodeError, json.JSONDecodeError, ValueError) as exc:
        raise ValidationError(
            f"collection checkpoint line {line_number} is not valid strict UTF-8 JSON"
        ) from exc
    if not isinstance(value, dict) or not all(isinstance(key, str) for key in value):
        raise ValidationError(f"collection checkpoint line {line_number} must be an object")
    return value


def _observation_record(job_index: int, observation: Observation) -> dict[str, Any]:
    return {
        "type": "observation",
        "job_index": job_index,
        "prompt_id": observation.prompt_id,
        "answer_id": observation.answer_id,
        "score": observation.score,
        "features": [[name, value] for name, value in observation.features],
        "response_text": observation.response_text,
    }


def _load_observation(
    value: dict[str, Any],
    *,
    line_number: int,
    job_count: int,
) -> tuple[int, Observation]:
    expected = {
        "type",
        "job_index",
        "prompt_id",
        "answer_id",
        "score",
        "features",
        "response_text",
    }
    if set(value) != expected or value.get("type") != "observation":
        raise ValidationError(
            f"collection checkpoint line {line_number} has an invalid observation schema"
        )
    job_index = value["job_index"]
    if (
        isinstance(job_index, bool)
        or not isinstance(job_index, int)
        or not 0 <= job_index < job_count
    ):
        raise ValidationError(f"collection checkpoint line {line_number} has an invalid job index")
    raw_features = value["features"]
    if not isinstance(raw_features, list) or not all(
        isinstance(item, list) and len(item) == 2 for item in raw_features
    ):
        raise ValidationError(f"collection checkpoint line {line_number} has invalid features")
    try:
        observation = Observation(
            prompt_id=value["prompt_id"],
            answer_id=value["answer_id"],
            score=value["score"],
            features=tuple((item[0], item[1]) for item in raw_features),
            response_text=value["response_text"],
        )
    except (TypeError, ValidationError) as exc:
        raise ValidationError(
            f"collection checkpoint line {line_number} has invalid observation values"
        ) from exc
    return job_index, observation


def _require_private_mode(mode: int) -> None:
    if os.name != "posix":
        return
    if stat.S_IMODE(mode) & 0o077:
        raise ArtifactError("collection checkpoint must be accessible only to its owner")


def _open_existing(path: Path, flags: int) -> tuple[int, os.stat_result]:
    try:
        descriptor = os.open(path, flags | getattr(os, "O_NOFOLLOW", 0))
    except OSError as exc:
        raise ArtifactError("cannot open collection checkpoint safely") from exc
    try:
        metadata = os.fstat(descriptor)
        if not stat.S_ISREG(metadata.st_mode):
            raise ArtifactError("collection checkpoint must be a regular file")
        _require_private_mode(metadata.st_mode)
        return descriptor, metadata
    except Exception:
        os.close(descriptor)
        raise


class CollectionCheckpoint:
    """Append completed observations and recover only exact-matching work."""

    def __init__(
        self,
        path: Path,
        handle: IO[bytes],
        header: CheckpointHeader,
        completed: dict[int, Observation],
        *,
        fsync_every: int,
    ) -> None:
        self.path = path
        self._handle = handle
        self.header = header
        self.completed = completed
        self._fsync_every = fsync_every
        self._pending = 0
        metadata = os.fstat(handle.fileno())
        self._identity = (metadata.st_dev, metadata.st_ino)

    @classmethod
    def open(
        cls,
        path: Path,
        header: CheckpointHeader,
        *,
        resume: bool,
        fsync_every: int,
    ) -> CollectionCheckpoint:
        candidate = Path(path)
        if candidate.is_symlink():
            raise ArtifactError("collection checkpoint must not be a symbolic link")
        destination = candidate.resolve()
        destination.parent.mkdir(parents=True, exist_ok=True)
        if destination.exists():
            if not resume:
                raise ArtifactError(
                    f"collection checkpoint already exists; rerun with --resume: {destination}"
                )
            completed, needs_newline, identity = cls._read_existing(destination, header)
            descriptor, metadata = _open_existing(destination, os.O_WRONLY | os.O_APPEND)
            if (metadata.st_dev, metadata.st_ino) != identity:
                os.close(descriptor)
                raise ArtifactError("collection checkpoint changed while it was inspected")
            handle = os.fdopen(descriptor, "ab", buffering=0)
            if needs_newline:
                handle.write(b"\n")
                handle.flush()
                os.fsync(handle.fileno())
            return cls(
                destination,
                handle,
                header,
                completed,
                fsync_every=fsync_every,
            )
        try:
            descriptor = os.open(destination, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        except FileExistsError as exc:
            raise ArtifactError(f"collection checkpoint already exists: {destination}") from exc
        handle = os.fdopen(descriptor, "ab", buffering=0)
        try:
            handle.write(_json_line(header.to_dict()))
            handle.flush()
            os.fsync(handle.fileno())
        except Exception:
            handle.close()
            destination.unlink(missing_ok=True)
            raise
        return cls(destination, handle, header, {}, fsync_every=fsync_every)

    @staticmethod
    def _read_existing(
        path: Path,
        expected_header: CheckpointHeader,
    ) -> tuple[dict[int, Observation], bool, tuple[int, int]]:
        descriptor, metadata = _open_existing(path, os.O_RDWR)
        size = metadata.st_size
        if size > _MAX_CHECKPOINT_BYTES:
            os.close(descriptor)
            raise ArtifactError("collection checkpoint exceeds the 2 GiB limit")
        completed: dict[int, Observation] = {}
        needs_newline = False
        with os.fdopen(descriptor, "r+b") as handle:
            line_number = 0
            while True:
                offset = handle.tell()
                raw = handle.readline(_MAX_LINE_BYTES + 1)
                if not raw:
                    break
                line_number += 1
                if len(raw) > _MAX_LINE_BYTES:
                    raise ValidationError(
                        f"collection checkpoint line {line_number} exceeds 16 MiB"
                    )
                final_unterminated = not raw.endswith(b"\n") and handle.tell() == size
                try:
                    value = _parse_line(raw, line_number)
                except ValidationError:
                    if final_unterminated and line_number > 1:
                        handle.truncate(offset)
                        handle.flush()
                        os.fsync(handle.fileno())
                        break
                    raise
                if line_number == 1:
                    if value != expected_header.to_dict():
                        raise ValidationError(
                            "collection checkpoint does not match the package, "
                            "configuration, input, or collection settings"
                        )
                else:
                    job_index, observation = _load_observation(
                        value,
                        line_number=line_number,
                        job_count=expected_header.job_count,
                    )
                    if job_index in completed:
                        raise ValidationError(
                            f"collection checkpoint repeats job index {job_index}"
                        )
                    completed[job_index] = observation
                needs_newline = final_unterminated
        if line_number == 0:
            raise ValidationError("collection checkpoint is empty")
        return completed, needs_newline, (metadata.st_dev, metadata.st_ino)

    def append(self, job_index: int, observation: Observation) -> None:
        if job_index in self.completed:
            raise ArtifactError(f"collection checkpoint already contains job {job_index}")
        self._handle.write(_json_line(_observation_record(job_index, observation)))
        self.completed[job_index] = observation
        self._pending += 1
        if self._pending >= self._fsync_every:
            self.sync()

    def sync(self) -> None:
        self._handle.flush()
        os.fsync(self._handle.fileno())
        self._pending = 0

    def close(self) -> None:
        if self._handle.closed:
            return
        self.sync()
        self._handle.close()

    def remove(self) -> None:
        self.close()
        try:
            metadata = self.path.lstat()
        except OSError as exc:
            raise ArtifactError("cannot inspect collection checkpoint before removal") from exc
        if self.path.is_symlink() or (metadata.st_dev, metadata.st_ino) != self._identity:
            raise ArtifactError("collection checkpoint changed before removal")
        self.path.unlink()

    def __enter__(self) -> CollectionCheckpoint:
        return self

    def __exit__(self, exc_type: object, exc: object, traceback: object) -> None:
        self.close()
