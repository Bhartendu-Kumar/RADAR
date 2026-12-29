"""Private-by-default, atomic run artifact writing."""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import tempfile
from pathlib import Path, PurePosixPath
from typing import Any

from radar.errors import ArtifactError

_INTEGRITY_FILE = "integrity.json"


def _json_text(value: Any) -> str:
    return json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n"


def atomic_write_text(path: Path, text: str, *, require_new: bool = False) -> None:
    if not isinstance(text, str):
        raise TypeError("artifact text must be a string")
    destination = path.resolve()
    if require_new and destination.exists():
        raise ArtifactError(f"refusing to overwrite existing artifact: {path}")
    destination.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{destination.name}.tmp-",
        dir=destination.parent,
        text=True,
    )
    temporary = Path(temporary_name)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
            handle.write(text)
            handle.flush()
            os.fsync(handle.fileno())
        temporary.chmod(0o600)
        if require_new:
            try:
                os.link(temporary, destination)
            except FileExistsError as exc:
                raise ArtifactError(f"refusing to overwrite existing artifact: {path}") from exc
            except OSError as exc:
                raise ArtifactError(f"cannot atomically publish new artifact: {path}") from exc
            temporary.unlink()
        else:
            os.replace(temporary, destination)
    except Exception:
        temporary.unlink(missing_ok=True)
        raise


def atomic_write_json(path: Path, value: Any, *, require_new: bool = False) -> None:
    atomic_write_text(path, _json_text(value), require_new=require_new)


class ArtifactBundle:
    """Stage a complete run and publish it with one directory rename."""

    def __init__(self, output_dir: str | Path) -> None:
        self.output_dir = Path(output_dir).resolve()
        self._staging: Path | None = None
        self._sealed = False

    def __enter__(self) -> ArtifactBundle:
        if self.output_dir.exists():
            raise ArtifactError(f"refusing to overwrite existing run: {self.output_dir}")
        self.output_dir.parent.mkdir(parents=True, exist_ok=True)
        staging = Path(
            tempfile.mkdtemp(
                prefix=f".{self.output_dir.name}.tmp-",
                dir=self.output_dir.parent,
            )
        ).resolve()
        staging.chmod(0o700)
        self._staging = staging
        self._sealed = False
        return self

    def _path(self, relative: str) -> Path:
        if self._staging is None:
            raise ArtifactError("artifact bundle is not open")
        if self._sealed:
            raise ArtifactError("artifact bundle is sealed")
        normalized = PurePosixPath(relative)
        if normalized.is_absolute() or ".." in normalized.parts or not normalized.parts:
            raise ArtifactError("artifact paths must be relative and cannot contain '..'")
        destination = self._staging.joinpath(*normalized.parts)
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.parent.chmod(0o700)
        return destination

    def write_json(self, relative: str, value: Any) -> None:
        atomic_write_json(self._path(relative), value, require_new=True)

    def write_text(self, relative: str, text: str) -> None:
        atomic_write_text(self._path(relative), text, require_new=True)

    def write_integrity_manifest(self) -> None:
        """Hash every staged artifact and seal the immutable bundle."""

        if self._staging is None:
            raise ArtifactError("artifact bundle is not open")
        if self._sealed:
            raise ArtifactError("artifact bundle is already sealed")
        records: list[dict[str, str | int]] = []
        for path in sorted(self._staging.rglob("*")):
            if path.is_symlink():
                raise ArtifactError("artifact bundles cannot contain symbolic links")
            if path.is_dir():
                continue
            if not path.is_file():
                raise ArtifactError("artifact bundles can contain only regular files")
            relative = path.relative_to(self._staging).as_posix()
            digest = hashlib.sha256()
            size = 0
            with path.open("rb") as handle:
                for block in iter(lambda: handle.read(1024 * 1024), b""):
                    digest.update(block)
                    size += len(block)
            records.append(
                {
                    "path": relative,
                    "sha256": digest.hexdigest(),
                    "bytes": size,
                }
            )
        self.write_json(
            _INTEGRITY_FILE,
            {
                "schema": "radar-artifact-integrity-v1",
                "algorithm": "sha256",
                "files": records,
            },
        )
        self._sealed = True

    def __exit__(self, exc_type: object, exc: object, traceback: object) -> None:
        if self._staging is None:
            return
        staging = self._staging
        self._staging = None
        if exc_type is not None:
            shutil.rmtree(staging, ignore_errors=True)
            return
        if self.output_dir.exists():
            shutil.rmtree(staging, ignore_errors=True)
            raise ArtifactError(f"refusing to overwrite existing run: {self.output_dir}")
        os.replace(staging, self.output_dir)
