from __future__ import annotations

import json

import pytest

from radar.artifacts import ArtifactBundle, atomic_write_json
from radar.errors import ArtifactError


def test_atomic_json_rejects_existing_file_and_nan(tmp_path) -> None:
    path = tmp_path / "value.json"
    atomic_write_json(path, {"ok": True}, require_new=True)
    assert json.loads(path.read_text(encoding="utf-8")) == {"ok": True}
    with pytest.raises(ArtifactError):
        atomic_write_json(path, {"ok": False}, require_new=True)
    with pytest.raises(ValueError):
        atomic_write_json(tmp_path / "nan.json", {"value": float("nan")})


def test_bundle_rejects_path_traversal_and_cleans_failed_stage(tmp_path) -> None:
    destination = tmp_path / "run"
    with pytest.raises(ArtifactError):
        with ArtifactBundle(destination) as bundle:
            bundle.write_json("../escape.json", {})
    assert not destination.exists()
    assert not (tmp_path / "escape.json").exists()
