from __future__ import annotations

import re
from pathlib import Path

from radar import __version__


def test_runtime_version_matches_project_metadata() -> None:
    metadata = (Path(__file__).resolve().parents[1] / "pyproject.toml").read_text(encoding="utf-8")
    match = re.search(r'^version = "([^"]+)"$', metadata, flags=re.MULTILINE)
    assert match is not None
    assert match.group(1) == __version__
