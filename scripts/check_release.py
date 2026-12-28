#!/usr/bin/env python3
"""Fail on common private-host artifacts and secret-bearing file names."""

from __future__ import annotations

import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SKIP_DIRECTORIES = {
    ".git",
    ".mypy_cache",
    ".pytest_cache",
    ".pytest-tmp",
    ".ruff_cache",
    ".py310",
    ".venv",
    ".wheel-test",
    "__pycache__",
    "build",
    "dist",
}
DENIED_NAMES = {
    ".env",
    "credentials",
    "id_" + "rsa",
}
DENIED_SUFFIXES = {".key", ".pem", ".p12", ".pfx"}
DENIED_TEXT = (
    "/home/" + "azureuser/",
    "subscription" + "_id:",
    "client" + "_secret:",
    "tenant" + "_id:",
)
SECRET_PATTERNS = (
    re.compile(r"(?i)(api[_-]?key|access[_-]?token|client[_-]?secret)\s*[:=]\s*['\"][^'\"]{8,}"),
    re.compile(r"gh[pousr]_[A-Za-z0-9_]{20,}"),
)


def files() -> list[Path]:
    output = []
    for path in ROOT.rglob("*"):
        if (
            not path.is_file()
            or any(part in SKIP_DIRECTORIES for part in path.parts)
            or any(part.endswith(".egg-info") for part in path.parts)
            or any(part.startswith(".pytest-tmp") for part in path.parts)
        ):
            continue
        output.append(path)
    return output


def main() -> int:
    failures: list[str] = []
    for path in files():
        relative = path.relative_to(ROOT)
        if path.name in DENIED_NAMES or path.suffix.lower() in DENIED_SUFFIXES:
            failures.append(f"denied release file: {relative}")
            continue
        try:
            size = path.stat().st_size
        except FileNotFoundError:
            continue
        if size > 5 * 1024 * 1024:
            failures.append(f"unexpected file larger than 5 MiB: {relative}")
            continue
        try:
            text = path.read_text(encoding="utf-8")
        except UnicodeDecodeError:
            continue
        for marker in DENIED_TEXT:
            if marker in text:
                failures.append(f"private-host marker in {relative}: {marker}")
        for pattern in SECRET_PATTERNS:
            if pattern.search(text):
                failures.append(f"possible credential in {relative}: {pattern.pattern}")
    if failures:
        print("\n".join(failures), file=sys.stderr)
        return 1
    print(f"release scan passed ({len(files())} files)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
