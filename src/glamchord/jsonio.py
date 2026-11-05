"""Atomic file writes (spec 6.1)."""
from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path

from glamchord.constants import FILE_MODE, SCHEMA_VERSION


def atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=path.name, suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(text)
        os.chmod(tmp, FILE_MODE)
        os.replace(tmp, path)
    except BaseException:
        Path(tmp).unlink(missing_ok=True)
        raise


def write_json(path: Path, data: dict) -> None:
    payload = {"schema_version": SCHEMA_VERSION, **data}
    atomic_write_text(path, json.dumps(payload, ensure_ascii=False, indent=1, sort_keys=False) + "\n")


def read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))
