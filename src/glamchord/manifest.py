"""Step status and caching (spec 6.2)."""
from __future__ import annotations

import datetime
import hashlib
import json
from pathlib import Path
from typing import Callable

from glamchord.config import section
from glamchord.constants import READ_CHUNK_BYTES
from glamchord.jsonio import read_json, write_json

ABSENT = "absent"


class MissingInput(Exception):
    """A step needs a file that an earlier step should have produced."""


def file_hash(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(READ_CHUNK_BYTES):
            digest.update(chunk)
    return digest.hexdigest()


def params_hash(cfg: dict, sections: list[str]) -> str:
    """Hash only the config sections a step uses, so unrelated edits do not trigger a rerun."""
    subset = {name: section(cfg, name) for name in sections}
    return hashlib.sha256(json.dumps(subset, sort_keys=True).encode()).hexdigest()


class Manifest:
    def __init__(self, song_dir: Path):
        self.song_dir = song_dir
        self.path = song_dir / "manifest.json"
        self.steps = read_json(self.path)["steps"] if self.path.exists() else {}

    def _input_hashes(self, inputs: list[str], optional: list[str]) -> dict[str, str]:
        hashes = {}
        for rel in inputs:
            path = self.song_dir / rel
            if not path.exists():
                raise MissingInput(f"missing input {rel}; run the earlier step first")
            hashes[rel] = file_hash(path)
        for rel in optional:
            path = self.song_dir / rel
            hashes[rel] = file_hash(path) if path.exists() else ABSENT
        return hashes

    def run(self, name: str, *, inputs: list[str], outputs: list[str], cfg: dict, sections: list[str],
            action: Callable[[], str | None], force: bool, optional_inputs: list[str] | None = None) -> bool:
        """Run `action` unless inputs, params, and outputs are unchanged. Returns True when it ran."""
        hashes = self._input_hashes(inputs, optional_inputs or [])
        phash = params_hash(cfg, sections)
        previous = self.steps.get(name)
        outputs_exist = all((self.song_dir / rel).exists() for rel in outputs)
        if (not force and previous and previous["status"] == "done" and previous["inputs"] == hashes
                and previous["params_hash"] == phash and outputs_exist):
            print(f"[skip] {name}", flush=True)
            return False
        print(f"[run]  {name}", flush=True)
        self.steps[name] = {"status": "running", "inputs": hashes, "params_hash": phash,
                            "tool_version": None, "finished_at": None}
        self.save()
        try:
            tool_version = action()
        except BaseException:
            self.steps[name]["status"] = "failed"
            self.save()
            raise
        missing = [rel for rel in outputs if not (self.song_dir / rel).exists()]
        if missing:
            self.steps[name]["status"] = "failed"
            self.save()
            raise MissingInput(f"step {name} finished without producing {missing}")
        self.steps[name].update(status="done", tool_version=tool_version,
                                finished_at=datetime.datetime.now(datetime.timezone.utc).isoformat())
        self.save()
        return True

    def save(self) -> None:
        write_json(self.path, {"steps": self.steps})
