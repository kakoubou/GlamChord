"""One song's working directory and resolved configuration."""
from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

from glamchord.config import load_config
from glamchord.jsonio import write_json
from glamchord.manifest import Manifest

UNSAFE_NAME = re.compile(r'[/\\\x00-\x1f\x7f]')


def safe_song_name(raw: str) -> str:
    """Keep CJK text; replace path separators and control characters."""
    return UNSAFE_NAME.sub("_", raw).strip() or "_"


@dataclass
class Song:
    name: str
    root: Path
    dir: Path
    cfg: dict
    manifest: Manifest
    force: bool

    @property
    def title(self) -> str:
        """Title printed on the scores: `score.title` from the config, else the song name."""
        return self.cfg["score"]["title"] or self.name

    @classmethod
    def open(cls, root: Path, name: str, cli_overrides: dict, force: bool) -> "Song":
        bootstrap = load_config(root, None, {})
        song_dir = root / bootstrap["paths"]["outputs_root"] / safe_song_name(name)
        song_dir.mkdir(parents=True, exist_ok=True)
        cfg = load_config(root, song_dir / bootstrap["paths"]["song_config"], cli_overrides)
        write_json(song_dir / "resolved_config.json", {"config": cfg})
        return cls(name=safe_song_name(name), root=root, dir=song_dir, cfg=cfg, manifest=Manifest(song_dir), force=force)
