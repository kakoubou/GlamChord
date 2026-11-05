"""S1 prepare: extract audio with ffmpeg."""
from __future__ import annotations

import json
import subprocess
from pathlib import Path

from glamchord.jsonio import write_json
from glamchord.manifest import file_hash
from glamchord.tools import ToolFailed, run_logged


def probe(path: Path) -> dict:
    cmd = ["ffprobe", "-v", "error", "-show_streams", "-show_format", "-of", "json", str(path)]
    done = subprocess.run(cmd, capture_output=True, text=True)
    if done.returncode != 0:
        raise ToolFailed(f"prepare: ffprobe cannot read {path}: {done.stderr.strip()}")
    return json.loads(done.stdout)


def prepare(source: Path, song_dir: Path, root: Path, params: dict) -> str:
    info = probe(source)
    if not any(stream["codec_type"] == "audio" for stream in info["streams"]):
        raise ToolFailed(f"prepare: {source} has no audio stream")
    target = song_dir / params["audio_file"]
    tmp = target.with_name(target.stem + ".part" + target.suffix)
    run_logged(["ffmpeg", "-y", "-i", str(source), "-vn", "-ac", str(params["channels"]),
                "-ar", str(params["sample_rate"]), "-sample_fmt", params["sample_format"], str(tmp)],
               root=root, song_dir=song_dir, step="prepare")
    tmp.replace(target)
    write_json(song_dir / params["source_file"],
               {"path": str(source), "duration": float(info["format"]["duration"]), "sha256": file_hash(source)})
    return subprocess.run(["ffmpeg", "-version"], capture_output=True, text=True).stdout.splitlines()[0]
