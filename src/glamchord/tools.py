"""Run external processes. Commands are always argument lists, never shell strings."""
from __future__ import annotations

import os
import shutil
import subprocess
import zipfile
from pathlib import Path

from glamchord.config import load_env_settings
from glamchord.jsonio import atomic_write_text, write_json


class ToolMissing(Exception):
    """An external tool or environment is not installed."""


class ToolFailed(Exception):
    """An external tool exited with an error."""


def subprocess_env(root: Path) -> dict[str, str]:
    env = dict(os.environ)
    env.update(load_env_settings(root))
    return env


def run_logged(cmd: list[str], *, root: Path, song_dir: Path, step: str, cwd: Path | None = None,
               extra_env: dict | None = None) -> str:
    """Run a command; save its full output to logs/<step>.log; raise on failure."""
    if shutil.which(cmd[0]) is None and not Path(cmd[0]).exists():
        raise ToolMissing(f"{step}: {cmd[0]} not found. Run scripts/setup.sh")
    env = subprocess_env(root)
    env.update(extra_env or {})
    done = subprocess.run(cmd, cwd=cwd, env=env, capture_output=True, text=True, errors="replace")
    log = song_dir / "logs" / f"{step}.log"
    atomic_write_text(log, f"$ {cmd}\n[exit {done.returncode}]\n--- stdout ---\n{done.stdout}\n--- stderr ---\n{done.stderr}\n")
    if done.returncode != 0:
        raise ToolFailed(f"{step} failed with exit code {done.returncode}: {cmd}. Full output: {log}")
    return done.stdout


def env_python(root: Path, cfg: dict, env_name: str) -> Path:
    python = root / cfg["tools"]["env_python"][env_name]
    if not python.exists():
        raise ToolMissing(f"environment {env_name} is missing ({python}). Run: scripts/setup.sh {env_name}")
    return python


def run_adapter(*, root: Path, cfg: dict, song_dir: Path, step: str, env_name: str, adapter: str, params: dict,
                cwd: Path | None = None) -> str:
    """Adapters receive every parameter through one JSON file (spec 5.3)."""
    params_path = song_dir / "logs" / f"{step}.params.json"
    write_json(params_path, params)
    cmd = [str(env_python(root, cfg, env_name)), str(root / "adapters" / adapter), str(params_path)]
    return run_logged(cmd, root=root, song_dir=song_dir, step=step, cwd=cwd)


def musescore_convert(*, root: Path, cfg: dict, song_dir: Path, step: str, source: Path, target: Path) -> None:
    """Convert a score with MuseScore. Success is judged by exit code and output file, not stderr."""
    ms = cfg["tools"]["musescore"]
    target.parent.mkdir(parents=True, exist_ok=True)
    grants = sorted({str(source.parent.resolve()), str(target.parent.resolve())})
    cmd = ["flatpak", "run", *[f"--filesystem={grant}" for grant in grants], f"--command={ms['command']}",
           ms["app_id"], "-o", str(target), str(source)]
    target.unlink(missing_ok=True)
    run_logged(cmd, root=root, song_dir=song_dir, step=step, extra_env=ms["env"])
    if not target.exists() or target.stat().st_size == 0:
        raise ToolFailed(f"{step}: MuseScore produced no output at {target}. See logs/{step}.log")


def silence_chord_symbols(mscz: Path) -> int:
    """Keep chord symbols on the page but stop MuseScore from sounding them. Returns the number changed.

    MuseScore plays chord symbols by default, which adds a chord sound that belongs to no instrument.
    """
    tmp = mscz.with_name(mscz.name + ".part")
    changed = 0
    with zipfile.ZipFile(mscz) as source, zipfile.ZipFile(tmp, "w", zipfile.ZIP_DEFLATED) as target:
        for item in source.infolist():
            data = source.read(item.filename)
            if item.filename.endswith(".mscx"):
                text = data.decode("utf-8")
                changed += text.count("<Harmony>")
                data = text.replace("<Harmony>", "<Harmony>\n<play>0</play>").encode("utf-8")
            target.writestr(item, data)
    tmp.replace(mscz)
    return changed
