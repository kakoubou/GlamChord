"""Run external processes. Commands are always argument lists, never shell strings."""
from __future__ import annotations

import os
import shutil
import subprocess
import zipfile
from pathlib import Path

import yaml

from glamchord.config import load_env_settings
from glamchord.jsonio import atomic_write_text, write_json


class ToolMissing(Exception):
    """An external tool or environment is not installed."""


class ToolFailed(Exception):
    """An external tool exited with an error."""


class GpuUnavailable(Exception):
    """An AI model would have to run without a GPU. Never caught by fallbacks: AI models run on GPU or not at all."""


_gpu_ok: set[tuple[str, str]] = set()


def require_gpu(root: Path, env_name: str, step: str) -> None:
    """Raise GpuUnavailable unless the tool environment can use CUDA (check from config/vendor.yaml)."""
    if (str(root), env_name) in _gpu_ok:
        return
    spec = yaml.safe_load((root / "config/vendor.yaml").read_text())["envs"][env_name]
    if not spec["gpu_check"]:
        raise GpuUnavailable(f"{step}: {env_name} cannot run on the GPU, and AI models are not run on the CPU")
    python = root / spec["path"] / "bin/python"
    if not python.exists():
        raise ToolMissing(f"environment {env_name} is missing ({python}). Run: scripts/setup.sh {env_name}")
    done = subprocess.run([str(python), "-c", spec["gpu_check"]], env=subprocess_env(root), capture_output=True, text=True)
    if done.returncode != 0:
        raise GpuUnavailable(f"{step}: CUDA is unavailable in environment {env_name}; AI models are not run on the CPU. "
                             f"Check the driver with nvidia-smi and run: uv run glamchord doctor")
    _gpu_ok.add((str(root), env_name))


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
    """Adapters receive every parameter through one JSON file (spec 5.3). Every adapter runs an AI model: GPU only."""
    require_gpu(root, env_name, step)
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
