"""`glamchord doctor`: check tools, environments, clones, weights, and path containment (spec 4.4)."""
from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

import yaml

from glamchord.config import load_env_settings
from glamchord.manifest import file_hash
from glamchord.setup_env import clone_state
from glamchord.tools import subprocess_env


def run_doctor(root: Path) -> list[tuple[str, bool, str]]:
    rows: list[tuple[str, bool, str]] = []
    vendor = yaml.safe_load((root / "config/vendor.yaml").read_text())
    for tool in vendor["system_tools"]:
        rows.append((f"tool {tool}", shutil.which(tool) is not None, shutil.which(tool) or "not on PATH"))
    for name, spec in vendor["clones"].items():
        state = clone_state(root, spec)
        if state == "missing" and spec["optional"]:
            rows.append((f"clone {name}", True, f"optional, not installed: scripts/setup.sh {name}"))
            continue
        rows.append((f"clone {name}", state is None, state or f"{spec['commit']} + {spec['patch'] or 'no patch'}"))
    for name, spec in vendor["weights"].items():
        dest = root / spec["dest"]
        if "group" in spec and not dest.exists():
            rows.append((f"weight {name}", True, f"optional, not installed: scripts/setup.sh {spec['group']}"))
            continue
        ok = dest.exists() and file_hash(dest) == spec["sha256"]
        rows.append((f"weight {name}", ok, "checksum matches" if ok else f"missing or wrong: {dest}"))
    env = subprocess_env(root)
    for name, spec in vendor["envs"].items():
        python = root / spec["path"] / "bin/python"
        exists = python.exists()
        if not exists and spec["optional"]:
            rows.append((f"env {name}", True, f"optional, not installed: scripts/setup.sh {name}"))
            continue
        real = python.resolve() if exists else python
        inside = exists and real.is_relative_to(root)
        rows.append((f"env {name}", exists and inside, str(real.relative_to(root)) if inside else f"outside project or missing: {real}"))
        if exists and spec["gpu_check"]:
            gpu = subprocess.run([str(python), "-c", spec["gpu_check"]], env=env, capture_output=True, text=True)
            rows.append((f"gpu {name}", gpu.returncode == 0, "CUDA available" if gpu.returncode == 0 else "CUDA unavailable"))
    settings = load_env_settings(root)
    for key, value in settings.items():
        if value.startswith("/"):
            rows.append((f"cache {key}", Path(value).is_relative_to(root), value))
    ms = yaml.safe_load((root / "config/default.yaml").read_text())["tools"]["musescore"]
    listed = subprocess.run(["flatpak", "info", ms["app_id"]], capture_output=True, text=True)
    rows.append(("musescore", listed.returncode == 0, ms["app_id"]))
    return rows
