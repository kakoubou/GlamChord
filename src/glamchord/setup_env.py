"""Build vendor clones, weights, and tool environments from config/vendor.yaml. Idempotent."""
from __future__ import annotations

import hashlib
import os
import subprocess
import sys
import urllib.request
from pathlib import Path

import yaml

from glamchord.config import load_env_settings, project_root
from glamchord.constants import READ_CHUNK_BYTES


def _run(cmd: list[str], cwd: Path | None = None) -> None:
    print("+", " ".join(cmd), flush=True)
    subprocess.run(cmd, cwd=cwd, check=True)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(READ_CHUNK_BYTES):
            digest.update(chunk)
    return digest.hexdigest()


def clone_state(root: Path, spec: dict) -> str | None:
    """Return None when the clone matches its locked commit and patch, else a description."""
    path = root / spec["path"]
    if not (path / ".git").exists():
        return "missing"
    head = subprocess.run(["git", "rev-parse", "HEAD"], cwd=path, capture_output=True, text=True).stdout.strip()
    if not head.startswith(spec["commit"]):
        return f"HEAD is {head}, expected {spec['commit']}"
    diff = subprocess.run(["git", "diff"], cwd=path, capture_output=True, text=True).stdout
    wanted = (root / spec["patch"]).read_text() if spec["patch"] else ""
    if _changed_lines(diff) != _changed_lines(wanted):
        return "working tree differs from the locked patch"
    return None


def _changed_lines(diff: str) -> list[str]:
    return [line for line in diff.splitlines() if line[:1] in "+-" or line.startswith("diff ")]


def ensure_clone(root: Path, name: str, spec: dict) -> None:
    state = clone_state(root, spec)
    if state is None:
        print(f"[skip] clone {name}")
        return
    path = root / spec["path"]
    if state != "missing":
        raise SystemExit(f"{path}: {state}. Inspect it, then delete the directory and re-run.")
    path.parent.mkdir(parents=True, exist_ok=True)
    _run(["git", "clone", spec["remote"], str(path)])
    _run(["git", "checkout", "--detach", spec["commit"]], cwd=path)
    if spec["patch"]:
        _run(["git", "apply", str(root / spec["patch"])], cwd=path)
    for rel in spec["verify_files"]:
        if not (path / rel).exists():
            raise SystemExit(f"{path / rel} is missing after clone")


def ensure_weight(root: Path, name: str, spec: dict) -> None:
    dest = root / spec["dest"]
    if dest.exists() and sha256_file(dest) == spec["sha256"]:
        print(f"[skip] weight {name}")
    else:
        dest.parent.mkdir(parents=True, exist_ok=True)
        tmp = dest.with_name(dest.name + ".part")
        print(f"+ download {spec['url']}", flush=True)
        urllib.request.urlretrieve(spec["url"], tmp)
        actual = sha256_file(tmp)
        if actual != spec["sha256"]:
            tmp.unlink()
            raise SystemExit(f"{name}: SHA-256 mismatch: got {actual}, expected {spec['sha256']}")
        tmp.replace(dest)
    if "sidecar" in spec:
        sidecar = root / spec["sidecar"]["path"]
        sidecar.write_text(spec["sidecar"]["content"])


def ensure_env(root: Path, name: str, spec: dict) -> None:
    path = root / spec["path"]
    lock = root / spec["lock"]
    stamp = path / ".lock.sha256"
    wanted = sha256_file(lock)
    if stamp.exists() and stamp.read_text().strip() == wanted:
        print(f"[skip] env {name}")
        return
    _run(["uv", "python", "install", "--no-bin", spec["python"]])
    _run(["uv", "venv", "--clear", "--python", spec["python"], str(path)])
    _run(["uv", "pip", "install", "--python", str(path / "bin/python"),
          "--index-strategy", "unsafe-best-match", "-r", str(lock)])
    if "editable" in spec:
        _run(["uv", "pip", "install", "--python", str(path / "bin/python"), "--no-deps", "-e", str(root / spec["editable"])])
        # External code stays exactly as locked: undo what the build wrote into its tracked files.
        if "restore_after_install" in spec:
            _run(["git", "checkout", "--", spec["restore_after_install"]], cwd=root / spec["editable"])
    stamp.write_text(wanted + "\n")


def main() -> int:
    root = project_root()
    os.environ.update(load_env_settings(root))
    vendor = yaml.safe_load((root / "config/vendor.yaml").read_text())
    # Named arguments add optional items (e.g. `scripts/setup.sh transkun adtof`); required items always run.
    requested = set(sys.argv[1:])
    for name, spec in vendor["clones"].items():
        if not spec["optional"] or name in requested:
            ensure_clone(root, name, spec)
    for name, spec in vendor["weights"].items():
        if "group" not in spec or spec["group"] in requested:
            ensure_weight(root, name, spec)
    for name, spec in vendor["envs"].items():
        if not spec["optional"] or name in requested:
            ensure_env(root, name, spec)
    print("setup finished")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
