"""Load and validate configuration. This module holds no defaults (docs/spec.md 5.3)."""
from __future__ import annotations

import copy
import json
from pathlib import Path

import jsonschema
import yaml


class ConfigError(Exception):
    """A configuration file is missing a key, has an extra key, or has a wrong type."""


def project_root() -> Path:
    for parent in Path(__file__).resolve().parents:
        if (parent / "pyproject.toml").exists() and (parent / "config").is_dir():
            return parent
    raise ConfigError("cannot locate the project root (no pyproject.toml next to config/)")


def _read_yaml(path: Path) -> dict:
    with path.open(encoding="utf-8") as handle:
        return yaml.safe_load(handle)


def load_env_settings(root: Path) -> dict[str, str]:
    """Environment variables every subprocess needs: caches inside the project (spec 4.4)."""
    data = _read_yaml(root / "config/default.yaml")
    env = {key: str(root / rel) for key, rel in data["env_paths"].items()}
    env.update({key: str(value) for key, value in data["env_values"].items()})
    return env


# A song config may add a whole entry here (e.g. a part for the other stem); the schema checks its shape.
ADDABLE_MAPS = {"parts", "clean", "quantize", "instruments"}


def deep_merge(base: dict, override: dict, trail: str | None = None) -> dict:
    """Overlay `override` on `base`. Keys unknown to `base` are errors, except new entries in ADDABLE_MAPS."""
    merged = dict(base)
    for key, value in override.items():
        where = f"{trail}.{key}" if trail else key
        if key not in base:
            if trail in ADDABLE_MAPS:
                merged[key] = copy.deepcopy(value)
                continue
            raise ConfigError(f"unknown configuration key: {where}")
        if isinstance(value, dict) and isinstance(base[key], dict):
            merged[key] = deep_merge(base[key], value, where)
        else:
            merged[key] = value
    return merged


def validate(data: dict, schema: dict) -> None:
    errors = sorted(jsonschema.Draft202012Validator(schema).iter_errors(data), key=lambda e: list(e.absolute_path))
    if errors:
        lines = [f"{'.'.join(str(p) for p in err.absolute_path) or '<root>'}: {err.message}" for err in errors]
        raise ConfigError("invalid configuration:\n  " + "\n  ".join(lines))


def load_config(root: Path, song_config: Path | None, cli_overrides: dict) -> dict:
    """default.yaml < song config.yaml < command line. Returns the validated resolved config."""
    merged = _read_yaml(root / "config/default.yaml")
    merged["instruments"] = _read_yaml(root / "config/instruments.yaml")
    if song_config is not None and song_config.exists():
        merged = deep_merge(merged, _read_yaml(song_config) or {})
    merged = deep_merge(merged, cli_overrides)
    validate(merged, json.loads((root / "config/schema.json").read_text()))
    return select_tool_params(merged)


def select_tool_params(cfg: dict) -> dict:
    """Each part lists parameters for every tool it can use (`tool_options`); `tool` picks one.

    The picked set becomes `tool_params`, which is what the steps read. A song config switches tools with
    `parts.<part>.tool` and tunes a tool with `parts.<part>.tool_options.<tool>.<key>`.
    """
    for name, part in cfg["parts"].items():
        if part["tool"] not in part["tool_options"]:
            raise ConfigError(f"parts.{name}.tool: {part['tool']!r} is not one of its tool_options "
                              f"({', '.join(part['tool_options'])})")
        part["tool_params"] = copy.deepcopy(part["tool_options"][part["tool"]])
    return cfg


def section(cfg: dict, dotted: str):
    node = cfg
    for part in dotted.split("."):
        node = node[part]
    return node
