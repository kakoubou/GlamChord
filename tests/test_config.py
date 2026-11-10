import json

import pytest
import yaml

from glamchord.config import ConfigError, deep_merge, load_config, validate


def _schema(root):
    return json.loads((root / "config/schema.json").read_text())


def test_defaults_are_valid(root):
    # The schema covers the files as written; parts derived from stereo_split are added after validation.
    data = yaml.safe_load((root / "config/default.yaml").read_text())
    data["instruments"] = yaml.safe_load((root / "config/instruments.yaml").read_text())
    validate(data, _schema(root))


def test_split_parts_are_derived_from_their_source(cfg):
    for source, spec in cfg["stereo_split"].items():
        for index, name in enumerate(spec["parts"]):
            part = cfg["parts"][name]
            assert part["split_from"] == source and part["stem"] == name
            assert part["tool_params"] == cfg["parts"][source]["tool_params"]
            assert cfg["clean"][name] == cfg["clean"][source]
            assert cfg["instruments"][name]["part_name"].endswith(spec["part_name_suffixes"][index])


def test_missing_key_rejected(cfg, root):
    del cfg["context"]["meter"]["switch_cost"]
    with pytest.raises(ConfigError, match="switch_cost"):
        validate(cfg, _schema(root))


def test_extra_key_rejected(cfg, root):
    cfg["context"]["meter"]["bogus"] = 1
    with pytest.raises(ConfigError, match="bogus"):
        validate(cfg, _schema(root))


def test_wrong_type_rejected(cfg, root):
    cfg["context"]["meter"]["switch_cost"] = "high"
    with pytest.raises(ConfigError, match="switch_cost"):
        validate(cfg, _schema(root))


def test_override_unknown_key_rejected():
    with pytest.raises(ConfigError, match="a.c"):
        deep_merge({"a": {"b": 1}}, {"a": {"c": 2}})


def test_priority_default_song_cli(root, tmp_path):
    song = tmp_path / "config.yaml"
    song.write_text(yaml.safe_dump({"context": {"meter": {"switch_cost": 9.0, "pickup_cost": 7.0}}}))
    cfg = load_config(root, song, {"context": {"meter": {"switch_cost": 11.0}}})
    assert cfg["context"]["meter"]["switch_cost"] == 11.0
    assert cfg["context"]["meter"]["pickup_cost"] == 7.0
    assert cfg["separate"]["shifts"] == 2


def test_schema_is_in_sync(root):
    from importlib.util import module_from_spec, spec_from_file_location
    spec = spec_from_file_location("gen_schema", root / "scripts/gen_schema.py")
    module = module_from_spec(spec)
    spec.loader.exec_module(module)
    data = yaml.safe_load((root / "config/default.yaml").read_text())
    data["instruments"] = yaml.safe_load((root / "config/instruments.yaml").read_text())
    current = _schema(root)
    current.pop("$schema")
    assert module.infer(data) == current


def _song(tmp_path, data):
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump(data))
    return path


def test_tool_params_follow_selected_tool(cfg):
    for part in cfg["parts"].values():
        assert part["tool_params"] == part["tool_options"][part["tool"]]


def test_every_listed_tool_can_be_selected(root, tmp_path):
    defaults = load_config(root, None, {})
    for name, part in defaults["parts"].items():
        if "split_from" in part:
            continue
        for tool in part["tool_options"]:
            cfg = load_config(root, _song(tmp_path, {"parts": {name: {"tool": tool}}}), {})
            assert cfg["parts"][name]["tool"] == tool
            assert cfg["parts"][name]["tool_params"] == part["tool_options"][tool]


def test_switch_and_tune_a_tool(root, tmp_path):
    song = {"parts": {"guitar": {"tool": "basic-pitch", "tool_options": {"basic-pitch": {"onset_threshold": 0.6}}}}}
    cfg = load_config(root, _song(tmp_path, song), {})
    assert cfg["parts"]["guitar"]["tool_params"]["onset_threshold"] == 0.6
    for name in cfg["stereo_split"]["guitar"]["parts"]:  # split parts follow their source part
        assert cfg["parts"][name]["tool_params"] == cfg["parts"]["guitar"]["tool_params"]


def test_tool_without_options_rejected(root, tmp_path):
    with pytest.raises(ConfigError, match="tool_options"):
        load_config(root, _song(tmp_path, {"parts": {"bass": {"tool": "adtof"}}}), {})
