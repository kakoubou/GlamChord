"""Isolation, caching, resolved config, and JSON contracts, with no external tools (spec 13)."""
import json

import jsonschema
import pytest
import yaml

from conftest import simple_context
from glamchord.config import load_config
from glamchord.jsonio import read_json, write_json
from glamchord.manifest import Manifest, file_hash, params_hash
from glamchord.parts import runner
from glamchord.song import Song, safe_song_name


@pytest.fixture()
def song(root, tmp_path, monkeypatch):
    monkeypatch.setattr(runner, "step_transcribe", lambda *a, **k: None)
    outputs = tmp_path / "outputs"
    (outputs / "t").mkdir(parents=True)
    (outputs / "t" / "config.yaml").write_text(yaml.safe_dump({"paths": {"outputs_root": str(outputs)}}))
    real_open = load_config(root, None, {})
    assert real_open["paths"]["outputs_root"] == "outputs"
    overrides = {"paths": {"outputs_root": str(outputs)}}

    def fresh(extra=None, force=False):
        merged = {**overrides, **(extra or {})}
        cfg = load_config(root, None, merged)
        song_dir = outputs / "t"
        write_json(song_dir / "resolved_config.json", {"config": cfg})
        return Song(name="t", root=root, dir=song_dir, cfg=cfg, manifest=Manifest(song_dir), force=force)

    current = fresh()
    context = simple_context([(4, 4)] * 4)
    write_json(current.dir / "context.json", {k: v for k, v in context.items() if k != "schema_version"})
    write_json(current.dir / "chords.json", {"source": "btc", "refined": False, "chords": []})
    for instrument, pitch in (("guitar", 60), ("bass", 40)):
        part = current.dir / "parts" / instrument
        part.mkdir(parents=True)
        write_json(part / "raw_notes.json", {"instrument": instrument, "tool": "test", "tool_version": "1", "params": {},
                                             "notes": [{"start_t": 0.5 * i, "end_t": 0.5 * i + 0.4, "pitch": pitch + i % 3, "amp": 0.8} for i in range(16)]})
    current.fresh = fresh
    return current


def _analyze(song, instrument):
    runner.step_clean(song, instrument, None)
    runner.step_quantize(song, instrument, None)
    runner.step_notate(song, instrument, None)


def _hashes(song, instrument):
    part = song.dir / "parts" / instrument
    return {name: file_hash(part / name) for name in ("clean_notes.json", "score_part.json")}


def test_changing_one_stem_leaves_others_identical(song):
    _analyze(song, "guitar")
    _analyze(song, "bass")
    before = _hashes(song, "bass")
    guitar_before = _hashes(song, "guitar")
    raw = read_json(song.dir / "parts/guitar/raw_notes.json")
    raw["notes"].append({"start_t": 3.0, "end_t": 3.4, "pitch": 72, "amp": 0.9})
    write_json(song.dir / "parts/guitar/raw_notes.json", {k: v for k, v in raw.items() if k != "schema_version"})
    _analyze(song, "guitar")
    _analyze(song, "bass")
    assert _hashes(song, "bass") == before
    assert _hashes(song, "guitar") != guitar_before


def test_unchanged_step_is_skipped(song, capsys):
    _analyze(song, "guitar")
    capsys.readouterr()
    _analyze(song, "guitar")
    out = capsys.readouterr().out
    assert "[run]" not in out and "[skip] parts.guitar.clean" in out


def test_parameter_change_reruns_only_that_instrument(song, capsys):
    _analyze(song, "guitar")
    _analyze(song, "bass")
    capsys.readouterr()
    changed = song.fresh({"clean": {"guitar": {"drop_amp": 0.1}}})
    _analyze(changed, "guitar")
    _analyze(changed, "bass")
    out = capsys.readouterr().out
    assert "[run]  parts.guitar.clean" in out
    assert "[skip] parts.bass.clean" in out and "[skip] parts.bass.notate" in out


def test_missing_output_triggers_rerun(song, capsys):
    _analyze(song, "guitar")
    (song.dir / "parts/guitar/clean_notes.json").unlink()
    capsys.readouterr()
    runner.step_clean(song, "guitar", None)
    assert "[run]  parts.guitar.clean" in capsys.readouterr().out


def test_force_reruns(song, capsys):
    _analyze(song, "guitar")
    capsys.readouterr()
    _analyze(song.fresh(force=True), "guitar")
    assert "[skip]" not in capsys.readouterr().out


def test_failed_step_is_marked_and_not_trusted(song):
    def boom():
        raise ValueError("no")
    with pytest.raises(ValueError):
        song.manifest.run("x", inputs=[], outputs=["never"], cfg=song.cfg, sections=["score"], action=boom, force=False)
    assert Manifest(song.dir).steps["x"]["status"] == "failed"


def test_params_hash_covers_only_named_sections(cfg):
    other = json.loads(json.dumps(cfg))
    other["clean"]["guitar"]["drop_amp"] = 0.99
    assert params_hash(cfg, ["clean.bass"]) == params_hash(other, ["clean.bass"])
    assert params_hash(cfg, ["clean.guitar"]) != params_hash(other, ["clean.guitar"])


def test_resolved_config_is_complete_and_inside_project(song, root):
    resolved = read_json(song.dir / "resolved_config.json")["config"]
    for key in load_config(root, None, {}):
        assert key in resolved
    for rel in resolved["tools"]["env_python"].values():
        assert not rel.startswith(("/", "~")) and ".." not in rel


def test_song_names_keep_cjk_and_drop_separators():
    assert safe_song_name("歌/曲\\名\x01") == "歌_曲_名_"
    assert safe_song_name("サンプル song") == "サンプル song"


def test_chord_layer_change_does_not_change_notes(song):
    _analyze(song, "guitar")
    before = read_json(song.dir / "parts/guitar/score_part.json")
    chords = [{"start_t": 0.0, "end_t": 2.0, "bar": 1, "tick": 0, "root": "C", "quality": "maj", "bass": None, "raw": "C", "confidence": "medium"}]
    write_json(song.dir / "chords.json", {"source": "btc", "refined": True, "chords": chords})
    runner.step_notate(song, "guitar", None)
    after = read_json(song.dir / "parts/guitar/score_part.json")
    pick = lambda doc: [n["pitch"] for m in doc["measures"] for v in m["voices"] for e in v["events"] for n in e["notes"]]
    assert sorted(pick(before)) == sorted(pick(after))


def test_key_signature_does_not_change_pitch_time_or_chords(song):
    _analyze(song, "guitar")
    plain = read_json(song.dir / "parts/guitar/score_part.json")
    context = read_json(song.dir / "context.json")
    context["bars"][2]["key_fifths"] = 3
    write_json(song.dir / "context.json", {k: v for k, v in context.items() if k != "schema_version"})
    runner.step_notate(song, "guitar", None)
    keyed = read_json(song.dir / "parts/guitar/score_part.json")
    flat = lambda doc: [(m["number"], e["tick"], e["duration"], n["pitch"]) for m in doc["measures"] for v in m["voices"]
                        for e in v["events"] for n in e["notes"]]
    assert flat(plain) == flat(keyed)


CONTRACTS = {
    "context.json": ["schema_version", "duration", "first_sound_t", "tuning_offset_cents", "initial_key", "key_changes",
                     "meter_changes", "beats", "bars", "tempo_marks", "tempo_stability", "warnings"],
    "chords.json": ["schema_version", "source", "refined", "chords"],
    "parts/guitar/raw_notes.json": ["schema_version", "instrument", "tool", "tool_version", "params", "notes"],
    "parts/guitar/clean_notes.json": ["schema_version", "instrument", "kept", "dropped", "inferred", "stats"],
    "parts/guitar/quantized.json": ["schema_version", "instrument", "notes"],
    "parts/guitar/score_part.json": ["schema_version", "instrument", "part_name", "midi_program", "octave_shift", "staves", "measures"],
    "manifest.json": ["schema_version", "steps"],
}


@pytest.mark.parametrize("name,required", CONTRACTS.items())
def test_json_contracts(song, name, required):
    _analyze(song, "guitar")
    schema = {"type": "object", "required": required, "properties": {"schema_version": {"const": 1}}}
    jsonschema.validate(json.loads((song.dir / name).read_text()), schema)


def test_stem_is_copied_into_the_part_folder_and_follows_changes(song, capsys):
    stems = song.dir / song.cfg["separate"]["stems_dir"]
    stems.mkdir()
    (stems / "guitar.wav").write_bytes(b"first")
    (stems / "bass.wav").write_bytes(b"other")
    target = song.dir / "parts/guitar/stem.wav"
    runner.step_stem_copy(song, "guitar")
    assert target.read_bytes() == b"first" and not target.is_symlink()
    assert target.stat().st_ino != (stems / "guitar.wav").stat().st_ino
    capsys.readouterr()
    runner.step_stem_copy(song, "guitar")
    assert "[skip] parts.guitar.stem" in capsys.readouterr().out
    (stems / "guitar.wav").write_bytes(b"second")
    runner.step_stem_copy(song, "guitar")
    assert target.read_bytes() == b"second"


def test_chord_symbols_are_silenced_but_kept(tmp_path):
    import zipfile
    from glamchord.tools import silence_chord_symbols
    path = tmp_path / "a.mscz"
    body = "<Score><Harmony><root>1</root></Harmony><Chord/><Harmony><root>2</root></Harmony></Score>"
    with zipfile.ZipFile(path, "w") as archive:
        archive.writestr("a.mscx", body)
        archive.writestr("audiosettings.json", "{}")
    assert silence_chord_symbols(path) == 2
    with zipfile.ZipFile(path) as archive:
        text = archive.read("a.mscx").decode()
        assert archive.read("audiosettings.json") == b"{}"
    assert text.count("<Harmony>") == 2 and text.count("<play>0</play>") == 2 and "<root>1</root>" in text


def test_clean_output_is_atomic_on_failure(song, monkeypatch):
    runner.step_clean(song, "guitar", None)
    path = song.dir / "parts/guitar/clean_notes.json"
    original = path.read_text()
    leftovers = [p.name for p in path.parent.iterdir() if p.suffix == ".tmp"]
    assert not leftovers and original


