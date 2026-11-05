import numpy as np

from glamchord.context import key as K
from glamchord.context.build import bar_ticks, load_overrides
from glamchord.context.evidence import NoEvidence
from glamchord.context import meter as M


class Always:
    source_count = 1

    @staticmethod
    def chord_flags():
        return np.ones(4096, dtype=bool)

    @staticmethod
    def at_beat(i):
        return ["chord change"]


def _beats(n, period=0.5):
    return np.arange(n) * period


def _plan_sizes(beats, downbeats, cfg, evidence=None, overrides=()):
    evidence = evidence if evidence is not None else NoEvidence(len(beats))
    result = M.plan_bars(beats, downbeats, list(overrides), evidence, cfg["context"]["meter"])
    sizes = [round(b.end - b.start) for b in result.bars if not b.pickup]
    return result, sizes


def test_constant_44(cfg):
    beats = _beats(40)
    result, sizes = _plan_sizes(beats, beats[::4], cfg)
    assert set(sizes) == {4} and result.changes == []


def test_pickup_detected(cfg):
    beats = _beats(41)
    result, sizes = _plan_sizes(beats, beats[1::4], cfg)
    assert result.bars[0].pickup and set(sizes) == {4} and result.changes == []


def test_false_single_downbeat_is_ignored(cfg):
    beats = _beats(40)
    downbeats = np.sort(np.concatenate([beats[::4], [beats[10]]]))
    result, sizes = _plan_sizes(beats, downbeats, cfg)
    assert set(sizes) == {4} and result.changes == []


def test_real_single_bar_change_kept_with_evidence(cfg):
    pattern = [4, 4, 4, 2, 4, 4, 4, 4]
    idx = np.cumsum([0, *pattern])
    beats = _beats(int(idx[-1]) + 1)
    result, sizes = _plan_sizes(beats, beats[idx[:-1]], cfg, evidence=Always)
    assert sizes[:len(pattern)] == pattern
    assert len(result.changes) == 2


def test_single_bar_change_without_evidence_is_rejected(cfg):
    pattern = [4, 4, 4, 2, 4, 4, 4, 4]
    idx = np.cumsum([0, *pattern])
    beats = _beats(int(idx[-1]) + 1)
    result, sizes = _plan_sizes(beats, beats[idx[:-1]], cfg)
    assert 2 not in sizes and any("beat-model error" in w for w in result.warnings)


def test_section_change_44_to_34(cfg):
    pattern = [4] * 6 + [3] * 8
    idx = np.cumsum([0, *pattern])
    beats = _beats(int(idx[-1]) + 1)
    result, sizes = _plan_sizes(beats, beats[idx[:-1]], cfg, evidence=Always)
    assert sizes[:6] == [4] * 6 and sizes[6:14] == [3] * 8
    assert result.changes[0]["start_beat"] == 24


def test_override_wins_and_is_uniform(cfg):
    beats = _beats(40)
    overrides = [{"start_t": beats[8], "beats": 7, "beat_type": 8, "n_bars": 2}]
    result, _ = _plan_sizes(beats, beats[::4], cfg, overrides=overrides)
    manual = [b for b in result.bars if b.source == "override"]
    assert len(manual) == 2 and manual[0].time == {"beats": 7, "beat_type": 8} and manual[0].uniform
    assert any(c.get("source") == "override" for c in result.changes)


def test_meter_after_an_override_is_reported(cfg):
    beats = _beats(40)
    overrides = [{"start_t": beats[8], "beats": 3, "beat_type": 4, "n_bars": 2}]
    result, _ = _plan_sizes(beats, beats[::4], cfg, evidence=Always, overrides=overrides)
    autos = [c for c in result.changes if "source" not in c]
    assert autos and autos[0]["start_beat"] == 14


def test_overrides_file(tmp_path):
    assert load_overrides(tmp_path / "none.yaml") == {"meter": [], "key": []}
    path = tmp_path / "o.yaml"
    path.write_text("meter:\n  - {start_t: 45.2, beats: 7, beat_type: 8}\nkey:\n  - {start_t: 80, fifths: none}\n")
    data = load_overrides(path)
    assert data["meter"][0]["n_bars"] is None and data["key"][0]["fifths"] == "none"


def test_bar_ticks():
    assert bar_ticks({"beats": 4, "beat_type": 4}, 12) == 48
    assert bar_ticks({"beats": 6, "beat_type": 8}, 12) == 36
    assert bar_ticks({"beats": 7, "beat_type": 8}, 12) == 42
    assert bar_ticks({"beats": 2, "beat_type": 4}, 12) == 24


# --- key ---------------------------------------------------------------------

def _seg(root, quality, duration=2.0):
    return {"root": root, "quality": quality, "duration": duration}


def _chroma_for(fifths, n):
    from glamchord.constants import KS_MAJOR
    tonic = K.tonic_pitch_class(fifths)
    return np.tile(np.roll(KS_MAJOR, tonic), (n, 1))


def _changes(bars, fifths_start, chroma, cfg):
    return K.find_key_changes(bars, chroma, fifths_start, cfg["context"]["key"])


def test_initial_key_ab(cfg):
    segments = [_seg("G#", "maj", 8), _seg("D#", "maj", 4), _seg("C", "min", 4), _seg("F", "min7", 8), _seg("A#", "min7", 4)]
    from glamchord.constants import KS_MAJOR
    chroma = np.roll(KS_MAJOR, 8)
    result = K.initial_key(segments, chroma, cfg["context"]["key"])
    assert result["fifths"] == -4 and result["mode"] == "major" and result["tonic"] == "Ab"


def test_clear_modulation_marked(cfg):
    in_c = [[_seg("C", "maj")], [_seg("F", "maj")], [_seg("G", "7")], [_seg("C", "maj")]] * 3
    in_ab = [[_seg("G#", "maj")], [_seg("C#", "maj")], [_seg("D#", "7")], [_seg("G#", "maj")]] * 3
    bars = in_c + in_ab
    chroma = np.vstack([_chroma_for(0, 12), _chroma_for(-4, 12)])
    changes = _changes(bars, 0, chroma, cfg)
    assert len(changes) == 1 and changes[0]["fifths"] == -4 and abs(changes[0]["bar_index"] - 12) <= 1


def test_ii_v_chain_not_marked(cfg):
    roots = ["D", "G", "C", "F", "A#", "D#", "G#", "C#", "F#", "B", "E", "A"]
    cycle = []
    for i in range(0, 12):
        cycle.append([_seg(roots[i], "min7"), _seg(roots[(i + 1) % 12], "7")])
    bars = cycle * 2
    chroma = np.vstack([_chroma_for((i * -2) % 12 - 6, 1) for i in range(24)])
    assert _changes(bars, 0, chroma, cfg) == []


def test_relative_keys_not_marked(cfg):
    bars = [[_seg("C", "maj")], [_seg("G", "maj")]] * 6 + [[_seg("A", "min")], [_seg("E", "min")]] * 6
    assert _changes(bars, 0, _chroma_for(0, 24), cfg) == []


def test_short_detour_not_marked(cfg):
    home = [[_seg("C", "maj")], [_seg("G", "7")]] * 8
    detour = [[_seg("G#", "maj")], [_seg("D#", "7")]] * 3
    bars = home + detour + home
    chroma = np.vstack([_chroma_for(0, 16), _chroma_for(-4, 6), _chroma_for(0, 16)])
    assert _changes(bars, 0, chroma, cfg) == []


def test_key_changes_off(cfg):
    in_c = [[_seg("C", "maj")]] * 12
    in_ab = [[_seg("G#", "maj")]] * 12
    params = {**cfg["context"]["key"], "key_changes": "off"}
    assert K.find_key_changes(in_c + in_ab, np.vstack([_chroma_for(0, 12), _chroma_for(-4, 12)]), 0, params) == []


def test_stray_downbeats_do_not_become_short_bars(cfg):
    """The tracker keeps a two-beat pulse after a real 2/4 bar; chord changes show the real bars (seen in synthesis)."""
    pattern = [4] * 6 + [2] + [4] * 6
    idx = np.cumsum([0, *pattern])
    beats = _beats(int(idx[-1]) + 1)
    stray = [idx[6] + 4 - 2 + 2, idx[7] + 2, idx[8] + 2]
    downbeats = np.sort(np.concatenate([beats[idx[:-1]], beats[stray]]))

    class ChordsOnBars:
        source_count = 1

        @staticmethod
        def chord_flags():
            flags = np.zeros(len(beats), dtype=bool)
            flags[idx[:-1]] = True
            return flags

        @staticmethod
        def at_beat(i):
            return ["chord change"] if ChordsOnBars.chord_flags()[i] else []

    _, sizes = _plan_sizes(beats, downbeats, cfg, evidence=ChordsOnBars)
    assert sizes[:len(pattern)] == pattern
