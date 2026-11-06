from conftest import simple_context
from glamchord.clean import clean_notes, filter_ghosts, find_repeat_groups, similarity
from glamchord.select import decide
from glamchord.timemap import TimeMap
from glamchord.parts.transcribe import segment_pitch_curve

import numpy as np


class FixedEvidence:
    def __init__(self, value):
        self.value = value

    def at(self, t, pitch, window):
        return self.value


def _n(t, pitch, amp=0.8, d=0.1):
    return {"start_t": t, "end_t": t + d, "pitch": pitch, "amp": amp}


def _raw(notes):
    return {"instrument": "guitar", "notes": notes}


def _params(cfg):
    return {**cfg["clean"]["guitar"], "correct_offset": False}


def _riff_bars(context, skip=None, pitches=(60, 64, 67, 72)):
    timemap = TimeMap(context)
    notes = []
    for index in range(len(context["bars"])):
        base = timemap.bar_tick_starts[index]
        for k, pitch in enumerate(pitches):
            if skip == (index, k):
                continue
            notes.append(_n(timemap.to_time(base + k * 12), pitch))
    return notes


def test_ghost_requires_all_conditions(cfg):
    timemap = TimeMap(simple_context([(4, 4)]))
    params = cfg["clean"]["guitar"]
    kept, dropped = filter_ghosts([_n(0.0, 48, 0.8), _n(0.0, 60, 0.3)], timemap, 3, params)
    assert [n["pitch"] for n in kept] == [48] and dropped[0]["reason"] == "ghost:+12 of 48"
    kept, _ = filter_ghosts([_n(0.0, 48, 0.8), _n(0.0, 60, 0.9)], timemap, 3, params)   # loud: a real note
    assert len(kept) == 2
    kept, _ = filter_ghosts([_n(0.0, 48, 0.8), _n(0.0, 62, 0.3)], timemap, 3, params)   # not a harmonic interval
    assert len(kept) == 2
    kept, _ = filter_ghosts([_n(0.0, 48, 0.2), _n(0.0, 60, 0.3)], timemap, 3, params)   # lower note too weak
    assert len(kept) == 2


def test_every_removal_is_recorded(cfg):
    context = simple_context([(4, 4)] * 2)
    raw = [_n(0.0, 60), _n(0.5, 20), _n(1.0, 60, d=0.01), _n(1.5, 62, 0.2)]
    out = clean_notes(_raw(raw), context, _params(cfg), [40, 88], None)
    assert len(out["kept"]) + len(out["dropped"]) == len(raw)
    assert all(row["reason"] for row in out["dropped"])


def test_template_only_fills_with_evidence(cfg):
    context = simple_context([(4, 4)] * 6)
    raw = _riff_bars(context, skip=(3, 1))
    with_evidence = clean_notes(_raw(raw), context, _params(cfg), [40, 88], FixedEvidence(0.9))
    assert len(with_evidence["inferred"]) == 1 and with_evidence["inferred"][0]["confidence"] == "inferred"
    without = clean_notes(_raw(raw), context, _params(cfg), [40, 88], FixedEvidence(0.0))
    assert without["inferred"] == [] and len(without["template_missing"]) == 1
    none = clean_notes(_raw(raw), context, _params(cfg), [40, 88], None)
    assert none["inferred"] == []


def test_note_outside_template_is_kept_low_when_enabled(cfg):
    context = simple_context([(4, 4)] * 6)
    raw = [*_riff_bars(context), _n(context["bars"][2]["start_t"] + 0.25, 70, 0.6)]
    out = clean_notes(_raw(raw), context, {**_params(cfg), "keep_low_confidence": True}, [40, 88], None)
    extra = [n for n in out["kept"] if n["pitch"] == 70]
    assert extra and extra[0]["confidence"] == "low"


def test_note_outside_template_is_dropped_by_default(cfg):
    context = simple_context([(4, 4)] * 6)
    raw = [*_riff_bars(context), _n(context["bars"][2]["start_t"] + 0.25, 70, 0.6)]
    out = clean_notes(_raw(raw), context, _params(cfg), [40, 88], None)
    assert all(n["pitch"] != 70 for n in out["kept"])
    assert [n["reason"] for n in out["dropped"] if n["pitch"] == 70] == ["low:outside template"]
    assert out["stats"]["low"] == 1 and len(out["kept"]) == len(raw) - 1


def test_template_never_rewrites_a_detected_pitch(cfg):
    context = simple_context([(4, 4)] * 6)
    raw = _riff_bars(context, skip=(2, 1))
    raw.append(_n(context["bars"][2]["start_t"] + 0.5, 65))     # a real variation at the same position
    for keep in (True, False):
        out = clean_notes(_raw(raw), context, {**_params(cfg), "keep_low_confidence": keep}, [40, 88], None)
        bar_notes = [n["pitch"] for n in out["kept"] if context["bars"][2]["start_t"] <= n["start_t"] < context["bars"][2]["end_t"]]
        assert 64 not in bar_notes and (65 in bar_notes) == keep


def test_only_equal_length_bars_are_compared(cfg):
    context = simple_context([(4, 4), (4, 4), (4, 4), (3, 4), (3, 4), (3, 4)])
    same = {(0, 60), (12, 62), (24, 64)}
    sets = {i: set(same) for i in range(6)}
    groups = find_repeat_groups(sets, context["bars"], cfg["clean"]["guitar"])
    assert sorted(g.bars for g in groups) == [[0, 1, 2], [3, 4, 5]]


def test_several_repeat_groups_can_coexist(cfg):
    context = simple_context([(4, 4)] * 6)
    a, b = {(0, 60), (12, 62)}, {(6, 70), (18, 72)}
    sets = {0: a, 1: b, 2: a, 3: b, 4: a, 5: b}
    assert len(find_repeat_groups(sets, context["bars"], cfg["clean"]["guitar"])) == 2


def test_similarity_edges():
    assert similarity(set(), {(0, 1)}) == 0.0
    assert similarity({(0, 1), (3, 2)}, {(0, 1)}) == 0.5


def test_selection_matches_sample_baseline(cfg):
    levels = {"bass": 0.034, "guitar": 0.032, "drums": 0.029, "vocals": 0.021, "piano": 0.004, "other": 0.006}
    result = decide(levels, cfg["select"], None)
    assert sorted(result["instruments"]) == ["bass", "drums", "guitar", "vocals"]
    assert all(row["reason"] for row in result["stems"].values())


def test_instruments_option_overrides_selection(cfg):
    levels = {"bass": 0.034, "piano": 0.004, "other": 0.006}
    assert decide(levels, cfg["select"], ["piano"])["instruments"] == ["piano"]


def test_pitch_curve_segmentation(cfg):
    # pYIN segmentation values from main; the vocals tool may be switched to another transcriber in config.
    params = {"median_seconds": 0.05, "max_gap_seconds": 0.03, "min_note_seconds": 0.08, "round_digits": 4}
    hop = 0.01
    times = np.arange(0.0, 1.0, hop)
    midi = np.full(100, np.nan)
    midi[10:40] = 60.1
    midi[40:42] = 61.0    # a brief slide, shorter than a note
    midi[42:70] = 62.0
    notes = segment_pitch_curve(times, midi, np.ones(100), np.ones(100), params)
    assert [n["pitch"] for n in notes] == [60, 62]
    assert notes[0]["start_t"] == 0.1


def test_quiet_stem_carrying_part_of_the_mix_is_kept(cfg):
    # feeling_good: a piano heard only in the intro is 22% of the loudest stem but all of the mix there.
    levels = {"drums": 0.138, "bass": 0.108, "piano": 0.030, "other": 0.027}
    shares = {"drums": 0.76, "bass": 0.91, "piano": 1.0, "other": 0.17}
    result = decide(levels, cfg["select"], None, shares)
    assert result["instruments"] == ["drums", "bass", "piano"]
    assert "混音" in result["stems"]["piano"]["reason"]


def test_quiet_stem_with_small_mix_share_is_skipped(cfg):
    # cant_stop has no keyboard: its piano stem is 11% of the loudest and at most 8% of the mix.
    levels = {"guitar": 0.12, "piano": 0.013}
    shares = {"guitar": 1.0, "piano": 0.08}
    assert decide(levels, cfg["select"], None, shares)["instruments"] == ["guitar"]


def test_mix_share_ignores_near_silent_windows(tmp_path, cfg):
    import numpy as np
    import soundfile as sf
    from glamchord.select import max_mix_share
    sr = 8000
    t = np.arange(sr * 20) / sr
    loud = np.sin(2 * np.pi * 220 * t) * (t < 10)
    hiss = 1e-4 * np.sin(2 * np.pi * 330 * t) * (t >= 10)
    sf.write(tmp_path / "mix.wav", loud + hiss, sr)
    sf.write(tmp_path / "stem.wav", hiss, sr)
    params = cfg["select"]
    assert max_mix_share(tmp_path / "stem.wav", tmp_path / "mix.wav", params["window_seconds"],
                         params["mix_floor_ratio"]) < params["min_mix_share"]
