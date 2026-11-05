import copy
import re
import xml.etree.ElementTree as ET

from conftest import simple_context
from glamchord.merge import check_alignment, full_score
from glamchord.musicxml import write_score
from glamchord.notation.fingering import assign_fingering
from glamchord.notation.rhythm import Splitter, irregular_groups, value_table
from glamchord.notation.score import ScoreContext, apply_score, octave_rule
from glamchord.notation.voices import assign_voices
from glamchord.parts.piano import split_hands
from glamchord.quantize import quantize_notes

DIV = 12


def _note(abs_start, abs_end, pitch, bar=1, tick=None, confidence="high"):
    return {"abs_start": abs_start, "abs_end": abs_end, "pitch": pitch, "bar": bar,
            "start_tick": abs_start if tick is None else tick, "end_bar": bar, "end_tick": abs_end,
            "confidence": confidence, "amp": 0.8}


def _build(notes, context, cfg, instrument="guitar", chords=(), groups=()):
    params = cfg["parts"][instrument]
    definition = cfg["instruments"][params["display_instrument"]]
    tuning = params["tunings"][params["tuning"]] if params["layout"] == "tab" else None
    shared = ScoreContext(context=context, chords=list(chords), divisions=DIV, params=cfg["notation"])
    return apply_score(notes, instrument=instrument, definition=definition, part_params=params, shared=shared,
                       repeat_groups=list(groups), tuning=tuning)


def _options(cfg):
    n = cfg["notation"]
    return {"divisions": DIV, "clefs": n["clefs"], "colors": n["colors"], "compound": n["compound_tempo"]}


def _doc(score, cfg, **flags):
    part = {**score, "show_chords": True, "show_tempo": True, "drop_tab": False, **flags}
    return ET.fromstring(re.sub(r"<!DOCTYPE[^>]*>", "", write_score([part], "t", _options(cfg))))


# --- rhythm ------------------------------------------------------------------

def _split(time, ticks, start, length, cfg, is_rest=False):
    return Splitter(time, ticks, DIV, cfg["notation"]["rhythm"]).split(start, length, is_rest=is_rest)


def test_whole_note_stays_whole(cfg):
    assert _split({"beats": 4, "beat_type": 4}, 48, 0, 48, cfg) == [(0, 48)]


def test_half_note_stays_half_and_does_not_cross_the_middle(cfg):
    t = {"beats": 4, "beat_type": 4}
    assert _split(t, 48, 0, 24, cfg) == [(0, 24)]
    assert _split(t, 48, 12, 24, cfg) == [(12, 12), (24, 12)]


def test_dotted_within_beat(cfg):
    assert _split({"beats": 4, "beat_type": 4}, 48, 0, 9, cfg) == [(0, 9)]
    assert _split({"beats": 4, "beat_type": 4}, 48, 0, 18, cfg) == [(0, 18)]


def test_six_eight_groups_in_dotted_quarters(cfg):
    t = {"beats": 6, "beat_type": 8}
    assert _split(t, 36, 0, 18, cfg) == [(0, 18)]
    assert _split(t, 36, 12, 12, cfg) == [(12, 6), (18, 6)]


def test_irregular_default_puts_three_last():
    assert irregular_groups(7) == [2, 2, 3]
    assert irregular_groups(5) == [2, 3]


def test_triplet_values_exist():
    table = value_table(DIV)
    assert table[4].type == "eighth" and table[4].tuplet
    assert table[3].type == "16th" and not table[3].tuplet
    assert table[9].dots == 1


# --- fingering ---------------------------------------------------------------

STANDARD = [40, 45, 50, 55, 59, 64]


def test_fingering_identity_and_no_string_conflict(cfg):
    notes = [_note(0, 24, 45), _note(0, 12, 60), _note(12, 24, 64), _note(24, 36, 40), _note(24, 36, 47)]
    assign_fingering(notes, STANDARD, [], cfg["notation"]["fingering"])
    count = len(STANDARD)
    for n in notes:
        assert STANDARD[count - n["string"]] + n["fret"] == n["pitch"]
    for a in notes:
        for b in notes:
            if a is not b and a["string"] == b["string"]:
                assert a["abs_end"] <= b["abs_start"] or b["abs_end"] <= a["abs_start"]


def test_repeat_group_gets_identical_fingering(cfg):
    riff = [(0, 60), (3, 58), (6, 56), (9, 63)]
    notes = []
    for bar in range(1, 7):
        base = (bar - 1) * 48
        notes += [_note(base + t, base + t + 3, p, bar=bar, tick=t) for t, p in riff]
    groups = [{"bars": list(range(1, 7)), "ticks": 48, "template": [list(r) for r in riff]}]
    assign_fingering(notes, STANDARD, groups, cfg["notation"]["fingering"])
    seen = {}
    for n in notes:
        seen.setdefault((n["start_tick"], n["pitch"]), set()).add((n["string"], n["fret"]))
    assert all(len(v) == 1 for v in seen.values())


def test_impossible_note_stays_in_score_and_is_reported(cfg):
    context = simple_context([(4, 4)])
    score = _build([_note(0, 12, 20)], context, cfg)
    assert score["report"]["unplayable"]
    assert any(e["notes"] for v in score["measures"][0]["voices"] if v["staff"] == 1 for e in v["events"])


# --- voices ------------------------------------------------------------------

def test_sustained_bass_goes_to_second_voice(cfg):
    notes = [_note(0, 24, 40), *[_note(t, t + 6, 60) for t in (0, 6, 12, 18)]]
    upper, lower = assign_voices(notes, cfg["notation"]["voices"])
    assert [n["pitch"] for n in lower[0].notes] == [40] and len(upper) == 4


def test_short_overlap_is_trimmed_not_split(cfg):
    upper, lower = assign_voices([_note(0, 8, 60), _note(6, 12, 62)], cfg["notation"]["voices"])
    assert not lower and upper[0].end == 6


# --- whole bars --------------------------------------------------------------

def _voice_totals_ok(score):
    for m in score["measures"]:
        for v in m["voices"]:
            assert sum(e["duration"] for e in v["events"]) == m["ticks"]


def test_changing_meter_fills_every_bar(cfg):
    context = simple_context([(4, 4), (2, 4), (3, 4), (6, 8)])
    notes = [_note(0, 72, 60), _note(72, 84, 62), _note(84, 90, 64)]
    score = _build(notes, context, cfg)
    _voice_totals_ok(score)
    root = _doc(score, cfg)
    measures = root.find("part").findall("measure")
    assert [m.find("attributes/time/beats").text if m.find("attributes/time") is not None else None for m in measures] == ["4", "2", "3", "6"]


def test_tie_carries_across_the_bar(cfg):
    context = simple_context([(4, 4), (4, 4)])
    score = _build([_note(36, 60, 60)], context, cfg)
    events = [e for m in score["measures"] for v in m["voices"] if v["staff"] == 1 and v["voice"] == 1 for e in v["events"] if not e["rest"]]
    assert events[0]["notes"][0]["tie_start"] and events[-1]["notes"][0]["tie_stop"]


def test_harmony_precedes_a_note_at_its_tick(cfg):
    context = simple_context([(4, 4)])
    chords = [{"bar": 1, "tick": 0, "root": "Eb", "quality": "maj", "bass": "G"}, {"bar": 1, "tick": 24, "root": "C", "quality": "min", "bass": None}]
    score = _build([_note(0, 48, 67)], context, cfg, chords=chords)
    measure = _doc(score, cfg).find("part/measure")
    tags = [child.tag for child in measure]
    assert tags.index("harmony") < tags.index("note")
    harmonies = measure.findall("harmony")
    assert harmonies[0].find("bass/bass-step").text == "G" and harmonies[1].find("kind").text == "minor"


def test_confidence_colors_written(cfg):
    context = simple_context([(4, 4)])
    score = _build([_note(0, 12, 60, confidence="inferred"), _note(12, 24, 62, confidence="low"), _note(24, 36, 64)], context, cfg)
    notes = [n for n in _doc(score, cfg).iter("note") if n.find("rest") is None and n.find("staff").text == "1"]
    assert [n.get("color") for n in notes] == ["#0066CC", "#E06C00", None]


def test_spelling_consistent_across_parts_and_no_lyrics(cfg):
    context = simple_context([(4, 4)], key_fifths=-4)
    chords = [{"bar": 1, "tick": 0, "root": "E", "quality": "maj", "bass": None}]
    guitar = _build([_note(0, 12, 56)], context, cfg, chords=chords)
    vocal = _build([_note(0, 12, 68)], context, cfg, instrument="vocals", chords=chords)
    pick = lambda s: next(e["notes"][0] for v in s["measures"][0]["voices"] for e in v["events"] if e["notes"])
    assert (pick(guitar)["step"], pick(guitar)["alter"]) == ("G", 1) == (pick(vocal)["step"], pick(vocal)["alter"])
    assert _doc(vocal, cfg).find(".//lyric") is None


# --- vocals octave -----------------------------------------------------------

def _pitches(score):
    return [n["pitch"] for m in score["measures"] for v in m["voices"] for e in v["events"] for n in e["notes"]]


def test_vocal_octave_rule_shifts_whole_part(cfg):
    context = simple_context([(4, 4)])
    notes = [_note(0, 12, 50), _note(12, 24, 60), _note(24, 36, 72)]
    score = _build(copy.deepcopy(notes), context, cfg, instrument="vocals")
    assert score["octave_shift"] == 12 and _pitches(score) == [62, 72, 84]
    assert [n["pitch"] for n in notes] == [50, 60, 72]


def test_vocal_octave_rule_not_triggered(cfg):
    context = simple_context([(4, 4)])
    notes = [_note(i * 3, i * 3 + 3, 60) for i in range(11)] + [_note(33, 36, 50)]
    score = _build(notes, context, cfg, instrument="vocals")
    assert score["octave_shift"] == 0 and score["report"]["below_range"] == 1 and 50 in _pitches(score)


def test_octave_share_threshold(cfg):
    params = cfg["parts"]["vocals"]
    definition = cfg["instruments"]["violin"]
    assert octave_rule([{"pitch": 50}, *[{"pitch": 60}] * 9], definition, params) == 0
    assert octave_rule([{"pitch": 50}, *[{"pitch": 60}] * 8], definition, params) == 12


def test_part_name_is_violin(cfg):
    score = _build([_note(0, 12, 60)], simple_context([(4, 4)]), cfg, instrument="vocals")
    assert score["part_name"] == "Violin" and score["midi_program"] == 41


# --- piano -------------------------------------------------------------------

def test_hands_split_around_middle_c(cfg):
    notes = [_note(0, 12, 40), _note(0, 12, 76), _note(12, 24, 43), _note(12, 24, 79)]
    right, left = split_hands(notes, cfg["parts"]["piano"]["hands"])
    assert {n["pitch"] for n in right} == {76, 79} and {n["pitch"] for n in left} == {40, 43}


def test_piano_is_one_part_two_staves(cfg):
    score = _build([_note(0, 12, 40), _note(0, 12, 76)], simple_context([(4, 4)]), cfg, instrument="piano")
    root = _doc(score, cfg)
    assert len(root.findall("part")) == 1 and root.find(".//staves").text == "2"
    staffs = {n.find("staff").text for n in root.iter("note") if n.find("rest") is None}
    assert staffs == {"1", "2"}


# --- drums -------------------------------------------------------------------

def test_drums_use_unpitched_notes(cfg):
    kit = {entry["midi"]: entry for entry in cfg["parts"]["drums"]["kit"]}
    notes = [_note(0, 6, 35), _note(0, 6, 42), _note(12, 18, 38), _note(12, 18, 42)]
    for n in notes:
        n["drum"] = kit[n["pitch"]]
    score = _build(notes, simple_context([(4, 4)]), cfg, instrument="drums")
    score["drum_kit"] = cfg["parts"]["drums"]["kit"]
    root = _doc(score, cfg, show_chords=False)
    played = [n for n in root.iter("note") if n.find("rest") is None]
    assert played and all(n.find("unpitched") is not None for n in played)
    assert all(n.find("pitch") is None for n in played)
    _voice_totals_ok(score)


def test_a_drum_hit_is_one_untied_note(cfg):
    kit = {entry["midi"]: entry for entry in cfg["parts"]["drums"]["kit"]}
    notes = [_note(9, 21, 35), _note(45, 60, 38), _note(60, 70, 42)]    # lengths cross a beat and a bar
    for n in notes:
        n["drum"] = kit[n["pitch"]]
    score = _build(notes, simple_context([(4, 4), (4, 4)]), cfg, instrument="drums")
    written = [n for m in score["measures"] for v in m["voices"] for e in v["events"] for n in e["notes"]]
    assert len(written) == len(notes)
    assert not any(n["tie_start"] or n["tie_stop"] for n in written)
    _voice_totals_ok(score)


# --- quantize ----------------------------------------------------------------

def _q_params(cfg, instrument="guitar"):
    return {**cfg["quantize"][instrument], "divisions": DIV}


def _clean(rows):
    return {"instrument": "guitar", "kept": rows, "inferred": []}


def _row(t, d=0.1, pitch=60):
    return {"start_t": t, "end_t": t + d, "pitch": pitch, "amp": 0.8, "confidence": "high"}


def test_quantize_follows_uneven_beats(cfg):
    context = simple_context([(4, 4)], bpm=120)
    # Stretch beat 2 to one second: its halfway point is 1.0s.
    context["beats"][1]["t"], context["beats"][2]["t"], context["beats"][3]["t"] = 0.5, 1.5, 1.75
    out = quantize_notes(_clean([_row(1.0)]), context, _q_params(cfg))
    assert out["notes"][0]["start_tick"] == 18


def test_straight_rhythm_is_not_read_as_triplets(cfg):
    context = simple_context([(4, 4)], bpm=60)
    rows = [_row(k * 0.25 + 0.01, 0.1, 60) for k in range(4)]
    out = quantize_notes(_clean(rows), context, _q_params(cfg))
    assert [n["start_tick"] for n in out["notes"]] == [0, 3, 6, 9] and out["triplet_beats"] == 0


def test_clear_triplets_are_detected(cfg):
    context = simple_context([(4, 4)], bpm=60)
    rows = [_row(k / 3, 0.1, 60) for k in range(3)]
    out = quantize_notes(_clean(rows), context, _q_params(cfg))
    assert [n["start_tick"] for n in out["notes"]] == [0, 4, 8] and out["triplet_beats"] == 1


def test_quantize_respects_six_eight(cfg):
    context = simple_context([(6, 8)], bpm=120)
    out = quantize_notes(_clean([_row(0.0), _row(0.75)]), context, _q_params(cfg))
    assert [n["start_tick"] for n in out["notes"]] == [0, 18]


def test_monophonic_keeps_one_note(cfg):
    context = simple_context([(4, 4)], bpm=120)
    rows = [_row(0.0, 0.5, 40), _row(0.0, 0.5, 52), _row(0.25, 0.5, 43)]
    rows[0]["amp"] = 0.9
    out = quantize_notes(_clean(rows), context, _q_params(cfg, "bass"))
    assert [n["pitch"] for n in out["notes"]] == [40, 43] and out["notes"][0]["abs_end"] == 6


# --- full score --------------------------------------------------------------

def _full(cfg, keep_tab=True, bars=((4, 4), (2, 4))):
    context = simple_context(list(bars))
    chords = [{"bar": 1, "tick": 0, "root": "C", "quality": "maj", "bass": None}]
    parts = [_build([_note(0, 12, 45)], context, cfg, instrument="bass", chords=chords),
             _build([_note(0, 48, 64)], context, cfg, instrument="guitar", chords=chords),
             _build([_note(0, 12, 72)], context, cfg, instrument="vocals", chords=chords)]
    orders = {"vocals": 1, "guitar": 2, "bass": 4}
    xml = full_score(parts, title="t", orders=orders, keep_tab=keep_tab, options=_options(cfg), percussion=set())
    return ET.fromstring(re.sub(r"<!DOCTYPE[^>]*>", "", xml))


def test_each_instrument_is_its_own_part_in_order(cfg):
    root = _full(cfg)
    assert [p.find("part-name").text for p in root.findall("part-list/score-part")] == ["Violin", "Electric Guitar", "Electric Bass"]
    assert len(root.findall("part")) == 3


def test_parts_share_bars_and_times_and_fill_them(cfg):
    root = _full(cfg)
    counts = {len(p.findall("measure")) for p in root.findall("part")}
    assert counts == {2}
    for part in root.findall("part"):
        for measure, ticks in zip(part.findall("measure"), (48, 24)):
            per_voice = {}
            for note in measure.findall("note"):
                if note.find("chord") is None:
                    key = (note.find("staff").text, note.find("voice").text)
                    per_voice[key] = per_voice.get(key, 0) + int(note.find("duration").text)
            assert per_voice and set(per_voice.values()) == {ticks}


def test_silent_part_has_whole_bar_rests(cfg):
    root = _full(cfg)
    last = root.findall("part")[0].findall("measure")[1]
    assert last.find("note/rest").get("measure") == "yes"


def test_chords_and_tempo_only_on_top_part(cfg):
    root = _full(cfg)
    parts = root.findall("part")
    assert parts[0].find(".//harmony") is not None and parts[0].find(".//metronome") is not None
    for part in parts[1:]:
        assert part.find(".//harmony") is None and part.find(".//metronome") is None


def test_no_score_tab_drops_tab_staves(cfg):
    with_tab = _full(cfg)
    without = _full(cfg, keep_tab=False)
    assert with_tab.find("part[@id='P2']//technical") is not None
    assert without.find(".//technical") is None
    assert without.find("part[@id='P2']//staves") is None


def test_misaligned_parts_are_rejected(cfg):
    context = simple_context([(4, 4), (4, 4)])
    a = _build([_note(0, 12, 60)], context, cfg)
    b = copy.deepcopy(a)
    b["measures"][1]["time"] = {"beats": 3, "beat_type": 4}
    b["instrument"] = "bass"
    try:
        check_alignment([a, b])
    except ValueError as error:
        assert "time" in str(error)
    else:
        raise AssertionError("expected a mismatch error")


def test_key_change_written_only_where_it_changes(cfg):
    context = simple_context([(4, 4), (4, 4), (4, 4)])
    context["bars"][2]["key_fifths"] = 2
    root = _doc(_build([_note(0, 12, 60)], context, cfg), cfg)
    measures = root.find("part").findall("measure")
    assert [m.find("attributes/key/fifths").text if m.find("attributes/key") is not None else None for m in measures] == ["-4", None, "2"]
