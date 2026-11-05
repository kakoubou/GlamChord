"""S9: quantized notes to ScoreModel, the format-independent source of parts and the full score (spec 6.8)."""
from __future__ import annotations

from dataclasses import dataclass

from glamchord.notation.fingering import assign_fingering
from glamchord.notation.rhythm import Splitter, value_table
from glamchord.notation.voices import Interval, assign_voices
from glamchord.pitch import spell_note, written_octave


@dataclass
class ScoreContext:
    context: dict
    chords: list[dict]
    divisions: int
    params: dict


def build_chord_timeline(chords: list[dict], bars: list[dict]) -> list[dict]:
    """Each chord with its absolute tick; drives both harmony marks and note spelling."""
    starts: dict[int, int] = {}
    cursor = 0
    for bar in bars:
        starts[bar["number"]] = cursor
        cursor += bar["ticks"]
    rows = [{**chord, "abs_tick": starts[chord["bar"]] + chord["tick"]} for chord in chords]
    return sorted(rows, key=lambda row: row["abs_tick"])


def chord_at(timeline: list[dict], abs_tick: int) -> dict | None:
    current = None
    for row in timeline:
        if row["abs_tick"] > abs_tick:
            break
        current = row
    return current


def bar_key_at(bars: list[dict], abs_tick: int) -> int:
    cursor = 0
    for bar in bars:
        if abs_tick < cursor + bar["ticks"]:
            return bar["key_fifths"]
        cursor += bar["ticks"]
    return bars[-1]["key_fifths"]


def spell_all(notes: list[dict], bars: list[dict], timeline: list[dict], octave_shift: int) -> None:
    """Chord first, then signature. Uses only the shared context and chords, so all parts agree (spec 9.7)."""
    for note in notes:
        written = note["pitch"] + octave_shift
        spelling = spell_note(written, bar_key_at(bars, note["abs_start"]), chord_at(timeline, note["abs_start"]))
        note["written_pitch"] = written
        note["step"], note["alter"], note["octave"] = spelling.step, spelling.alter, written_octave(written, spelling)


def _note_payload(note: dict, *, tie_start: bool, tie_stop: bool) -> dict:
    payload = {"pitch": note["written_pitch"], "step": note["step"], "alter": note["alter"], "octave": note["octave"],
               "tie_start": tie_start, "tie_stop": tie_stop, "confidence": note["confidence"]}
    for key in ("string", "fret", "drum"):
        if key in note:
            payload[key] = note[key]
    return payload


def _measure_voice(intervals: list[Interval], bar: dict, base: int, splits: set[int], splitter: Splitter,
                   table: dict, *, primary: bool, required: bool) -> list[dict]:
    """Lay one voice over one bar: clip intervals, fill gaps with rests, split at values and chord marks."""
    events: list[dict] = []
    cursor = 0
    ticks = bar["ticks"]
    inside = sorted((i for i in intervals if i.start < base + ticks and i.end > base), key=lambda i: i.start)
    if not inside:
        if not required:
            return []
        if not splits - {0} and not bar["implicit"]:
            return [_rest_event(0, ticks, table, whole_bar=True, hidden=not primary)]
        return _fill_rest(0, ticks, splits, splitter, table, hidden=not primary)
    for interval in inside:
        begin = max(interval.start - base, cursor)
        finish = min(interval.end - base, ticks)
        if finish <= begin:
            continue
        if begin > cursor:
            events += _fill_rest(cursor, begin, splits, splitter, table, hidden=not primary)
        marks = sorted({begin, finish, *(s for s in splits if begin < s < finish)})
        for a, b in zip(marks, marks[1:]):
            pieces = splitter.split(a, b - a, is_rest=False)
            for start, length in pieces:
                value = table[length]
                head = start == max(interval.start - base, 0) and interval.start >= base
                tail = start + length == finish and interval.end <= base + ticks
                events.append({"tick": start, "duration": length, "type": value.type, "dots": value.dots,
                               "tuplet": value.tuplet, "rest": False,
                               "notes": [_note_payload(note, tie_start=not tail, tie_stop=not head) for note in
                                         sorted(interval.notes, key=lambda n: n["written_pitch"])]})
        cursor = finish
    if cursor < ticks:
        events += _fill_rest(cursor, ticks, splits, splitter, table, hidden=not primary)
    return events


def _fill_rest(begin: int, finish: int, splits: set[int], splitter: Splitter, table: dict, *, hidden: bool) -> list[dict]:
    marks = sorted({begin, finish, *(s for s in splits if begin < s < finish)})
    events = []
    for a, b in zip(marks, marks[1:]):
        for start, length in splitter.split(a, b - a, is_rest=True):
            events.append(_rest_event(start, length, table, whole_bar=False, hidden=hidden))
    return events


def _rest_event(start: int, length: int, table: dict, *, whole_bar: bool, hidden: bool) -> dict:
    if whole_bar:
        return {"tick": start, "duration": length, "type": None, "dots": 0, "tuplet": False, "rest": True,
                "whole_bar": True, "hidden": hidden, "notes": []}
    value = table[length]
    return {"tick": start, "duration": length, "type": value.type, "dots": value.dots, "tuplet": value.tuplet,
            "rest": True, "whole_bar": False, "hidden": hidden, "notes": []}


def _mark_tuplet_groups(events: list[dict], beats: list[int], ticks: int) -> None:
    """A beat holding any triplet value is a triplet group. Mark its first and last events for brackets."""
    edges = [0, *beats, ticks]
    for a, b in zip(edges, edges[1:]):
        group = [e for e in events if a <= e["tick"] < b and e["tuplet"]]
        for event in group:
            event["tuplet_start"] = event is group[0]
            event["tuplet_stop"] = event is group[-1]


def _check_voice(events: list[dict], bar: dict, instrument: str) -> None:
    total = sum(event["duration"] for event in events)
    if total != bar["ticks"]:
        raise ValueError(f"{instrument} bar {bar['number']}: voice fills {total} ticks, the bar has {bar['ticks']}")


def apply_score(quantized_notes: list[dict], *, instrument: str, definition: dict, part_params: dict,
                shared: ScoreContext, repeat_groups: list[dict], tuning: list[int] | None) -> dict:
    """Build the ScoreModel for one instrument."""
    context = shared.context
    bars = context["bars"]
    params = shared.params
    timeline = build_chord_timeline(shared.chords, bars)
    notes = [dict(n) for n in quantized_notes]
    octave_shift = octave_rule(notes, definition, part_params) if part_params["octave_rule"] else 0
    report: dict = {"octave_shift": octave_shift, "below_range": 0, "above_range": 0, "unplayable": []}
    low, high = definition["range"]
    report["below_range"] = sum(1 for n in notes if n["pitch"] + octave_shift < low)
    report["above_range"] = sum(1 for n in notes if n["pitch"] + octave_shift > high)
    if tuning is not None:
        assign_fingering(notes, tuning, repeat_groups, params["fingering"])
        report["unplayable"] = [{"bar": n["bar"], "tick": n["start_tick"], "pitch": n["pitch"]}
                                for n in notes if n["string"] is None]
    spell_all(notes, bars, timeline, octave_shift)
    table = value_table(shared.divisions)
    voices = _staff_layout(notes, part_params, params, table)

    measures = []
    cursor = 0
    tempos = {mark["bar"]: mark["bpm"] for mark in context["tempo_marks"]}
    for bar in bars:
        splitter = Splitter(bar["time"], bar["ticks"], shared.divisions, params["rhythm"])
        bar_chords = [c for c in timeline if c["bar"] == bar["number"]] if part_params["show_chords"] else []
        splits = {c["tick"] for c in bar_chords}
        rows = []
        for spec in voices:
            primary = spec["primary"]
            events = _measure_voice(spec["intervals"], bar, cursor, splits if primary else set(), splitter, table,
                                    primary=primary, required=spec["required"])
            if not events:
                continue
            _check_voice(events, bar, instrument)
            _mark_tuplet_groups(events, [*splitter.beats], bar["ticks"])
            rows.append({"staff": spec["staff"], "voice": spec["voice"], "events": events})
        measures.append({"number": bar["number"], "implicit": bar["implicit"], "time": bar["time"], "ticks": bar["ticks"],
                         "key_fifths": bar["key_fifths"],
                         "tempo_bpm": tempos[bar["number"]] if bar["number"] in tempos else None,
                         "chords": [{"tick": c["tick"], "root": c["root"], "quality": c["quality"], "bass": c["bass"]}
                                    for c in bar_chords],
                         "voices": rows})
        cursor += bar["ticks"]
    return {"instrument": instrument, "part_name": definition["part_name"], "midi_program": definition["midi_program"],
            "midi_channel": part_params["midi_channel"], "octave_shift": octave_shift,
            "staves": _staff_defs(definition, tuning), "measures": measures, "report": report}


def octave_rule(notes: list[dict], definition: dict, part_params: dict) -> int:
    """Below-range share over the threshold shifts the whole part up one octave, at most once (spec 10.4)."""
    if not notes:
        return 0
    low = definition["range"][0]
    below = sum(1 for n in notes if n["pitch"] < low)
    return part_params["octave_shift"] if below / len(notes) > part_params["octave_below_share"] else 0


def _staff_defs(definition: dict, tuning: list[int] | None) -> list[dict]:
    staves = []
    for number, staff in enumerate(definition["staves"], start=1):
        row = {"number": number, "kind": staff["kind"]}
        if staff["kind"] == "tab":
            row["tuning"] = tuning
        staves.append(row)
    return staves


def _staff_layout(notes: list[dict], part_params: dict, params: dict, table: dict) -> list[dict]:
    """Decide which voices exist on which staves for this part's layout."""
    layout = part_params["layout"]
    rules = params["voices"]
    if layout == "grand":
        from glamchord.parts.piano import split_hands
        right, left = split_hands(notes, part_params["hands"])
        specs = []
        for staff, base, group in ((1, 1, right), (rules["grand_lower_staff"], rules["grand_lower_voice"], left)):
            upper, lower = assign_voices(group, rules)
            specs.append({"staff": staff, "voice": base, "intervals": upper, "primary": True, "required": True})
            specs.append({"staff": staff, "voice": base + 1, "intervals": lower, "primary": False, "required": False})
        return specs
    if layout == "percussion":
        upper, lower = _split_drums(notes, rules["drum_hit_grid_ticks"], table)
        return [{"staff": 1, "voice": 1, "intervals": upper, "primary": True, "required": True},
                {"staff": 1, "voice": rules["second_voice"], "intervals": lower, "primary": False, "required": False}]
    if layout == "mono":
        upper, lower = assign_voices(notes, {**rules, "sustain_voice_min_ticks": params["voices"]["never_ticks"]})
        upper = sorted([*upper, *lower], key=lambda i: i.start)
        return [{"staff": 1, "voice": 1, "intervals": upper, "primary": True, "required": True}]
    upper, lower = assign_voices(notes, rules)
    specs = [{"staff": 1, "voice": 1, "intervals": upper, "primary": True, "required": True},
             {"staff": 1, "voice": rules["second_voice"], "intervals": lower, "primary": False, "required": False}]
    if layout == "tab":
        tab = rules["tab_voice"]
        specs += [{"staff": rules["tab_staff"], "voice": tab, "intervals": _playable(upper), "primary": False, "required": True},
                  {"staff": rules["tab_staff"], "voice": tab + 1, "intervals": _playable(lower), "primary": False, "required": False}]
    return specs


def _playable(intervals: list[Interval]) -> list[Interval]:
    """TAB shows only notes that received a string and fret."""
    result = []
    for interval in intervals:
        placed = [n for n in interval.notes if n["string"] is not None]
        if placed:
            result.append(Interval(interval.start, interval.end, placed))
    return result


def _split_drums(notes: list[dict], hit_grid: int, table: dict) -> tuple[list[Interval], list[Interval]]:
    """Cymbals up, drums down. A hit is one attack: it ends by the next hit or grid line and has a single
    written value, so it never needs a tie."""
    plain = [length for length, value in table.items() if not value.tuplet]
    up: dict[int, list[dict]] = {}
    down: dict[int, list[dict]] = {}
    for note in notes:
        (up if note["drum"]["voice"] == 1 else down).setdefault(note["abs_start"], []).append(note)
    def build(hits: dict[int, list[dict]]) -> list[Interval]:
        starts = sorted(hits)
        rows = []
        for i, start in enumerate(starts):
            end = starts[i + 1] if i + 1 < len(starts) else max(n["abs_end"] for n in hits[start])
            end = min(end, max(n["abs_end"] for n in hits[start]), (start // hit_grid + 1) * hit_grid)
            rows.append(Interval(start, start + max(v for v in plain if v <= end - start), hits[start]))
        return rows
    return build(up), build(down)


