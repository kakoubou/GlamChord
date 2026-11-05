"""Global string and fret assignment with Viterbi (spec 10.1). Applies to any fretted instrument."""
from __future__ import annotations

import itertools
from dataclasses import dataclass


@dataclass(frozen=True)
class Candidate:
    placement: tuple[tuple[int, int], ...]  # one (string index into tuning, fret) per pitch
    position: int | None                    # lowest fretted position; None when all strings are open
    span: int


def enumerate_candidates(pitches: list[int], tuning: list[int], params: dict,
                         pinned: dict[int, tuple[int, int]]) -> list[Candidate]:
    """All placements on distinct strings; relax the span limit before giving up."""
    options = []
    for pitch in pitches:
        if pitch in pinned:
            options.append([pinned[pitch]])
            continue
        choices = [(s, pitch - open_pitch) for s, open_pitch in enumerate(tuning)
                   if 0 <= pitch - open_pitch <= params["max_fret"]]
        options.append(choices)
    if not all(options):
        return []
    within, beyond = [], []
    for combo in itertools.product(*options):
        strings = [s for s, _ in combo]
        if len(set(strings)) != len(strings):
            continue
        fretted = [f for _, f in combo if f > 0]
        span = max(fretted) - min(fretted) if fretted else 0
        position = min(fretted) if fretted else None
        candidate = Candidate(tuple(combo), position, span)
        (within if span <= params["max_span"] else beyond).append(candidate)
    return within or beyond


def _state_cost(candidate: Candidate, params: dict) -> float:
    position = candidate.position if candidate.position is not None else 0.0
    return params["span_cost"] * candidate.span + params["high_position_cost"] * position


def _transition_cost(previous: float | None, candidate: Candidate, params: dict) -> float:
    """The hand covers several frets without moving, so only a jump beyond that reach costs anything."""
    if previous is None or candidate.position is None:
        return 0.0   # open strings do not move the hand
    return params["shift_cost"] * max(0.0, abs(candidate.position - previous) - params["hand_reach"])


def viterbi(groups: list[list[int]], tuning: list[int], params: dict, pinned_by_group: list[dict]) -> list[Candidate | None]:
    """Pick one placement per onset group. A group with no placement yields None."""
    layers = [enumerate_candidates(pitches, tuning, params, pinned)[:params["max_candidates"]]
              for pitches, pinned in zip(groups, pinned_by_group)]
    # Each entry: (cost, hand position after this group, backpointer into the previous layer).
    table: list[list[tuple[float, float | None, int | None]]] = []
    for depth, layer in enumerate(layers):
        previous_row = next((row for row in reversed(table) if row), None)
        row = []
        for candidate in layer:
            base = _state_cost(candidate, params)
            if previous_row is None:
                row.append((base, candidate.position, None))
                continue
            best_cost, best_hand, best_back = None, None, None
            for back, (cost, hand, _) in enumerate(previous_row):
                total = cost + base + _transition_cost(hand, candidate, params)
                if best_cost is None or total < best_cost:
                    best_cost, best_back = total, back
                    best_hand = candidate.position if candidate.position is not None else hand
            row.append((best_cost, best_hand, best_back))
        table.append(row)
    picked: list[Candidate | None] = [None] * len(layers)
    index = None
    for depth in range(len(layers) - 1, -1, -1):
        if not table[depth]:
            continue
        if index is None:
            index = min(range(len(table[depth])), key=lambda i: table[depth][i][0])
        picked[depth] = layers[depth][index]
        _, _, index = table[depth][index]
    return picked


def assign_fingering(notes: list[dict], tuning: list[int], repeat_groups: list[dict], params: dict) -> list[dict]:
    """Annotate notes with `string` (MusicXML number; 1 is the highest) and `fret`; cut same-string overlaps.

    Bars in one repeat group share the template's placement, so a phrase never changes fingering.
    Notes with no placement stay in the score with string and fret None and are listed by the caller.
    """
    template_pins = _template_pins(repeat_groups, tuning, params)
    groups: dict[int, list[dict]] = {}
    for note in notes:
        groups.setdefault(note["abs_start"], []).append(note)
    ticks = sorted(groups)
    pitch_groups = [sorted({n["pitch"] for n in groups[t]}) for t in ticks]
    pinned_by_group = []
    for t, pitches in zip(ticks, pitch_groups):
        pins = {}
        for note in groups[t]:
            key = (note["bar"], note["start_tick"], note["pitch"])
            if key in template_pins:
                pins[note["pitch"]] = template_pins[key]
        # Pins that clash on one string fall back to a free choice for this onset.
        strings = [s for s, _ in pins.values()]
        pinned_by_group.append(pins if len(set(strings)) == len(strings) else {})
    limit = len(tuning)
    capped = [pitches[-limit:] for pitches in pitch_groups]
    chosen = viterbi(capped, tuning, params, pinned_by_group)
    count = len(tuning)
    for t, pitches, candidate in zip(ticks, capped, chosen):
        placed = dict(zip(pitches, candidate.placement)) if candidate is not None else {}
        for note in groups[t]:
            if note["pitch"] in placed:
                string_index, fret = placed[note["pitch"]]
                note["string"], note["fret"] = count - string_index, fret
            else:
                note["string"], note["fret"] = None, None
    _cut_same_string(notes)
    return notes


def _template_pins(repeat_groups: list[dict], tuning: list[int], params: dict) -> dict[tuple[int, int, int], tuple[int, int]]:
    """Fingering for each repeat template, solved once, then applied to every bar of the group."""
    pins: dict[tuple[int, int, int], tuple[int, int]] = {}
    for group in repeat_groups:
        by_tick: dict[int, list[int]] = {}
        for tick, pitch in group["template"]:
            by_tick.setdefault(tick, []).append(pitch)
        ticks = sorted(by_tick)
        pitch_lists = [sorted(by_tick[t])[-len(tuning):] for t in ticks]
        chosen = viterbi(pitch_lists, tuning, params, [{} for _ in ticks])
        for t, pitches, candidate in zip(ticks, pitch_lists, chosen):
            if candidate is None:
                continue
            for pitch, placement in zip(pitches, candidate.placement):
                for bar in group["bars"]:
                    pins[(bar, t, pitch)] = placement
    return pins


def _cut_same_string(notes: list[dict]) -> None:
    """A string sounds one note at a time: a new onset ends whatever that string was holding."""
    last: dict[int, dict] = {}
    for note in sorted(notes, key=lambda n: n["abs_start"]):
        string = note["string"]
        if string is None:
            continue
        if string in last and last[string]["abs_end"] > note["abs_start"]:
            last[string]["abs_end"] = note["abs_start"]
        last[string] = note
