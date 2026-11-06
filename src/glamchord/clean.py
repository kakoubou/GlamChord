"""S7: remove false notes, find repetition, and assign confidence (spec 9.2-9.5). Reads only this stem's data."""
from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass, field

import numpy as np

from glamchord.constants import TIME_DECIMALS
from glamchord.timemap import TimeMap


def round_time(t: float) -> float:
    return round(float(t), TIME_DECIMALS)


def local_grid_seconds(t: float, timemap: TimeMap, grid_ticks: int) -> float:
    """Seconds spanned by one grid step at time t. Follows the local tempo, so rules do not depend on the song."""
    tick = timemap.to_abs_tick(t)
    return timemap.to_time(tick + grid_ticks) - timemap.to_time(tick) if tick + grid_ticks < timemap.total_ticks else (
        timemap.to_time(tick) - timemap.to_time(tick - grid_ticks))


def systematic_offset(notes: list[dict], timemap: TimeMap, grid_ticks: int) -> float:
    """Median signed distance from note onsets to the nearest grid line, in seconds (spec 9.2)."""
    if not notes:
        return 0.0
    deviations = []
    for note in notes:
        tick = timemap.to_abs_tick(note["start_t"])
        nearest = round(tick / grid_ticks) * grid_ticks
        deviations.append(note["start_t"] - timemap.to_time(nearest))
    return float(np.median(deviations))


def filter_range(notes: list[dict], low: int, high: int) -> tuple[list[dict], list[dict]]:
    kept, dropped = [], []
    for note in notes:
        if low <= note["pitch"] <= high:
            kept.append(note)
        else:
            dropped.append({**note, "reason": f"range:{low}-{high}"})
    return kept, dropped


def filter_short(notes: list[dict], min_seconds: float) -> tuple[list[dict], list[dict]]:
    kept, dropped = [], []
    for note in notes:
        if note["end_t"] - note["start_t"] >= min_seconds:
            kept.append(note)
        else:
            dropped.append({**note, "reason": f"short:<{min_seconds}s"})
    return kept, dropped


def merge_fragments(notes: list[dict], timemap: TimeMap, grid_ticks: int, new_onset_amp: float) -> tuple[list[dict], list[dict]]:
    """Join same-pitch fragments separated by under one grid, unless the later one has a clear attack."""
    by_pitch: dict[int, list[dict]] = defaultdict(list)
    for note in sorted(notes, key=lambda n: n["start_t"]):
        by_pitch[note["pitch"]].append(dict(note))
    kept, dropped = [], []
    for fragments in by_pitch.values():
        current = fragments[0]
        for note in fragments[1:]:
            gap = note["start_t"] - current["end_t"]
            if gap < local_grid_seconds(current["end_t"], timemap, grid_ticks) and note["amp"] < new_onset_amp:
                dropped.append({**note, "reason": f"merged:into note at {current['start_t']:.3f}"})
                current["end_t"] = max(current["end_t"], note["end_t"])
            else:
                kept.append(current)
                current = note
        kept.append(current)
    return sorted(kept, key=lambda n: (n["start_t"], n["pitch"])), dropped


def filter_ghosts(notes: list[dict], timemap: TimeMap, grid_ticks: int, params: dict) -> tuple[list[dict], list[dict]]:
    """Overtones reported as notes: weak, close to a stronger lower note, at a harmonic interval (spec 9.3)."""
    intervals = set(params["ghost_intervals"])
    kept, dropped = [], []
    for note in notes:
        ghost_of = None
        if note["amp"] <= params["ghost_max_amp"]:
            window = local_grid_seconds(note["start_t"], timemap, grid_ticks)
            for other in notes:
                if (abs(other["start_t"] - note["start_t"]) <= window and other["amp"] >= params["ghost_lower_min_amp"]
                        and note["pitch"] - other["pitch"] in intervals):
                    ghost_of = other
                    break
        if ghost_of is None:
            kept.append(note)
        else:
            dropped.append({**note, "reason": f"ghost:+{note['pitch'] - ghost_of['pitch']} of {ghost_of['pitch']}"})
    return kept, dropped


def filter_redetections(notes: list[dict], timemap: TimeMap, params: dict) -> tuple[list[dict], list[dict]]:
    """The tail of a ringing note reported again when the next note starts: weaker, same pitch, soon after."""
    window_ticks = params["redetect_window_ticks"]
    kept, dropped = [], []
    ordered = sorted(notes, key=lambda n: n["start_t"])
    recent: dict[int, dict] = {}
    for note in ordered:
        before = recent[note["pitch"]] if note["pitch"] in recent else None
        tick = timemap.to_abs_tick(note["start_t"])
        struck_again = (before is not None and tick - timemap.to_abs_tick(before["start_t"]) <= window_ticks
                        and note["amp"] <= params["redetect_max_amp"]
                        and note["amp"] <= before["amp"] * params["redetect_amp_ratio"])
        if struck_again:
            dropped.append({**note, "reason": f"redetected:tail of note at {before['start_t']:.3f}"})
            continue
        kept.append(note)
        recent[note["pitch"]] = note
    return kept, dropped


@dataclass
class RepeatGroup:
    bars: list[int]                 # bar list indices
    ticks: int
    template: list[tuple[int, int]] = field(default_factory=list)  # (tick, pitch)


def bar_note_sets(notes: list[dict], timemap: TimeMap, grid_ticks: int) -> dict[int, set[tuple[int, int]]]:
    sets: dict[int, set[tuple[int, int]]] = defaultdict(set)
    for note in notes:
        abs_tick = round(timemap.to_abs_tick(note["start_t"]) / grid_ticks) * grid_ticks
        if 0 <= abs_tick < timemap.total_ticks:
            index, tick = timemap.locate(abs_tick)
            sets[index].add((tick, note["pitch"]))
    return sets


def similarity(a: set, b: set) -> float:
    """Share of positions and pitches in common, over the larger bar."""
    if not a or not b:
        return 0.0
    return len(a & b) / max(len(a), len(b))


def find_repeat_groups(sets: dict[int, set], bars: list[dict], params: dict) -> list[RepeatGroup]:
    """Cluster bars of equal length with a shared note set. Any number of groups may appear; none is special."""
    groups: list[list[int]] = []
    for index in sorted(sets):
        if bars[index]["implicit"]:
            continue
        for group in groups:
            if bars[group[0]]["ticks"] == bars[index]["ticks"] and max(
                    similarity(sets[index], sets[member]) for member in group) >= params["repeat_similarity"]:
                group.append(index)
                break
        else:
            groups.append([index])
    result = []
    for members in groups:
        if len(members) < params["repeat_min_bars"]:
            continue
        template = _vote_template(members, sets, params)
        result.append(RepeatGroup(bars=members, ticks=bars[members[0]]["ticks"], template=template))
    _admit_noisy_bars(result, sets, bars, params)
    return result


def _vote_template(members: list[int], sets: dict[int, set], params: dict) -> list[tuple[int, int]]:
    votes = Counter(item for member in members for item in sets[member])
    needed = params["template_vote_share"] * len(members)
    return sorted(item for item, count in votes.items() if count >= needed)


def _admit_noisy_bars(groups: list[RepeatGroup], sets: dict[int, set], bars: list[dict], params: dict) -> None:
    """A bar that plays most of a template belongs to it, even if extra detections lowered its similarity."""
    placed = {bar for group in groups for bar in group.bars}
    for index in sorted(sets):
        if index in placed or bars[index]["implicit"]:
            continue
        fits = [(len(sets[index] & set(g.template)) / len(g.template), pos) for pos, g in enumerate(groups)
                if g.ticks == bars[index]["ticks"] and g.template]
        if fits and max(fits)[0] >= params["template_coverage"]:
            groups[max(fits)[1]].bars.append(index)
            placed.add(index)
    for group in groups:
        group.bars.sort()


class ActivationEvidence:
    """Model activations from the transcription tool; used only to confirm a template position."""

    def __init__(self, note_matrix: np.ndarray, frames_per_second: float, lowest_midi: int):
        self.matrix = note_matrix
        self.rate = frames_per_second
        self.lowest = lowest_midi

    def at(self, t: float, pitch: int, window: float) -> float:
        column = pitch - self.lowest
        if column < 0 or column >= self.matrix.shape[1]:
            return 0.0
        first = max(0, int((t - window) * self.rate))
        last = min(self.matrix.shape[0], int((t + window) * self.rate) + 1)
        return float(self.matrix[first:last, column].max(initial=0.0))


def apply_templates(kept: list[dict], groups: list[RepeatGroup], timemap: TimeMap, bars: list[dict], evidence,
                    params: dict) -> tuple[list[dict], list[dict], list[dict], list[dict]]:
    """Grade notes against repeat templates and add only those the evidence supports (spec 9.4, 9.5)."""
    grid = params["grid_ticks"]
    bar_to_group = {bar: group for group in groups for bar in group.bars}
    missing: list[dict] = []
    inferred: list[dict] = []
    final: list[dict] = []
    dropped: list[dict] = []
    present: dict[int, set[tuple[int, int]]] = bar_note_sets(kept, timemap, grid)
    for note in kept:
        abs_tick = round(timemap.to_abs_tick(note["start_t"]) / grid) * grid
        group = None
        position = None
        if 0 <= abs_tick < timemap.total_ticks:
            index, tick = timemap.locate(abs_tick)
            group = bar_to_group[index] if index in bar_to_group else None
            position = (tick, note["pitch"])
        fits = group is not None and position in set(group.template)
        strong = note["amp"] >= params["high_amp"]
        if fits:
            final.append({**note, "confidence": "high", "reasons": [f"repeated:{len(group.bars)} bars"]})
        elif note["amp"] < params["drop_amp"]:
            dropped.append({**note, "reason": f"weak:{note['amp']:.2f} outside any template"})
        elif strong and group is None:
            final.append({**note, "confidence": "high", "reasons": ["strong"]})
        else:
            reason = "outside template" if group is not None else "no repeat group"
            if params["keep_low_confidence"]:
                final.append({**note, "confidence": "low", "reasons": [reason]})
            else:
                dropped.append({**note, "reason": f"low:{reason}"})
    window_ticks = grid
    for group in groups:
        for index in group.bars:
            base = timemap.bar_tick_starts[index]
            for tick, pitch in group.template:
                if (tick, pitch) in present[index]:
                    continue
                start = timemap.to_time(base + tick)
                window = abs(timemap.to_time(base + tick + window_ticks) - start) if base + tick + window_ticks <= timemap.total_ticks else 0.0
                strength = evidence.at(start, pitch, window) if evidence is not None else 0.0
                if strength >= params["evidence_threshold"]:
                    end = timemap.to_time(min(base + tick + params["inferred_length_ticks"], timemap.total_ticks))
                    inferred.append({"start_t": round_time(start), "end_t": round_time(end), "pitch": pitch,
                                     "amp": round(strength, params["round_digits"]), "confidence": "inferred",
                                     "reasons": [f"template, activation {strength:.2f}"]})
                else:
                    missing.append({"bar": bars[index]["number"], "tick": tick, "pitch": pitch,
                                    "reason": f"template only, activation {strength:.2f}; not added"})
    return final, inferred, missing, dropped


def clean_notes(raw: dict, context: dict, params: dict, instrument_range: list[int], evidence) -> dict:
    """Run the whole S7 sequence. Pure: everything comes from its arguments."""
    timemap = TimeMap(context)
    grid = params["grid_ticks"]
    notes = [dict(n) for n in raw["notes"]]
    stats: Counter = Counter(raw=len(notes))
    dropped: list[dict] = []

    offset = systematic_offset(notes, timemap, grid) if params["correct_offset"] else 0.0
    for note in notes:
        note["start_t"] = round_time(note["start_t"] - offset)
        note["end_t"] = round_time(note["end_t"] - offset)

    low, high = instrument_range
    notes, gone = filter_range(notes, low, high)
    stats["range"] += len(gone)
    dropped += gone
    notes, gone = filter_short(notes, params["min_note_seconds"])
    stats["short"] += len(gone)
    dropped += gone
    if params["merge_fragments"]:
        notes, gone = merge_fragments(notes, timemap, grid, params["new_onset_amp"])
        stats["merged"] += len(gone)
        dropped += gone
    if params["harmonic_filter"]:
        notes, gone = filter_ghosts(notes, timemap, grid, params)
        stats["ghost"] += len(gone)
        dropped += gone

    if params["redetect_filter"]:
        notes, gone = filter_redetections(notes, timemap, params)
        stats["redetected"] += len(gone)
        dropped += gone

    if params["repeat_detection"]:
        sets = bar_note_sets(notes, timemap, grid)
        groups = find_repeat_groups(sets, context["bars"], params)
    else:
        groups = []
    final, inferred, missing, gone = apply_templates(notes, groups, timemap, context["bars"], evidence, params)
    stats["low"] += sum(1 for note in gone if note["reason"].startswith("low:"))
    stats["weak"] += sum(1 for note in gone if note["reason"].startswith("weak:"))
    dropped += gone
    stats["inferred"] = len(inferred)
    stats["kept"] = len(final)
    stats["template_missing"] = len(missing)
    return {
        "instrument": raw["instrument"],
        "offset_seconds": round(offset, TIME_DECIMALS),
        "kept": sorted(final, key=lambda n: (n["start_t"], n["pitch"])),
        "dropped": dropped,
        "inferred": sorted(inferred, key=lambda n: (n["start_t"], n["pitch"])),
        "template_missing": missing,
        "repeat_groups": [{"bars": [context["bars"][i]["number"] for i in g.bars], "ticks": g.ticks,
                           "template": [list(item) for item in g.template]} for g in groups],
        "stats": dict(stats),
    }


