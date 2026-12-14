"""Chord review by the user's rules, bar by bar, after the bass refinement (S10b).

Rules (2026-11-30): the bass decides the root and where a chord changes; only triads and seventh chords;
every bar carries a chord, repeats included; one chord per bar unless the bass root clearly changes
mid-bar; inversions are written. The recognised chords (BTC, refined) only add a prior.

The bass line of a bar comes from the first part in `bass_parts` that plays there: its onsets within a
fifth above its lowest onset in the bar (higher ones are fills or broken chords). Chord quality comes from
the pitch classes all parts sound in the segment, melody parts weighted less. Never changes a note.
"""
from __future__ import annotations

from collections import defaultdict
from typing import NamedTuple

from glamchord.constants import (CHORD_QUALITIES, CHORD_TONE_ROLE_OTHER, CHORD_TONE_ROLES, MAJOR_SCALE,
                                 SEMITONES_PER_OCTAVE, SEVENTH_INDEX, TIME_DECIMALS, TRIAD_SIZE, TWO)
from glamchord.pitch import chord_tone_spellings, fifths_to_pitch_class, pitch_class_of, spell_root


class Row(NamedTuple):
    """A note inside one bar, in ticks from the bar start; `onset` is False for a note sounding in from before."""
    start: int
    end: int
    pitch: int
    onset: bool


def _bar_starts(bars: list[dict]) -> dict[int, int]:
    starts, cursor = {}, 0
    for bar in bars:
        starts[bar["number"]] = cursor
        cursor += bar["ticks"]
    return starts


def _notes_by_bar(notes: list[dict], bars: list[dict], starts: dict[int, int]) -> dict[int, list[Row]]:
    """Per bar: (start, end, pitch, onset) in ticks from the bar start; a note sounding into a bar counts there too."""
    rows: dict[int, list[Row]] = defaultdict(list)
    for bar in bars:
        lo, hi = starts[bar["number"]], starts[bar["number"]] + bar["ticks"]
        for note in notes:
            if note["abs_start"] < hi and note["abs_end"] > lo:
                rows[bar["number"]].append(Row(note["abs_start"] - lo, note["abs_end"] - lo, note["pitch"], note["abs_start"] >= lo))
    return rows


def _bass_rows(rows: list[Row], params: dict) -> list[Row]:
    onsets = [r.pitch for r in rows if r.onset]
    if not onsets:
        return []
    floor = min(onsets)
    return [r for r in rows if r.pitch < floor + params["bass_range"]]


def _half_bass(rows: list[Row], lo: int, hi: int, params: dict) -> list[Row]:
    """The bass line of [lo, hi) alone: notes sounding there within `bass_range` of the lowest onset there."""
    onsets = [r.pitch for r in rows if r.onset and lo <= r.start < hi]
    if not onsets:
        return []
    floor = min(onsets)
    return [r for r in rows if r.start < hi and r.end > lo and r.pitch < floor + params["bass_range"]]


def _bass_weights(bass: list[Row], lo: int, hi: int, beat: int, params: dict) -> dict[int, float]:
    weights: dict[int, float] = defaultdict(float)
    for start in range(lo, hi, beat):
        onsets = [r for r in bass if r.onset and start <= r.start < start + beat]
        if onsets:
            first = start == lo
            weights[min(r.pitch for r in onsets) % SEMITONES_PER_OCTAVE] += (
                params["onset_weight_first"] if first else params["onset_weight_other"])
        for r in bass:
            overlap = min(r.end, start + beat) - max(r.start, start)
            if overlap > 0:
                weights[r.pitch % SEMITONES_PER_OCTAVE] += params["sustain_weight"] * overlap / beat
    return weights


def _pitch_weights(harmony: list[Row], melody: list[Row], lo: int, hi: int, params: dict) -> dict[int, float]:
    weights: dict[int, float] = defaultdict(float)
    for rows, factor in ((harmony, 1.0), (melody, params["melody_weight"])):
        for r in rows:
            overlap = min(r.end, hi) - max(r.start, lo)
            if overlap > 0:
                weights[r.pitch % SEMITONES_PER_OCTAVE] += factor * overlap
    return weights


def _top(weights: dict[int, float]) -> int | None:
    return max(weights, key=weights.get) if weights else None


def _share(weights: dict[int, float], pc: int) -> float:
    total = sum(weights.values())
    return weights[pc] / total if total > 0 else 0.0


def _reduce(quality: str, params: dict) -> str | None:
    if quality in params["qualities"]:
        return quality
    return params["reduce"][quality] if quality in params["reduce"] else None


def _recognised(chords: list[dict], bar: int, lo: int, hi: int, params: dict) -> dict[tuple[int, str], float]:
    """Share of [lo, hi) each recognised (root, reduced quality) covers, from the chords sounding in the bar."""
    covered: dict[tuple[int, str], float] = defaultdict(float)
    for chord in chords:
        if bar not in chord["_start"]:
            continue
        start, end = chord["_start"][bar], chord["_end"][bar]
        overlap = min(end, hi) - max(start, lo)
        quality = _reduce(chord["quality"], params)
        if overlap > 0 and quality is not None:
            covered[(pitch_class_of(chord["root"]), quality)] += overlap / (hi - lo)
    return covered


def _score_chords(weights: dict[int, float], bass: int | None, scale: set[int], prior: dict, params: dict) -> list[Row]:
    """(score, root, quality) for every candidate, best first."""
    total = sum(weights.values()) or 1.0
    scored = []
    for root in range(SEMITONES_PER_OCTAVE):
        for quality in params["qualities"]:
            intervals = CHORD_QUALITIES[quality]["intervals"]
            tones = [(root + i) % SEMITONES_PER_OCTAVE for i in intervals]
            if len(tones) > TRIAD_SIZE and weights[tones[SEVENTH_INDEX]] < params["seventh_min_share"] * total:
                continue
            score = sum(weights[t] for t in tones)
            score -= params["outside_penalty"] * sum(v for pc, v in weights.items() if pc not in tones)
            score -= sum(params["missing_tone_penalty"] * total for t in tones if weights[t] < params["missing_tone_share"] * total)
            score -= sum(params["out_of_key_penalty"] * total for t in tones if t not in scale)
            score -= params["extra_tone_penalty"] * total * (len(tones) - TRIAD_SIZE)
            if quality in params["quality_penalty"]:
                score -= params["quality_penalty"][quality] * total
            if bass is not None:
                if bass in tones:
                    index = tones.index(bass)
                    role = CHORD_TONE_ROLES[index] if index < len(CHORD_TONE_ROLES) else CHORD_TONE_ROLE_OTHER
                    score += params["bass_bonus"][role] * total
                else:
                    score -= params["bass_missing_penalty"] * total
            if (root, quality) in prior:
                score += params["recognised_bonus"] * total * prior[(root, quality)]
            scored.append((score, root, quality))
    return sorted(scored, key=lambda row: -row[0])


def _scale(key_fifths: int, params: dict) -> set[int]:
    tonic = fifths_to_pitch_class(key_fifths)
    return {(tonic + step) % SEMITONES_PER_OCTAVE for step in (*MAJOR_SCALE, *params["borrowed_tones"])}


def _locate(chords: list[dict], bars: list[dict], starts: dict[int, int]) -> None:
    """Give each recognised chord its start and end tick inside every bar it covers."""
    timeline = sorted(chords, key=lambda c: starts[c["bar"]] + c["tick"])
    total = sum(bar["ticks"] for bar in bars)
    for index, chord in enumerate(timeline):
        a = starts[chord["bar"]] + chord["tick"]
        b = starts[timeline[index + 1]["bar"]] + timeline[index + 1]["tick"] if index + 1 < len(timeline) else total
        chord["_start"], chord["_end"] = {}, {}
        for bar in bars:
            lo, hi = starts[bar["number"]], starts[bar["number"]] + bar["ticks"]
            if a < hi and b > lo:
                chord["_start"][bar["number"]] = max(a, lo) - lo
                chord["_end"][bar["number"]] = min(b, hi) - lo


def review_chords(chords: list[dict], parts: dict[str, list[dict]], context: dict, params: dict) -> tuple[list[dict], dict]:
    """Return the reviewed chords (one or two per bar) and a summary for the report."""
    bars = context["bars"]
    starts = _bar_starts(bars)
    recognised = [dict(c) for c in chords]
    _locate(recognised, bars, starts)
    by_part = {name: _notes_by_bar(notes, bars, starts) for name, notes in parts.items() if name not in params["skip_parts"]}
    bass_order = [name for name in params["bass_parts"] if name in by_part]
    before = defaultdict(list)
    for chord in chords:
        before[chord["bar"]].append((chord["tick"], pitch_class_of(chord["root"]), chord["quality"]))
    reviewed: list[dict] = []
    sources: dict[str, int] = defaultdict(int)
    fallback: dict[str, int] = defaultdict(int)   # bars split on a second-half bass from a later part
    doubtful: list[int] = []
    changed: list[int] = []
    last: tuple | None = None
    for bar in bars:
        number, ticks, fifths = bar["number"], bar["ticks"], bar["key_fifths"]
        beat = ticks // bar["n_beats"]
        source = next((name for name in bass_order if any(r.onset for r in by_part[name][number])), None)
        bass = _bass_rows(by_part[source][number], params) if source else []
        half_source = {0: source}
        harmony = [r for name, rows in by_part.items() if name not in params["melody_parts"] for r in rows[number]]
        melody = [r for name in params["melody_parts"] if name in by_part for r in by_part[name][number]]
        if not harmony and not melody:
            prior = _recognised(recognised, number, 0, ticks, params)
            if prior:
                (root, quality), _ = max(prior.items(), key=lambda item: item[1])
                segments = [(0, root, quality, None)]
            elif last is not None:
                _, root, quality, _ = last
                segments = [(0, root, quality, None)]
            else:
                segments = []
            if segments:
                doubtful.append(number)
                sources["none"] += 1
        else:
            sources[source or "none"] += 1
            scale = _scale(fifths, params)
            whole = _bass_weights(bass, 0, ticks, beat, params)
            halves = [(0, ticks, _top(whole))]
            if bar["n_beats"] >= params["split_min_beats"] and bass:
                middle = (bar["n_beats"] // TWO) * beat
                bass2 = bass
                # The bass part rests in the second half: take that half's bass from the next part that plays there.
                if params["bass_fallback"] and not any(r.end > middle for r in bass):
                    for name in bass_order[bass_order.index(source) + 1:]:
                        bass2 = _half_bass(by_part[name][number], middle, ticks, params)
                        if bass2:
                            half_source[middle] = name
                            break
                first = _bass_weights(bass, 0, middle, beat, params)
                second = _bass_weights(bass2, middle, ticks, beat, params)
                r1, r2 = _top(first), _top(second)
                downbeat = [r for r in bass2 if r.onset and middle <= r.start < middle + beat]
                lands = bool(downbeat) and min(r.pitch for r in downbeat) % SEMITONES_PER_OCTAVE == r2
                if (lands and r1 is not None and r2 is not None and r1 != r2
                        and _share(first, r1) >= params["split_share"] and _share(second, r2) >= params["split_share"]):
                    halves = [(0, middle, r1), (middle, ticks, r2)]
            segments = []
            uncertain = source is None
            for lo, hi, root_bass in halves:
                weights = _pitch_weights(harmony, melody, lo, hi, params)
                ranked = _score_chords(weights, root_bass, scale, _recognised(recognised, number, lo, hi, params), params)
                _, root, quality = ranked[0]
                total = sum(weights.values()) or 1.0
                if len(ranked) > 1 and ranked[0][0] - ranked[1][0] < params["doubt_margin"] * total:
                    uncertain = True
                segments.append((lo, root, quality, root_bass))
            # The two halves stay one chord when both get the same root, or when the bass alternates:
            # the second half's bass is the first chord's third or fifth and the first half already plays it.
            # A bass that moves to a new note on beat 3 and stays there is a chord change (B→F#, E→D).
            if len(segments) == TWO:
                (_, root1, quality1, _), (_, root2, quality2, bass2) = segments
                intervals = CHORD_QUALITIES[quality1]["intervals"][1:TRIAD_SIZE]
                third_fifth = {(root1 + i) % SEMITONES_PER_OCTAVE for i in intervals}
                alternating = bass2 in third_fifth and _share(first, bass2) >= params["alternate_share"]
                if alternating or root2 == root1:
                    segments = segments[:1]
            if len(segments) == TWO and segments[1][0] in half_source:
                fallback[half_source[segments[1][0]]] += 1
            if uncertain:
                doubtful.append(number)
        for lo, root, quality, root_bass in segments:
            root_name = spell_root(root, fifths).text
            slash = None
            if half_source.get(lo, source) in params["inversion_parts"] and root_bass is not None and root_bass != root:
                tones = chord_tone_spellings(root_name, quality)
                slash = tones[root_bass].text if root_bass in tones else None
            reviewed.append({"bar": number, "tick": lo, "root": root_name, "quality": quality, "bass": slash,
                             "start_t": round(bar["start_t"] + (bar["end_t"] - bar["start_t"]) * lo / ticks, TIME_DECIMALS),
                             "end_t": None, "raw": "review",
                             "confidence": "low" if number in doubtful else "medium"})
        if segments:
            last = segments[-1]
        if [(lo, root, quality) for lo, root, quality, _ in segments] != before[number]:
            changed.append(number)
    for a, b in zip(reviewed, reviewed[1:]):
        a["end_t"] = b["start_t"]
    if reviewed:
        reviewed[-1]["end_t"] = round(bars[-1]["end_t"], TIME_DECIMALS)
    summary = {"bass_parts": dict(sources), "bass_fallback": dict(fallback), "changed_bars": changed, "doubtful_bars": doubtful,
               "bars": len(bars), "chords_before": len(chords), "chords_after": len(reviewed)}
    return reviewed, summary
