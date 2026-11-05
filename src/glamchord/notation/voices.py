"""Put notes into up to two voices per staff, so sustained notes need not chop the moving line (spec 9.8)."""
from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class Interval:
    start: int
    end: int
    notes: list[dict] = field(default_factory=list)


def _free(voice: list[Interval], start: int, end: int) -> bool:
    return all(interval.end <= start or interval.start >= end for interval in voice)


def assign_voices(notes: list[dict], params: dict) -> tuple[list[Interval], list[Interval]]:
    """Return (upper voice, lower voice). The lower voice takes notes that ring across later onsets."""
    onsets: dict[int, list[dict]] = {}
    for note in notes:
        onsets.setdefault(note["abs_start"], []).append(note)
    keep_ticks = params["sustain_voice_min_ticks"]
    upper: list[Interval] = []
    lower: list[Interval] = []
    for start in sorted(onsets):
        group = onsets[start]
        for voice, other in ((upper, lower), (lower, None)):
            if voice and voice[-1].end > start:
                current = voice[-1]
                can_move = other is not None and _free(other, current.start, current.end)
                if current.end - start >= keep_ticks and (other is None or can_move):
                    if other is not None:
                        voice.pop()
                        other.append(current)
                        other.sort(key=lambda i: i.start)
                else:
                    current.end = start
        if lower and lower[-1].end > start and upper and upper[-1].end > start:
            upper[-1].end = start
        ends = sorted({n["abs_end"] for n in group})
        longest = ends[-1]
        short_end = ends[0]
        if len(ends) > 1 and longest - short_end >= keep_ticks and _free(lower, start, longest):
            long_notes = [n for n in group if n["abs_end"] - short_end >= keep_ticks]
            short_notes = [n for n in group if n["abs_end"] - short_end < keep_ticks]
            if short_notes:
                lower.append(Interval(start, longest, long_notes))
                upper.append(Interval(start, min(n["abs_end"] for n in short_notes), short_notes))
                continue
        target = upper if _free(upper, start, short_end) else lower
        target.append(Interval(start, short_end, group))
    for voice in (upper, lower):
        voice[:] = [interval for interval in voice if interval.end > interval.start]
    return upper, lower
