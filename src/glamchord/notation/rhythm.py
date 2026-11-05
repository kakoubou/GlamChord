"""Split durations into values that respect the meter (spec 9.8)."""
from __future__ import annotations

from dataclasses import dataclass

from glamchord.constants import DOT_FACTOR, NOTE_TYPES, QUARTERS_PER_WHOLE, THREE, TWO


@dataclass(frozen=True)
class NoteValue:
    type: str
    dots: int
    tuplet: bool    # eighth-triplet family: three in the time of two


def value_table(divisions: int) -> dict[int, NoteValue]:
    """Tick length -> written value. Plain and dotted values, then triplet values that divide evenly."""
    table: dict[int, NoteValue] = {}
    whole = divisions * QUARTERS_PER_WHOLE
    for name, fraction in NOTE_TYPES:
        plain = whole * fraction
        triplet = plain * TWO / THREE
        dotted = plain * DOT_FACTOR
        if float(triplet).is_integer() and triplet not in table:
            table[int(triplet)] = NoteValue(name, 0, True)
        if float(dotted).is_integer():
            table[int(dotted)] = NoteValue(name, 1, False)
        if float(plain).is_integer():
            table[int(plain)] = NoteValue(name, 0, False)
    return table


def group_boundaries(time: dict, ticks: int, divisions: int, params: dict) -> list[int]:
    """Interior tick positions a value must not cross (e.g. the 4/4 middle)."""
    unit = divisions * QUARTERS_PER_WHOLE // time["beat_type"]
    key = f"{time['beats']}/{time['beat_type']}"
    groups = params["meter_groups"][key] if key in params["meter_groups"] else irregular_groups(time["beats"])
    positions, cursor = [], 0
    for size in groups:
        cursor += size * unit
        if 0 < cursor < ticks:
            positions.append(cursor)
    return positions


def irregular_groups(beats: int) -> list[int]:
    """Twos, with the three placed last: 7 -> 2+2+3, 5 -> 2+3."""
    if beats % TWO == 0:
        return [TWO] * (beats // TWO)
    return [TWO] * ((beats - THREE) // TWO) + [THREE]


def beat_boundaries(time: dict, ticks: int, divisions: int, params: dict) -> list[int]:
    """Tick positions of the felt beats, used to split rests and awkward syncopations."""
    unit = divisions * QUARTERS_PER_WHOLE // time["beat_type"]
    key = f"{time['beats']}/{time['beat_type']}"
    if time["beat_type"] == params["compound_beat_type"]:
        groups = params["meter_groups"][key] if key in params["meter_groups"] else irregular_groups(time["beats"])
        positions, cursor = [], 0
        for size in groups:
            cursor += size * unit
            positions.append(cursor)
        return [p for p in positions if 0 < p < ticks]
    return list(range(unit, ticks, unit))


class Splitter:
    def __init__(self, time: dict, ticks: int, divisions: int, params: dict):
        self.ticks = ticks
        self.table = value_table(divisions)
        self.groups = group_boundaries(time, ticks, divisions, params)
        self.beats = beat_boundaries(time, ticks, divisions, params)
        self.beat_length = self.beats[0] if self.beats else ticks
        self.offbeat_unit = self.beat_length // TWO

    def split(self, start: int, length: int, *, is_rest: bool) -> list[tuple[int, int]]:
        end = start + length
        if start == 0 and length == self.ticks and length in self.table:
            return [(start, length)]
        for mark in self.groups:
            if start < mark < end:
                return self.split(start, mark - start, is_rest=is_rest) + self.split(mark, end - mark, is_rest=is_rest)
        if length in self.table and self._acceptable(start, length, is_rest):
            return [(start, length)]
        for mark in self.beats:
            if start < mark < end:
                return self.split(start, mark - start, is_rest=is_rest) + self.split(mark, end - mark, is_rest=is_rest)
        if length in self.table:
            return [(start, length)]
        fit = max(value for value in self.table if value < length)
        return [(start, fit), *self.split(start + fit, length - fit, is_rest=is_rest)]

    def _acceptable(self, start: int, length: int, is_rest: bool) -> bool:
        on_beat = start == 0 or start in self.beats
        crosses = any(start < mark < start + length for mark in self.beats)
        if not crosses:
            return True
        if on_beat:
            return not is_rest or (start + length == self.ticks or start + length in self.beats)
        # The classic syncopation: eighth, quarter, eighth. Rests are never written this way.
        return (not is_rest and length == self.beat_length and self.offbeat_unit > 0
                and start % self.offbeat_unit == 0)
