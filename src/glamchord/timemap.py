"""Map seconds to (bar, tick) using the shared beat map. Beats may be unevenly spaced."""
from __future__ import annotations

import bisect

import numpy as np


class TimeMap:
    def __init__(self, context: dict):
        self.bars = context["bars"]
        self.bar_tick_starts = []
        anchor_times: list[float] = []
        anchor_ticks: list[float] = []
        beats_by_bar: dict[int, list[dict]] = {}
        for beat in context["beats"]:
            beats_by_bar.setdefault(beat["bar"], []).append(beat)
        cursor = 0
        for bar in self.bars:
            self.bar_tick_starts.append(cursor)
            anchor_times.append(bar["start_t"])
            anchor_ticks.append(float(cursor))
            if not bar["uniform"]:
                inner = sorted(beats_by_bar.get(bar["number"], []), key=lambda b: b["t"])
                per_beat = bar["ticks"] / bar["n_beats"]
                for index, beat in enumerate(inner):
                    if index and bar["start_t"] < beat["t"] < bar["end_t"]:
                        anchor_times.append(beat["t"])
                        anchor_ticks.append(cursor + index * per_beat)
            cursor += bar["ticks"]
        anchor_times.append(self.bars[-1]["end_t"])
        anchor_ticks.append(float(cursor))
        self.times = np.array(anchor_times)
        self.ticks = np.array(anchor_ticks)
        self.total_ticks = cursor

    def to_abs_tick(self, t: float) -> float:
        """Interpolate between anchors; extrapolate with the nearest beat length outside them."""
        if t <= self.times[0]:
            rate = (self.ticks[1] - self.ticks[0]) / (self.times[1] - self.times[0])
            return float(self.ticks[0] + (t - self.times[0]) * rate)
        if t >= self.times[-1]:
            rate = (self.ticks[-1] - self.ticks[-1 - 1]) / (self.times[-1] - self.times[-1 - 1])
            return float(self.ticks[-1] + (t - self.times[-1]) * rate)
        return float(np.interp(t, self.times, self.ticks))

    def to_time(self, abs_tick: float) -> float:
        return float(np.interp(abs_tick, self.ticks, self.times))

    def bar_index_of(self, abs_tick: float) -> int:
        index = bisect.bisect_right(self.bar_tick_starts, abs_tick) - 1
        return max(0, min(index, len(self.bars) - 1))

    def locate(self, abs_tick: int) -> tuple[int, int]:
        """Return (bar list index, tick within the bar)."""
        index = self.bar_index_of(abs_tick)
        return index, abs_tick - self.bar_tick_starts[index]
