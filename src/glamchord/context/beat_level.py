"""Beat-level repair: stretches where the tracker locked onto a subdivision of the song's beat.

Beat This! can follow eighths or sixteenths instead of the beat, usually where the drums are quiet
(cant_stop: 1/4 of the beat for 30 s; feeling_good: 1/3 and 2/3). Such a stretch is found by the ratio
of its local beat length to the song's main beat length, thinned back to the main level, and its
downbeats are redrawn from the bar grid of the neighbouring correctly tracked music.
"""
from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction

import numpy as np

from glamchord.constants import TWO


@dataclass
class LevelRun:
    """Beats `first`..`last` (inclusive, indices into the input) sit `ratio` times faster than the main beat."""
    first: int
    last: int
    ratio: Fraction


def main_period(beats: np.ndarray) -> float:
    """Time-weighted median beat length: a dense stretch has many short intervals but covers little time."""
    intervals = np.sort(np.diff(beats))
    covered = np.cumsum(intervals)
    return float(intervals[int(np.searchsorted(covered, covered[-1] / TWO))])


def find_runs(beats: np.ndarray, params: dict) -> tuple[list[LevelRun], float]:
    intervals = np.diff(beats)
    period = main_period(beats)
    half = params["median_window"] // TWO
    candidates = [Fraction(r).limit_denominator(params["max_denominator"]) for r in params["ratios"]]

    def label(i: int) -> Fraction | None:
        if intervals[i] > period * params["member_max_ratio"]:
            return None
        ratio = period / float(np.median(intervals[max(0, i - half):i + half + 1]))
        for candidate in candidates:
            if abs(ratio / float(candidate) - 1) <= params["ratio_tolerance"]:
                return candidate
        return None

    labels = [label(i) for i in range(len(intervals))]
    runs: list[LevelRun] = []
    i = 0
    while i < len(labels):
        j = i
        while j + 1 < len(labels) and labels[j + 1] == labels[i]:
            j += 1
        # Intervals i..j share a label, so beats i..j+1 belong to the run.
        if labels[i] is not None and j - i + 1 >= params["min_run_beats"]:
            runs.append(LevelRun(i, j + 1, labels[i]))
        i = j + 1
    return runs, period


def _hits(times: np.ndarray, downbeats: np.ndarray, tolerance: float) -> int:
    if not len(downbeats):
        return 0
    return int(sum(np.min(np.abs(downbeats - t)) <= tolerance for t in times))


def _thin(beats: np.ndarray, run: LevelRun, downbeats: np.ndarray, tolerance: float) -> np.ndarray:
    """Keep every `numerator`-th beat, then split each kept gap into `denominator` main beats.

    The phase holding the most tracked downbeats wins (the tracker's bar starts survive the level error
    in both test songs); ties keep the run's last beat so the grid joins the music that follows.
    """
    stride, parts = run.ratio.numerator, run.ratio.denominator
    span = beats[run.first:run.last + 1]

    def score(phase: int) -> tuple[int, bool]:
        return _hits(span[phase::stride], downbeats, tolerance), (len(span) - 1 - phase) % stride == 0

    phase = max(range(min(stride, len(span))), key=score)
    anchors = span[phase::stride]
    out = [float(anchors[0])]
    for a, b in zip(anchors, anchors[1:]):
        out.extend(float(a + (b - a) * k / parts) for k in range(1, parts + 1))
    return np.array(out)


def normalize_level(beats: np.ndarray, downbeats: np.ndarray, params: dict
                    ) -> tuple[np.ndarray, list[tuple[float, float]], list[str]]:
    """Return repaired beats, the repaired time spans and report notes (Chinese)."""
    if not params["enabled"] or len(beats) < params["min_run_beats"]:
        return beats, [], []
    runs, period = find_runs(beats, params)
    pieces: list[np.ndarray] = []
    spans: list[tuple[float, float]] = []
    notes: list[str] = []
    cursor = 0
    for run in runs:
        pieces.append(beats[cursor:run.first])
        thinned = _thin(beats, run, downbeats, params["downbeat_tolerance"])
        pieces.append(thinned)
        start, end = float(beats[run.first]), float(beats[run.last])
        spans.append((start, end))
        fraction = 1 / run.ratio
        notes.append(f"{start:.2f}～{end:.2f} 秒的拍点间隔约是全曲主拍（{period:.2f} 秒）的 {fraction}，"
                     f"判为节拍模型跟错了层级，已改回主拍（{run.last - run.first + 1} 个拍点 → {len(thinned)} 个）")
        cursor = run.last + 1
    pieces.append(beats[cursor:])
    return np.concatenate(pieces), spans, notes


def _downbeat_indices(beats: np.ndarray, downbeats: np.ndarray, tolerance: float) -> list[int]:
    found = []
    for t in downbeats:
        index = int(np.argmin(np.abs(beats - t)))
        if abs(beats[index] - t) <= tolerance:
            found.append(index)
    return sorted(set(found))


def redraw_downbeats(beats: np.ndarray, downbeats: np.ndarray, spans: list[tuple[float, float]],
                     params: dict) -> tuple[np.ndarray, list[str]]:
    """Replace downbeats inside repaired spans by continuing the neighbouring bar grid.

    Inside a repaired span the tracker's downbeats mark bars of the wrong level (two beats long in
    feeling_good, one beat in cant_stop), so they would push the bar fitter towards tiny bars.
    """
    if not spans:
        return downbeats, []
    tolerance = params["downbeat_tolerance"]
    margin = params["span_margin"]

    def inside(t: float) -> bool:
        return any(a - margin <= t <= b + margin for a, b in spans)

    outside = np.array([t for t in downbeats if not inside(t)])
    marks = _downbeat_indices(beats, outside, tolerance)
    added: list[float] = []
    notes: list[str] = []
    count = params["neighbor_downbeats"]
    for a, b in spans:
        first = int(np.searchsorted(beats, a - margin))
        last = int(np.searchsorted(beats, b + margin, side="right")) - 1
        after = [m for m in marks if m > last][:count]
        before = [m for m in marks if m < first][-count:]
        # Continue the grid from the nearer side that has at least two bar lines to measure.
        options = []
        if len(after) >= TWO:
            options.append((after[0] - last, after, -1))
        if len(before) >= TWO:
            options.append((first - before[-1], before, 1))
        if not options:
            notes.append(f"{a:.2f}～{b:.2f} 秒附近没有可参照的小节线，这段的小节线请人工核对")
            continue
        _, side, direction = min(options, key=lambda option: option[0])
        bar = max(1, int(round(float(np.median(np.diff(side))))))
        # A stray tracked bar line at the join must not shift the grid: follow the majority phase and
        # drop the off-phase marks between the span and the first mark that has it.
        phases = [m % bar for m in side]
        phase = max(set(phases), key=phases.count)
        ordered = side if direction < 0 else side[::-1]
        anchor = next(m for m in ordered if m % bar == phase)
        stray = set(ordered[:ordered.index(anchor)])
        marks = [m for m in marks if m not in stray]
        index = anchor + direction * bar
        while 0 <= index < len(beats) and (index >= first if direction < 0 else index <= last):
            if first <= index <= last:
                added.append(float(beats[index]))
            index += direction * bar
    kept = beats[np.array(marks, dtype=int)] if marks else np.array([])
    return np.sort(np.concatenate([kept, np.array(added)])), notes
