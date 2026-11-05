"""Bar layout from beats and downbeats: count, smooth with DP, check evidence, apply overrides (spec 7.3)."""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from glamchord.constants import QUARTERS_PER_WHOLE, SECONDS_PER_MINUTE, THREE


@dataclass
class BarPlan:
    """A bar in beat-index space. Indices may be fractional only for manual overrides."""
    start: float
    end: float
    time: dict | None = None        # set for overrides; otherwise derived from the pulse count
    uniform: bool = False
    source: str = "auto"
    pickup: bool = False


@dataclass
class MeterResult:
    bars: list[BarPlan] = field(default_factory=list)
    changes: list[dict] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)


def downbeat_flags(beats: np.ndarray, downbeats: np.ndarray, tolerance: float) -> np.ndarray:
    flags = np.zeros(len(beats), dtype=bool)
    for t in downbeats:
        index = int(np.argmin(np.abs(beats - t)))
        if abs(beats[index] - t) <= tolerance:
            flags[index] = True
    return flags


def fit_bars(flags: np.ndarray, chord_flags: np.ndarray, params: dict, *, allow_pickup: bool,
             banned: set[tuple[int, int]]) -> list[int]:
    """Choose bar start indices minimising downbeat disagreement plus meter switches.

    Returns the list of bar start indices (first entry may be > 0 when a pickup precedes it).
    `banned` holds (bar_start, n_beats) pairs that evidence checking has rejected.
    """
    sizes = params["beats_per_bar"]
    priors = {int(k): v for k, v in params["bar_prior_cost"].items()}
    n = len(flags)
    missed = params["missed_downbeat_cost"]
    false_start = params["false_start_cost"]
    switch = params["switch_cost"]
    missed_sum = np.concatenate([[0], np.cumsum(flags)])

    no_chord = params["no_chord_change_cost"] if chord_flags.any() else 0.0

    def start_cost(i: int) -> float:
        return (0.0 if flags[i] else false_start) + (0.0 if chord_flags[i] else no_chord)

    best: dict[tuple[int, int], tuple[float, tuple[int, int] | None]] = {}
    starts = range(max(sizes)) if allow_pickup else (0,)
    for pickup in starts:
        if pickup >= n:
            continue
        cost = missed * missed_sum[pickup] + (params["pickup_cost"] if pickup else 0.0) + start_cost(pickup)
        best[(pickup, 0)] = (float(cost), None)

    finals: list[tuple[float, tuple[int, int]]] = []
    for i in range(n):
        for prev in [0, *sizes]:
            state = (i, prev)
            if state not in best:
                continue
            cost = best[state][0]
            remaining = n - i
            if prev and remaining <= prev or (not prev and remaining <= min(sizes)):
                tail = cost + missed * (missed_sum[n] - missed_sum[i + 1])
                finals.append((float(tail), state))
            for size in sizes:
                j = i + size
                if j >= n or (i, size) in banned:
                    continue
                step = priors[size] + missed * (missed_sum[j] - missed_sum[i + 1]) + start_cost(j)
                if prev and prev != size:
                    step += switch
                candidate = cost + step
                key = (j, size)
                if key not in best or candidate < best[key][0]:
                    best[key] = (float(candidate), state)
    if not finals:
        return [0]
    state: tuple[int, int] | None = min(finals, key=lambda item: item[0])[1]
    path: list[int] = []
    while state is not None:
        path.append(state[0])
        state = best[state][1]
    return path[::-1]


def run_lengths(starts: list[int]) -> list[tuple[int, int, int]]:
    """Group full bars into runs: (first bar position in `starts`, bars, beats per bar)."""
    runs: list[tuple[int, int, int]] = []
    for pos in range(len(starts) - 1):
        size = starts[pos + 1] - starts[pos]
        last_first, last_count, last_size = runs[-1] if runs else (0, 0, None)
        if last_size == size:
            runs[-1] = (last_first, last_count + 1, size)
        else:
            runs.append((pos, 1, size))
    return runs


def check_changes(starts: list[int], evidence, params: dict, beats: np.ndarray,
                  first_run_is_change: bool) -> tuple[set[tuple[int, int]], list[dict], list[str]]:
    """Return rejected single-bar changes, surviving change records, and warnings.

    The first run counts as a change only after a manual override, when a meter was already in force.
    """
    rejected: set[tuple[int, int]] = set()
    changes: list[dict] = []
    warnings: list[str] = []
    runs = run_lengths(starts)
    for index, (first, count, size) in enumerate(runs):
        if index == 0 and not first_run_is_change:
            continue
        begin = starts[first]
        finish = starts[first + count]
        at_start = evidence.at_beat(begin)
        at_end = evidence.at_beat(finish)
        is_short = count <= params["single_bar_max_bars"] and 0 < index < len(runs) - 1
        if is_short and not (at_start and at_end):
            rejected.add((begin, size))
            warnings.append(f"Rejected a {size}-beat bar at {beats[begin]:.2f}s as a beat-model error "
                            f"(evidence start={at_start}, end={at_end})")
            continue
        sources = max(evidence.source_count * len((begin, finish)), 1)
        changes.append({"start_beat": begin, "n_beats": size, "n_bars": count,
                        "confidence": round(min(1.0, (len(at_start) + len(at_end)) / sources), params["round_digits"]),
                        "reasons": [f"start:{r}" for r in at_start] + [f"end:{r}" for r in at_end]})
    return rejected, changes, warnings


def mid_bar_accented(env: np.ndarray, env_times: np.ndarray, starts: list[float], ends: list[float], params: dict) -> bool:
    """A three-pulse bar accented at its middle, not on pulses two and three, is 6/8 rather than 3/4."""
    votes = []
    for a, b in zip(starts, ends):
        length = b - a
        middle = np.interp(a + length * params["middle_point"], env_times, env)
        pulses = np.mean(np.interp([a + length * f for f in params["pulse_points"]], env_times, env))
        votes.append(middle > pulses * params["margin"])
    return bool(votes) and float(np.mean(votes)) >= params["min_bar_share"]


def plan_free_segment(flags: np.ndarray, offset: int, evidence, beats: np.ndarray, params: dict,
                      allow_pickup: bool) -> MeterResult:
    """Fit one stretch of beats free of manual overrides. Indices in the result are global."""
    result = MeterResult()
    if not len(flags):
        return result

    class Shifted:
        """Evidence addressed by indices local to this segment."""
        source_count = evidence.source_count

        @staticmethod
        def at_beat(i: int) -> list[str]:
            return evidence.at_beat(i + offset)

    banned: set[tuple[int, int]] = set()
    for _ in range(params["max_evidence_rounds"]):
        starts = fit_bars(flags, evidence.chord_flags()[offset:offset + len(flags)], params,
                          allow_pickup=allow_pickup, banned=banned)
        rejected, changes, warnings = check_changes(starts, Shifted, params, beats[offset:], not allow_pickup)
        result.warnings.extend(warnings)
        if not rejected:
            break
        banned |= rejected
    else:
        result.warnings.append("Meter evidence checking did not settle; review bar lines here")
    for change in changes:
        change["start_beat"] += offset
    result.changes = changes
    if starts[0] > 0:
        result.bars.append(BarPlan(float(offset), float(starts[0] + offset), pickup=True))
    full = starts + [starts[-1] + (starts[-1] - starts[-1 - 1] if len(starts) > 1 else params["fallback_beats_per_bar"])]
    for a, b in zip(full, full[1:]):
        result.bars.append(BarPlan(float(a + offset), float(b + offset)))
    return result


def override_pulses(entry: dict, local_bpm: float, compound: dict) -> float:
    """Tracked pulses in one bar of a manually specified meter."""
    beats, beat_type = entry["beats"], entry["beat_type"]
    quarter_pulses = beats * QUARTERS_PER_WHOLE / beat_type
    if beat_type == compound["beat_type"] and beats % THREE == 0:
        return beats if local_bpm >= compound["eighth_pulse_min_bpm"] else beats / THREE
    return quarter_pulses


def plan_bars(beats: np.ndarray, downbeats: np.ndarray, overrides: list[dict], evidence, params: dict,
              sound_end: float | None = None) -> MeterResult:
    """`sound_end` stops bar fitting there: pulses added to complete the last bar must not change its meter."""
    flags = downbeat_flags(beats, downbeats, params["downbeat_tolerance"])
    if sound_end is not None:
        flags = flags[:int(np.searchsorted(beats, sound_end))]
    result = MeterResult()
    ordered = sorted(overrides, key=lambda entry: entry["start_t"])
    period = np.median(np.diff(beats))
    local_bpm = SECONDS_PER_MINUTE / period
    cursor = 0
    for pos, entry in enumerate(ordered):
        begin = int(np.argmin(np.abs(beats - entry["start_t"])))
        if begin < cursor:
            result.warnings.append(f"Override at {entry['start_t']}s overlaps the previous one; started at its end")
            begin = cursor
        free = plan_free_segment(flags[cursor:begin], cursor, evidence, beats, params, allow_pickup=cursor == 0)
        _absorb(result, free)
        pulses = override_pulses(entry, local_bpm, params["compound"])
        if entry["n_bars"] is not None:
            count = entry["n_bars"]
        else:
            limit = (int(np.argmin(np.abs(beats - ordered[pos + 1]["start_t"]))) if pos + 1 < len(ordered) else len(beats) - 1)
            count = max(1, round((limit - begin) / pulses))
        for k in range(count):
            result.bars.append(BarPlan(begin + k * pulses, begin + (k + 1) * pulses,
                                       time={"beats": entry["beats"], "beat_type": entry["beat_type"]},
                                       uniform=True, source="override"))
        result.changes.append({"start_beat": begin, "n_beats": pulses, "n_bars": count, "confidence": 1.0,
                               "reasons": ["manual override"], "source": "override",
                               "time": {"beats": entry["beats"], "beat_type": entry["beat_type"]}})
        cursor = round(begin + count * pulses)
        result.bars[-1].end = float(cursor)
    _absorb(result, plan_free_segment(flags[cursor:], cursor, evidence, beats, params, allow_pickup=cursor == 0))
    result.changes.sort(key=lambda change: change["start_beat"])
    return result


def _absorb(target: MeterResult, part: MeterResult) -> None:
    target.bars.extend(part.bars)
    target.changes.extend(part.changes)
    target.warnings.extend(part.warnings)


def subdivision_is_triple(env: np.ndarray, env_times: np.ndarray, beats: np.ndarray, params: dict) -> bool:
    """True when the beat is divided in three across most of a passage (compound meter)."""
    if len(beats) < params["min_beats"] + 1:
        return False
    votes = []
    for a, b in zip(beats, beats[1:]):
        length = b - a
        triple = np.mean(np.interp([a + length * f for f in params["triple_points"]], env_times, env))
        duple = np.mean(np.interp([a + length * f for f in params["duple_points"]], env_times, env))
        votes.append(triple > duple * params["margin"])
    return float(np.mean(votes)) >= params["min_beat_share"]
