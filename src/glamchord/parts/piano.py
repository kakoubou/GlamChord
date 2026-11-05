"""Left and right hand separation by dynamic programming (spec 10.3). Input is one part's notes only."""
from __future__ import annotations



def _center(pitches: list[int]) -> float | None:
    return sum(pitches) / len(pitches) if pitches else None


def _span_excess(pitches: list[int], limit: int) -> int:
    return max(0, max(pitches) - min(pitches) - limit) if pitches else 0


def split_hands(notes: list[dict], params: dict) -> tuple[list[dict], list[dict]]:
    """Return (right hand, left hand). Each onset chooses a split point in its sorted pitches."""
    onsets: dict[int, list[dict]] = {}
    for note in notes:
        onsets.setdefault(note["abs_start"], []).append(note)
    ticks = sorted(onsets)
    # A beam of (cost, left-hand center, right-hand center, split choices so far).
    states: list[tuple[float, float | None, float | None, list[int]]] = [(0.0, None, None, [])]
    for t in ticks:
        pitches = sorted(n["pitch"] for n in onsets[t])
        next_states = []
        for k in range(len(pitches) + 1):
            left, right = pitches[:k], pitches[k:]
            local = (params["span_cost"] * (_span_excess(left, params["max_span"]) + _span_excess(right, params["max_span"]))
                     + params["split_cost"] * (sum(max(0, p - params["split_midi"]) for p in left)
                                               + sum(max(0, params["split_midi"] - p) for p in right)))
            best = None
            best_path: list[int] = []
            for cost, left_center, right_center, path in states:
                move = 0.0
                if left and left_center is not None:
                    move += abs(_center(left) - left_center)
                if right and right_center is not None:
                    move += abs(_center(right) - right_center)
                total = cost + local + params["continuity_cost"] * move
                if best is None or total < best[0]:
                    best = (total, _center(left) if left else left_center, _center(right) if right else right_center)
                    best_path = path
            next_states.append((*best, [*best_path, k]))
        next_states.sort(key=lambda s: s[0])
        states = next_states[:params["beam_width"]]
    chosen: list[int] = []
    if ticks:
        *_, chosen = min(states, key=lambda s: s[0])
    right_notes, left_notes = [], []
    for t, k in zip(ticks, chosen):
        ordered = sorted(onsets[t], key=lambda n: n["pitch"])
        left_notes += ordered[:k]
        right_notes += ordered[k:]
    return right_notes, left_notes


