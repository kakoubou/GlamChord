"""S8: snap notes to the shared beat map (spec 9.6). Never assumes four beats per bar."""
from __future__ import annotations

from glamchord.timemap import TimeMap


def beat_length_ticks(bar: dict) -> int:
    return bar["ticks"] // max(bar["n_beats"], 1) if not bar["implicit"] else bar["ticks"] // max(bar["n_beats"], 1)


def _grid_error(positions: list[float], grid: int) -> float:
    return sum(abs(p - round(p / grid) * grid) for p in positions)


def choose_beat_grids(notes: list[dict], timemap: TimeMap, params: dict) -> dict[tuple[int, int], int]:
    """Per beat: use the triplet grid only when it is clearly better; straight notation is the default."""
    straight = params["straight_grid_ticks"]
    triplet = params["triplet_grid_ticks"]
    buckets: dict[tuple[int, int], list[float]] = {}
    for note in notes:
        tick = timemap.to_abs_tick(note["start_t"])
        if tick < 0 or tick >= timemap.total_ticks:
            continue
        index = timemap.bar_index_of(tick)
        bar = timemap.bars[index]
        within = tick - timemap.bar_tick_starts[index]
        beat_ticks = beat_length_ticks(bar)
        beat = int(within // beat_ticks)
        buckets.setdefault((index, beat), []).append(within - beat * beat_ticks)
    grids: dict[tuple[int, int], int] = {}
    for key, positions in buckets.items():
        bar = timemap.bars[key[0]]
        grids[key] = straight
        if not params["triplets"] or bar["time"]["beat_type"] != params["triplet_beat_type"]:
            continue
        if len(positions) < params["triplet_min_notes"]:
            continue
        straight_error = _grid_error(positions, straight)
        triplet_error = _grid_error(positions, triplet)
        if triplet_error < (1 - params["triplet_min_improvement"]) * straight_error:
            grids[key] = triplet
    return grids


def _snap(tick: float, timemap: TimeMap, grids: dict, straight: int) -> int:
    """Snap an absolute tick to its beat's grid."""
    clamped = min(max(tick, 0.0), float(timemap.total_ticks))
    index = timemap.bar_index_of(clamped)
    bar = timemap.bars[index]
    base = timemap.bar_tick_starts[index]
    beat_ticks = beat_length_ticks(bar)
    beat = int((clamped - base) // beat_ticks)
    grid = grids[(index, beat)] if (index, beat) in grids else straight
    return min(base + round((clamped - base) / grid) * grid, timemap.total_ticks)


def quantize_notes(clean: dict, context: dict, params: dict) -> dict:
    timemap = TimeMap(context)
    pool = [*clean["kept"], *clean["inferred"]]
    grids = choose_beat_grids(pool, timemap, params)
    straight = params["straight_grid_ticks"]
    placed: dict[tuple[int, int], dict] = {}
    outside = 0
    for note in sorted(pool, key=lambda n: (n["start_t"], n["pitch"])):
        if timemap.to_abs_tick(note["end_t"]) <= 0 or timemap.to_abs_tick(note["start_t"]) >= timemap.total_ticks:
            outside += 1
            continue
        start = _snap(timemap.to_abs_tick(note["start_t"]), timemap, grids, straight)
        if start >= timemap.total_ticks:
            outside += 1
            continue
        end = _snap(timemap.to_abs_tick(note["end_t"]), timemap, grids, straight)
        smallest = grids[(timemap.bar_index_of(start), int((start - timemap.bar_tick_starts[timemap.bar_index_of(start)]) // beat_length_ticks(timemap.bars[timemap.bar_index_of(start)])))] if (timemap.bar_index_of(start), int((start - timemap.bar_tick_starts[timemap.bar_index_of(start)]) // beat_length_ticks(timemap.bars[timemap.bar_index_of(start)]))) in grids else straight
        end = min(max(end, start + smallest), timemap.total_ticks)
        key = (start, note["pitch"])
        if key in placed:
            # Same position and pitch: keep the stronger reading, extend to the longer length.
            winner = placed[key]
            if note["amp"] > winner["amp"]:
                winner.update(amp=note["amp"], confidence=note["confidence"])
            winner["end"] = max(winner["end"], end)
            continue
        placed[key] = {"start": start, "end": end, "pitch": note["pitch"], "amp": note["amp"], "confidence": note["confidence"]}

    ordered = sorted(placed.values(), key=lambda n: (n["start"], n["pitch"]))
    _cut_same_pitch(ordered)
    if params["monophonic"]:
        ordered = _monophonic(ordered)
    rows = []
    for note in ordered:
        bar_i, tick = timemap.locate(note["start"])
        end_i, end_tick = timemap.locate(note["end"] - 1)
        rows.append({"bar": context["bars"][bar_i]["number"], "start_tick": tick,
                     "end_bar": context["bars"][end_i]["number"], "end_tick": end_tick + 1,
                     "abs_start": note["start"], "abs_end": note["end"], "pitch": note["pitch"],
                     "confidence": note["confidence"], "amp": note["amp"]})
    triplet = params["triplet_grid_ticks"]
    return {"instrument": clean["instrument"], "divisions": params["divisions"], "notes": rows,
            "triplet_beats": sum(1 for g in grids.values() if g == triplet), "outside_bars": outside}


def _cut_same_pitch(ordered: list[dict]) -> None:
    last: dict[int, dict] = {}
    for note in ordered:
        previous = last[note["pitch"]] if note["pitch"] in last else None
        if previous is not None and previous["end"] > note["start"]:
            previous["end"] = note["start"]
        last[note["pitch"]] = note


def _monophonic(ordered: list[dict]) -> list[dict]:
    """One note at a time: of notes on one tick keep the strongest; a new onset ends the one sounding."""
    by_start: dict[int, dict] = {}
    for note in ordered:
        if note["start"] not in by_start or note["amp"] > by_start[note["start"]]["amp"]:
            by_start[note["start"]] = note
    result = [by_start[t] for t in sorted(by_start)]
    for a, b in zip(result, result[1:]):
        a["end"] = min(a["end"], b["start"])
    return result
