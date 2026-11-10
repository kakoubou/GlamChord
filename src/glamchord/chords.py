"""S4a: run BTC. S4b: clean and spell chords. S10: refine with the bass (spec 7.4, 8.3)."""
from __future__ import annotations

import shutil
from collections import defaultdict
from pathlib import Path

import numpy as np

from glamchord.constants import (
    CHORD_QUALITIES, NO_CHORD_LABEL, SEMITONES_PER_OCTAVE, TIME_DECIMALS, TWO, UNKNOWN_CHORD_LABEL,
)
from glamchord.pitch import (
    chord_pitch_classes, chord_tone_spellings, fifths_to_spelling, pitch_class_of, spell_root,
)
from glamchord.timemap import TimeMap
from glamchord.tools import require_gpu, run_logged

_BTC_TO_QUALITY = {label: name for name, spec in CHORD_QUALITIES.items() for label in spec["btc"]}


def run_btc(*, root: Path, cfg: dict, song_dir: Path, audio: Path, output: Path) -> str:
    """BTC processes every audio file in a directory, so give it one holding a single file."""
    btc = cfg["tools"]["btc"]
    in_dir = song_dir / btc["work_in"]
    out_dir = song_dir / btc["work_out"]
    for path in (in_dir, out_dir):
        shutil.rmtree(path, ignore_errors=True)
        path.mkdir(parents=True)
    shutil.copy(audio, in_dir / audio.name)
    require_gpu(root, "btc", "chords-raw")  # BTC itself would silently fall back to the CPU
    python = root / cfg["tools"]["env_python"]["btc"]
    run_logged([str(python), btc["entry"], "--audio_dir", str(in_dir.resolve()), "--save_dir", str(out_dir.resolve())],
               root=root, song_dir=song_dir, step="chords-raw", cwd=root / btc["path"])
    shutil.copy(out_dir / f"{audio.stem}.lab", output)
    shutil.rmtree(in_dir)
    shutil.rmtree(out_dir)
    return btc["version"]


def parse_lab(path: Path) -> list[dict]:
    rows = []
    for line in path.read_text().splitlines():
        parts = line.split()
        if len(parts) >= len(("start", "end", "label")):
            rows.append({"start_t": float(parts[0]), "end_t": float(parts[1]), "label": parts[TWO]})
    return rows


def parse_label(label: str) -> dict | None:
    """'G#', 'A#:min7', 'D#:7' -> root and quality. 'N' and 'X' -> None."""
    if label in (NO_CHORD_LABEL, UNKNOWN_CHORD_LABEL):
        return None
    root, _, rest = label.partition(":")
    quality_text, _, _bass = rest.partition("/")
    if quality_text not in _BTC_TO_QUALITY:
        raise ValueError(f"unknown chord quality in BTC label {label!r}")
    return {"root": root, "quality": _BTC_TO_QUALITY[quality_text]}


def _triad_of(quality: str) -> str:
    """The triad a seventh or sixth chord extends, used to compare same-root flickers."""
    intervals = CHORD_QUALITIES[quality]["intervals"]
    triad = intervals[:len(("root", "third", "fifth"))]
    for name, spec in CHORD_QUALITIES.items():
        if spec["intervals"] == triad:
            return name
    return quality


def _beat_length(t: float, beat_times: np.ndarray) -> float:
    index = int(np.clip(np.searchsorted(beat_times, t), 1, len(beat_times) - 1))
    return float(beat_times[index] - beat_times[index - 1])


def debounce(rows: list[dict], beat_times: np.ndarray, min_beats: float) -> list[dict]:
    """Merge segments shorter than min_beats into the longer neighbour, shortest first."""
    rows = [dict(r) for r in rows]
    while len(rows) > 1:
        short = [i for i, r in enumerate(rows) if (r["end_t"] - r["start_t"]) < min_beats * _beat_length(r["start_t"], beat_times)]
        if not short:
            break
        i = min(short, key=lambda k: rows[k]["end_t"] - rows[k]["start_t"])
        left = rows[i - 1] if i > 0 else None
        right = rows[i + 1] if i + 1 < len(rows) else None
        if right is None or (left is not None and left["end_t"] - left["start_t"] >= right["end_t"] - right["start_t"]):
            left["end_t"] = rows[i]["end_t"]
        else:
            right["start_t"] = rows[i]["start_t"]
        del rows[i]
        rows = merge_equal(rows)
    return rows


def merge_equal(rows: list[dict]) -> list[dict]:
    merged: list[dict] = []
    for row in rows:
        if merged and merged[-1]["label"] == row["label"]:
            merged[-1]["end_t"] = row["end_t"]
        else:
            merged.append(dict(row))
    return merged


def unify_same_root(rows: list[dict]) -> list[dict]:
    """A run of triad/seventh flicker on one root takes the quality held longest (spec 7.4 rule 4)."""
    merged: list[dict] = []
    i = 0
    while i < len(rows):
        parsed = parse_label(rows[i]["label"])
        j = i + 1
        if parsed is not None:
            family = (parsed["root"], _triad_of(parsed["quality"]))
            while j < len(rows):
                other = parse_label(rows[j]["label"])
                if other is None or (other["root"], _triad_of(other["quality"])) != family:
                    break
                j += 1
        run = rows[i:j]
        totals: dict[str, float] = defaultdict(float)
        for row in run:
            totals[row["label"]] += row["end_t"] - row["start_t"]
        merged.append({"start_t": run[0]["start_t"], "end_t": run[-1]["end_t"], "label": max(totals, key=totals.get)})
        i = j
    return merged


def snap_times(rows: list[dict], beat_times: np.ndarray, params: dict) -> list[dict]:
    """Snap chord changes to the nearest beat, or half-beat when that is clearly closer."""
    grid = beat_times
    if params["snap_half_beat"]:
        grid = np.sort(np.concatenate([beat_times, (beat_times[1:] + beat_times[:-1]) / TWO]))
    snapped = []
    for row in rows:
        start = float(grid[int(np.argmin(np.abs(grid - row["start_t"])))])
        snapped.append({**row, "start_t": start})
    for a, b in zip(snapped, snapped[1:]):
        a["end_t"] = b["start_t"]
    return merge_equal([r for r in snapped if r["end_t"] > r["start_t"]])


def clean_chords(rows: list[dict], context: dict, params: dict, divisions: int) -> list[dict]:
    """S4b. Chord identity never depends on the signature; only the spelling does (decision D8)."""
    beat_times = np.array([b["t"] for b in context["beats"]])
    work = unify_same_root(merge_equal(rows))
    work = unify_same_root(debounce(work, beat_times, params["min_beats"]))
    work = snap_times(work, beat_times, params)
    timemap = TimeMap(context)
    chords = []
    for row in work:
        parsed = parse_label(row["label"])
        if parsed is None:
            continue
        abs_tick = _snap_tick(timemap.to_abs_tick(max(row["start_t"], context["bars"][0]["start_t"])), params["tick_grid"])
        if abs_tick >= timemap.total_ticks:
            continue
        index, tick = timemap.locate(abs_tick)
        bar = context["bars"][index]
        pc = pitch_class_of(parsed["root"])
        length_beats = (row["end_t"] - row["start_t"]) / _beat_length(row["start_t"], beat_times)
        chords.append({
            "start_t": round(row["start_t"], TIME_DECIMALS), "end_t": round(row["end_t"], TIME_DECIMALS),
            "bar": bar["number"], "tick": tick, "root": spell_root(pc, bar["key_fifths"]).text,
            "quality": parsed["quality"], "bass": None, "raw": row["label"],
            "confidence": "medium" if length_beats >= params["medium_confidence_min_beats"] else "low",
        })
    return chords


def _snap_tick(tick: float, grid: int) -> int:
    return int(round(tick / grid)) * grid


def refine_with_bass(chords: list[dict], bass_notes: list[dict], context: dict, params: dict) -> tuple[list[dict], list[str]]:
    """S10: write inversions from the bass and align boundaries. Never changes a note (spec 8.3)."""
    notes: list[str] = []
    beat_times = np.array([b["t"] for b in context["beats"]])
    timemap = TimeMap(context)
    refined = [dict(c) for c in chords]
    for position, chord in enumerate(refined):
        # Boundary: a bass change within the tolerance becomes the chord boundary.
        beat = _beat_length(chord["start_t"], beat_times)
        tolerance = params["boundary_tolerance_beats"] * beat
        if position > 0:
            onsets = [n["start_t"] for n in bass_notes if abs(n["start_t"] - chord["start_t"]) <= tolerance
                      and pitch_class_of(chord["root"]) == n["pitch"] % SEMITONES_PER_OCTAVE]
            if onsets:
                new_start = min(onsets, key=lambda t: abs(t - chord["start_t"]))
                abs_tick = _snap_tick(timemap.to_abs_tick(new_start), params["tick_grid"])
                index, tick = timemap.locate(abs_tick)
                previous = refined[position - 1]
                if new_start > previous["start_t"]:
                    chord["start_t"] = round(new_start, TIME_DECIMALS)
                    chord["bar"], chord["tick"] = context["bars"][index]["number"], tick
                    previous["end_t"] = chord["start_t"]
        # Inversion: the longest bass note in the first half of the chord.
        midpoint = (chord["start_t"] + chord["end_t"]) / TWO
        held: dict[int, float] = defaultdict(float)
        for note in bass_notes:
            overlap = min(note["end_t"], midpoint) - max(note["start_t"], chord["start_t"])
            if overlap > 0:
                pc = note["pitch"] % SEMITONES_PER_OCTAVE
                held[pc] += overlap
        if not held:
            continue
        bass_pc = max(held, key=held.get)
        root_pc = pitch_class_of(chord["root"])
        if bass_pc == root_pc:
            chord["confidence"] = "high"
        elif bass_pc in chord_pitch_classes(chord["root"], chord["quality"]):
            chord["bass"] = chord_tone_spellings(chord["root"], chord["quality"])[bass_pc].text
            chord["confidence"] = "high"
        else:
            bar_number = chord["bar"]
            notes.append(f"第 {bar_number} 小节：贝斯音级 {bass_pc}（C=0）不在和弦 {chord['root']}{chord['quality']} 内，和弦未改")
    return refined, notes
