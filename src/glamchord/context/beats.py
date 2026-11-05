"""Beat and downbeat tracking: Beat This! first, a constant-tempo grid fit as the recorded fallback."""
from __future__ import annotations

import numpy as np

from glamchord.constants import SECONDS_PER_MINUTE, TWO
from glamchord.jsonio import read_json, write_json
from glamchord.song import Song
from glamchord.tools import ToolFailed, ToolMissing, run_adapter


def regularize_beats(beats: np.ndarray, params: dict) -> tuple[np.ndarray, list[str]]:
    """Remove spurious extra beats and fill dropped ones. Uneven tempo stays; only outliers change."""
    intervals = np.diff(beats)
    half = params["median_window"] // TWO
    def local_period(i: int) -> float:
        return float(np.median(intervals[max(0, i - half):i + half + 1]))
    kept = [float(beats[0])]
    earlier = -1 - 1
    notes: list[str] = []
    for i in range(1, len(beats)):
        t = float(beats[i])
        period = local_period(i - 1)
        if t - kept[-1] < params["min_interval_ratio"] * period:
            reference = kept[earlier] if len(kept) > 1 else kept[-1] - period
            expected = reference + period
            if abs(t - expected) < abs(kept[-1] - expected):
                notes.append(f"Removed spurious beat at {kept[-1]:.2f}s")
                kept[-1] = t
            else:
                notes.append(f"Removed spurious beat at {t:.2f}s")
            continue
        gap = t - kept[-1]
        if gap > params["max_interval_ratio"] * period:
            missing = round(gap / period) - 1
            start = kept[-1]
            for k in range(1, missing + 1):
                kept.append(start + gap * k / (missing + 1))
            notes.append(f"Filled {missing} missing beat(s) before {t:.2f}s")
        kept.append(t)
    return np.array(kept), notes


def grid_fit(envelope: np.ndarray, frame_rate: float, params: dict) -> tuple[float, float]:
    """Search tempo and phase so the grid lands on the strongest onsets. Assumes constant tempo."""
    best_score, best_bpm, best_anchor = -np.inf, 0.0, 0.0
    start = params["search_start_seconds"] * frame_rate
    for bpm in np.arange(params["bpm_min"], params["bpm_max"], params["bpm_step"]):
        period = SECONDS_PER_MINUTE / bpm * frame_rate
        for phase in np.arange(0.0, period, 1.0):
            index = np.arange(start + phase, len(envelope) - 1, period).astype(int)
            if not len(index):
                continue
            score = float(envelope[index].mean())
            if score > best_score:
                best_score, best_bpm, best_anchor = score, float(bpm), float((start + phase) / frame_rate)
    return best_bpm, best_anchor


def _fallback(song: Song, reason: str) -> dict:
    """Used only when Beat This! is unavailable or unusable; recorded as a warning (spec 7.3)."""
    import librosa
    params = song.cfg["context"]["fallback_grid"]
    stems_dir = song.dir / song.cfg["separate"]["stems_dir"]
    total = None
    for stem in params["stems"]:
        y, sr = librosa.load(stems_dir / f"{stem}.wav", sr=params["sample_rate"], mono=True)
        env = librosa.onset.onset_strength(y=y, sr=sr, hop_length=params["hop_length"], aggregate=np.median)
        env = env / (env.max() + np.finfo(float).eps)
        total = env if total is None else total + env
    rate = params["sample_rate"] / params["hop_length"]
    bpm, anchor = grid_fit(total, rate, params)
    period = SECONDS_PER_MINUTE / bpm
    end = len(total) / rate
    first = anchor - np.floor(anchor / period) * period
    beats = np.arange(first, end, period)
    return {"tool": "grid-fit", "beats": [float(t) for t in beats],
            "downbeats": [float(t) for t in beats[::params["beats_per_bar"]]],
            "warnings": [f"Beat tracking fell back to a constant-tempo grid: {reason}"]}


def track_beats(song: Song) -> str:
    params = song.cfg["context"]["beats"]
    audio = song.cfg["prepare"]["audio_file"]
    output = song.dir / params["raw_file"]
    try:
        run_adapter(root=song.root, cfg=song.cfg, song_dir=song.dir, step="context.beats", env_name="beat-this",
                    adapter="beat_this_track.py", params={
                        "input": str(song.dir / audio), "output": str(output), "checkpoint": params["checkpoint"],
                        "dbn": params["dbn"], "device": params["device"], "schema_version": 1})
        data = read_json(output)
        if len(data["beats"]) >= params["min_beats"]:
            write_json(output, {"tool": data["tool"], "beats": data["beats"], "downbeats": data["downbeats"], "warnings": []})
            return f"beat-this {params['checkpoint']}"
        reason = f"only {len(data['beats'])} beats tracked"
    except (ToolFailed, ToolMissing) as error:
        reason = str(error)
    if not song.cfg["context"]["fallback_grid"]["enabled"]:
        raise ToolFailed(f"beat tracking failed: {reason}")
    write_json(output, _fallback(song, reason))
    return "grid-fit"
