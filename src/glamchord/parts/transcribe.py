"""S6: run an instrument's transcription tool. All tools end in the same raw_notes.json format."""
from __future__ import annotations

from pathlib import Path

import librosa
import numpy as np

from glamchord.constants import TWO
from glamchord.jsonio import read_json, write_json
from glamchord.song import Song
from glamchord.tools import run_adapter


def part_dir(song: Song, instrument: str) -> Path:
    return song.dir / "parts" / instrument


def transcribe(song: Song, instrument: str) -> str:
    return transcribe_to(song, instrument, part_dir(song, instrument))


def transcribe_to(song: Song, instrument: str, out: Path) -> str:
    """Run the part's tool on the part's stem and write `out`/raw_notes.json."""
    params = song.cfg["parts"][instrument]
    tool = params["tool"]
    stem = song.dir / song.cfg["separate"]["stems_dir"] / f"{params['stem']}.wav"
    tool_output = out / "tool_output"
    tool_output.mkdir(parents=True, exist_ok=True)
    runners = {"basic-pitch": _basic_pitch, "pyin": _pyin, "transkun": _transkun, "adtof": _adtof,
               "muscriptor": _muscriptor}
    notes, version = runners[tool](song, instrument, stem, tool_output, params["tool_params"])
    write_json(out / "raw_notes.json", {"instrument": instrument, "tool": tool, "tool_version": version,
                                        "params": params["tool_params"], "notes": notes})
    return version


def _basic_pitch(song: Song, instrument: str, stem: Path, tool_output: Path, params: dict) -> tuple[list[dict], str]:
    output = tool_output / "notes.json"
    run_adapter(root=song.root, cfg=song.cfg, song_dir=song.dir, step=f"parts.{instrument}.transcribe",
                env_name="basic-pitch", adapter="basic_pitch_transcribe.py",
                params={"input": str(stem), "output": str(output), "tool_output": str(tool_output),
                        "device": params["device"], "model_file": params["model_file"],
                        "onset_threshold": params["onset_threshold"], "frame_threshold": params["frame_threshold"],
                        "minimum_note_length": params["minimum_note_length"],
                        "minimum_frequency": params["minimum_frequency"], "maximum_frequency": params["maximum_frequency"]})
    return read_json(output)["notes"], params["version"]


def _transkun(song: Song, instrument: str, stem: Path, tool_output: Path, params: dict) -> tuple[list[dict], str]:
    output = tool_output / "notes.json"
    run_adapter(root=song.root, cfg=song.cfg, song_dir=song.dir, step=f"parts.{instrument}.transcribe",
                env_name="transkun", adapter="transkun_transcribe.py",
                params={"input": str(stem), "output": str(output), "midi": str(tool_output / "transkun.mid"),
                        "device": params["device"], "velocity_max": params["velocity_max"]})
    return read_json(output)["notes"], params["version"]


def _adtof(song: Song, instrument: str, stem: Path, tool_output: Path, params: dict) -> tuple[list[dict], str]:
    output = tool_output / "notes.json"
    run_adapter(root=song.root, cfg=song.cfg, song_dir=song.dir, step=f"parts.{instrument}.transcribe",
                env_name="adtof", adapter="adtof_transcribe.py",
                params={"input": str(stem), "output": str(output), "midi": str(tool_output / "adtof.mid"),
                        "velocity_max": params["velocity_max"], "note_seconds": params["note_seconds"]})
    return read_json(output)["notes"], params["version"]


def _muscriptor(song: Song, instrument: str, stem: Path, tool_output: Path, params: dict) -> tuple[list[dict], str]:
    output = tool_output / "notes.json"
    run_adapter(root=song.root, cfg=song.cfg, song_dir=song.dir, step=f"parts.{instrument}.transcribe",
                env_name="muscriptor", adapter="muscriptor_transcribe.py",
                params={"input": str(stem), "output": str(output), "model": params["model"], "device": params["device"],
                        "instruments": params["instruments"], "beam_size": params["beam_size"], "amp": params["amp"],
                        "pitch_map": params["pitch_map"]})
    return read_json(output)["notes"], params["version"]


def _pyin(song: Song, instrument: str, stem: Path, tool_output: Path, params: dict) -> tuple[list[dict], str]:
    y, sr = librosa.load(stem, sr=params["sample_rate"], mono=True)
    f0, voiced, probability = librosa.pyin(y, fmin=params["fmin"], fmax=params["fmax"], sr=sr,
                                           frame_length=params["frame_length"], hop_length=params["hop_length"])
    times = librosa.times_like(f0, sr=sr, hop_length=params["hop_length"])
    rms = librosa.feature.rms(y=y, frame_length=params["frame_length"], hop_length=params["hop_length"])[0]
    midi = np.where(voiced, librosa.hz_to_midi(np.nan_to_num(f0, nan=params["fmin"])), np.nan)
    np.savez_compressed(tool_output / "pyin.npz", times=times, midi=midi, probability=probability)
    notes = segment_pitch_curve(times, midi, probability, rms[:len(midi)], params)
    return notes, params["version"]


def segment_pitch_curve(times: np.ndarray, midi: np.ndarray, probability: np.ndarray, rms: np.ndarray, params: dict) -> list[dict]:
    """Cut a monophonic pitch curve into notes at silences and stable pitch changes (spec 10.4)."""
    hop = float(np.median(np.diff(times)))
    rounded = np.where(np.isnan(midi), -1, np.round(midi)).astype(int)
    median_window = max(1, int(params["median_seconds"] / hop)) | 1
    half = median_window // TWO
    smooth = rounded.copy()
    for i in range(len(rounded)):
        window = rounded[max(0, i - half):i + half + 1]
        voiced = window[window >= 0]
        smooth[i] = int(np.median(voiced)) if rounded[i] >= 0 and len(voiced) else -1
    segments: list[list[int]] = []  # [first frame, last frame, pitch]
    for i, pitch in enumerate(smooth):
        if pitch < 0:
            continue
        if segments and segments[-1][-1] == pitch and i - segments[-1][1] <= int(params["max_gap_seconds"] / hop):
            segments[-1][1] = i
        else:
            segments.append([i, i, int(pitch)])
    segments = _absorb_short(segments, int(params["min_note_seconds"] / hop), int(params["max_gap_seconds"] / hop))
    peak = float(rms.max()) if len(rms) and rms.max() > 0 else 1.0
    notes = []
    for first, last, pitch in segments:
        amp = float(np.mean(rms[first:last + 1])) / peak
        notes.append({"start_t": round(float(times[first]), params["round_digits"]),
                      "end_t": round(float(times[last] + hop), params["round_digits"]),
                      "pitch": pitch, "amp": round(amp, params["round_digits"])})
    return notes


def _absorb_short(segments: list[list[int]], min_frames: int, max_gap: int) -> list[list[int]]:
    """Short jitter and slides join the adjacent note; a repeat of the same pitch then re-merges."""
    result: list[list[int]] = []
    for seg in segments:
        if result and seg[1] - seg[0] + 1 < min_frames and seg[0] - result[-1][1] <= max_gap:
            result[-1][1] = seg[1]
        elif result and result[-1][1] - result[-1][0] + 1 < min_frames and seg[0] - result[-1][1] <= max_gap:
            seg = [result[-1][0], seg[1], seg[-1]]
            result[-1] = seg
        elif result and result[-1][-1] == seg[-1] and seg[0] - result[-1][1] <= max_gap:
            result[-1][1] = seg[1]
        else:
            result.append(list(seg))
    return [seg for seg in result if seg[1] - seg[0] + 1 >= min_frames]
