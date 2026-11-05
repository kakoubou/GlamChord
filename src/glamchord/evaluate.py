"""Note-level scores against reference MIDI, with mir_eval (spec 12.1)."""
from __future__ import annotations

from pathlib import Path

import mido
import mir_eval
import numpy as np

from glamchord.constants import A4_HZ, A4_MIDI, SEMITONES_PER_OCTAVE, TWO
from glamchord.jsonio import read_json
from glamchord.song import Song


def midi_to_hz(pitches: np.ndarray) -> np.ndarray:
    return A4_HZ * TWO ** ((pitches - A4_MIDI) / SEMITONES_PER_OCTAVE)


def read_midi_notes(path: Path) -> tuple[np.ndarray, np.ndarray]:
    """Note intervals and pitches from a MIDI file, with its tempo map applied."""
    active: dict[tuple[int, int], float] = {}
    intervals, pitches = [], []
    t = 0.0
    for message in mido.MidiFile(path):
        t += message.time
        if message.type == "note_on" and message.velocity > 0:
            active[(message.channel, message.note)] = t
        elif message.type in ("note_off", "note_on") and (message.channel, message.note) in active:
            intervals.append((active.pop((message.channel, message.note)), t))
            pitches.append(message.note)
    return np.array(intervals), np.array(pitches)


def note_f1(reference: tuple[np.ndarray, np.ndarray], estimate: tuple[np.ndarray, np.ndarray], onset_tolerance: float) -> dict:
    """Pitch and onset only: offsets are ignored."""
    ref_i, ref_p = reference
    est_i, est_p = estimate
    if not len(ref_i) or not len(est_i):
        return {"precision": 0.0, "recall": 0.0, "f1": 0.0, "reference": len(ref_i), "estimate": len(est_i)}
    precision, recall, f1, _ = mir_eval.transcription.precision_recall_f1_overlap(
        ref_i, midi_to_hz(ref_p), est_i, midi_to_hz(est_p), onset_tolerance=onset_tolerance, offset_ratio=None)
    return {"precision": float(precision), "recall": float(recall), "f1": float(f1), "reference": len(ref_i), "estimate": len(est_i)}


def evaluate_song(song: Song, reference_dir: Path) -> dict:
    params = song.cfg["evaluate"]
    results = {}
    for instrument in read_json(song.dir / "selection.json")["instruments"]:
        path = reference_dir / f"{instrument}.mid"
        clean = song.dir / "parts" / instrument / "clean_notes.json"
        if not path.exists() or not clean.exists():
            continue
        doc = read_json(clean)
        rows = sorted([*doc["kept"], *doc["inferred"]], key=lambda n: n["start_t"])
        estimate = (np.array([[n["start_t"], n["end_t"]] for n in rows]), np.array([n["pitch"] for n in rows]))
        results[instrument] = note_f1(read_midi_notes(path), estimate, params["onset_tolerance"])
    return results
