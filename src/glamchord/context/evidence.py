"""Evidence at a beat that a bar line truly falls there: chord change, kick, or bass accent (spec 7.3 layer 3)."""
from __future__ import annotations

from pathlib import Path

import librosa
import numpy as np

from glamchord.constants import TWO


def stem_is_active(path: Path, params: dict, reference_rms: float) -> bool:
    if not path.exists():
        return False
    y, sr = librosa.load(path, sr=params["sample_rate"], mono=True)
    window = int(params["active_window_seconds"] * sr)
    rms = _max_window_rms(y, window)
    return rms >= params["active_ratio"] * reference_rms


def _max_window_rms(y: np.ndarray, window: int) -> float:
    if len(y) < window:
        return float(np.sqrt(np.mean(y ** TWO))) if len(y) else 0.0
    energy = np.cumsum(np.concatenate([[0.0], y ** TWO]))
    return float(np.sqrt((energy[window:] - energy[:-window]).max() / window))


def low_band_accent(path: Path, params: dict) -> tuple[np.ndarray, np.ndarray]:
    """Onset strength below a cutoff; returned with its frame times."""
    y, sr = librosa.load(path, sr=params["sample_rate"], mono=True)
    mel = librosa.feature.melspectrogram(y=y, sr=sr, hop_length=params["hop_length"], n_mels=params["n_mels"],
                                         fmax=params["low_band_fmax"])
    env = librosa.onset.onset_strength(S=librosa.power_to_db(mel), sr=sr, hop_length=params["hop_length"])
    return env, librosa.frames_to_time(np.arange(len(env)), sr=sr, hop_length=params["hop_length"])


class Evidence:
    """Answers: which independent sources support a bar line at beat i?"""

    def __init__(self, beats: np.ndarray, chord_changes: np.ndarray, accents: dict[str, tuple[np.ndarray, np.ndarray]],
                 params: dict):
        self.beats = beats
        self.chord_changes = chord_changes
        self.params = params
        self.accent_flags: dict[str, np.ndarray] = {}
        tol = params["accent_window"]
        for name, (env, times) in accents.items():
            strength = np.array([env[(times >= b - tol) & (times <= b + tol)].max(initial=0.0) for b in beats])
            self.accent_flags[name] = strength >= params["accent_ratio"] * np.median(strength)
        self.source_count = (1 if len(chord_changes) else 0) + len(self.accent_flags)

    def chord_flags(self) -> np.ndarray:
        """True at beats that coincide with a chord change."""
        if not len(self.chord_changes):
            return np.zeros(len(self.beats), dtype=bool)
        return np.array([np.min(np.abs(self.chord_changes - t)) <= self.params["chord_change_tolerance"] for t in self.beats])

    def at_beat(self, index: int) -> list[str]:
        if index >= len(self.beats):
            return []
        found = []
        t = self.beats[index]
        if len(self.chord_changes) and np.min(np.abs(self.chord_changes - t)) <= self.params["chord_change_tolerance"]:
            found.append("chord change")
        found.extend(f"{name} accent" for name, flags in self.accent_flags.items() if flags[index])
        return found


class NoEvidence:
    """Used by tests and when nothing is available."""
    source_count = 0

    def __init__(self, n_beats: int):
        self.n_beats = n_beats

    def chord_flags(self) -> np.ndarray:
        return np.zeros(self.n_beats, dtype=bool)

    @staticmethod
    def at_beat(index: int) -> list[str]:
        return []
