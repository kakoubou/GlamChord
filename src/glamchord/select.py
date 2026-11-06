"""S5: decide which stems become parts, by windowed RMS (spec 7.5)."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import soundfile as sf

from glamchord.constants import TWO


def max_window_rms(path: Path, window_seconds: float) -> float:
    y, sr = sf.read(path, always_2d=True)
    mono = y.mean(axis=1)
    window = int(window_seconds * sr)
    if len(mono) <= window:
        return float(np.sqrt(np.mean(mono ** TWO)))
    energy = np.cumsum(np.concatenate([[0.0], mono ** TWO]))
    return float(np.sqrt((energy[window:] - energy[:-window]).max() / window))


def _window_energy(y: np.ndarray, window: int) -> np.ndarray:
    energy = np.cumsum(np.concatenate([[0.0], y ** TWO]))
    return (energy[window:] - energy[:-window]) / window


def max_mix_share(stem_path: Path, mix_path: Path, window_seconds: float, mix_floor_ratio: float) -> float:
    """Largest RMS share of the mix the stem holds in any window.

    An instrument that plays only part of the song (a piano intro) can be quiet next to the loudest
    stem elsewhere yet carry the music where it plays. Windows where the mix itself is near silent
    (below `mix_floor_ratio` of its loudest window) are ignored so fades and noise do not count.
    """
    stem, sr = sf.read(stem_path, always_2d=True)
    mix, _ = sf.read(mix_path, always_2d=True)
    length = min(len(stem), len(mix))
    stem, mix = stem[:length].mean(axis=1), mix[:length].mean(axis=1)
    window = min(int(window_seconds * sr), length)
    stem_rms = np.sqrt(_window_energy(stem, window))
    mix_rms = np.sqrt(_window_energy(mix, window))
    loud = mix_rms >= mix_floor_ratio * mix_rms.max()
    if not loud.any():
        return 0.0
    return float((stem_rms[loud] / mix_rms[loud]).max())


def decide(levels: dict[str, float], params: dict, forced: list[str] | None,
           shares: dict[str, float] | None = None) -> dict:
    """Pure decision so it can be tested without audio. `forced` overrides the automatic choice.

    A stem is kept when it is loud next to the loudest stem, or when it carries a large share of the
    mix somewhere (an instrument heard only in part of the song still gets its part).
    """
    loudest = max(levels.values()) if levels else 0.0
    shares = shares or {}
    stems = {}
    for stem, level in levels.items():
        ratio = level / loudest if loudest > 0 else 0.0
        share = shares[stem] if stem in shares else 0.0
        if stem in params["never_auto"]:
            valid, reason = False, f"{stem} 混合了多种乐器，默认不出谱"
        elif ratio >= params["min_ratio"]:
            valid, reason = True, f"窗口 RMS {level:.3f}，是最响音轨的 {ratio:.0%}"
        elif share >= params["min_mix_share"]:
            valid, reason = True, (f"窗口 RMS {level:.3f}，只有最响音轨的 {ratio:.0%}，但在它最突出的 "
                                   f"{params['window_seconds']:g} 秒里占混音的 {share:.0%}，可能只在部分段落出现")
        else:
            valid, reason = False, (f"窗口 RMS {level:.3f}，只有最响音轨的 {ratio:.0%}，"
                                    f"在任何 {params['window_seconds']:g} 秒里最多占混音的 {share:.0%}")
        if forced is not None:
            valid = stem in forced
            reason = "由 --instruments 指定" if valid else "--instruments 未指定"
        stems[stem] = {"max_window_rms": round(level, params["round_digits"]), "ratio": round(ratio, params["round_digits"]),
                       "mix_share": round(share, params["round_digits"]), "valid": valid, "reason": reason}
    return {"stems": stems, "instruments": [s for s, row in stems.items() if row["valid"]], "forced": forced is not None}
