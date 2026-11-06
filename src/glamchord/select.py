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


def decide(levels: dict[str, float], params: dict, forced: list[str] | None) -> dict:
    """Pure decision so it can be tested without audio. `forced` overrides the automatic choice."""
    loudest = max(levels.values()) if levels else 0.0
    stems = {}
    for stem, level in levels.items():
        ratio = level / loudest if loudest > 0 else 0.0
        audible = ratio >= params["min_ratio"]
        if stem in params["never_auto"]:
            valid, reason = False, f"{stem} 混合了多种乐器，默认不出谱"
        elif audible:
            valid, reason = True, f"窗口 RMS {level:.3f}，是最响音轨的 {ratio:.0%}"
        else:
            valid, reason = False, f"窗口 RMS {level:.3f}，只有最响音轨的 {ratio:.0%}"
        if forced is not None:
            valid = stem in forced
            reason = "由 --instruments 指定" if valid else "--instruments 未指定"
        stems[stem] = {"max_window_rms": round(level, params["round_digits"]), "ratio": round(ratio, params["round_digits"]),
                       "valid": valid, "reason": reason}
    return {"stems": stems, "instruments": [s for s, row in stems.items() if row["valid"]], "forced": forced is not None}
