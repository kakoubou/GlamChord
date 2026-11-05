from pathlib import Path

import pytest

from glamchord.config import load_config, project_root


@pytest.fixture(scope="session")
def root() -> Path:
    return project_root()


@pytest.fixture()
def cfg(root) -> dict:
    return load_config(root, None, {})


def simple_context(bars_spec, bpm=120.0, key_fifths=-4, divisions=12):
    """Build a context from [(beats, beat_type), ...] at constant tempo; quarter-note beats."""
    quarter = 60.0 / bpm
    bars, beats = [], []
    t = 0.0
    for number, (n, beat_type) in enumerate(bars_spec, start=1):
        ticks = n * 4 * divisions // beat_type
        length = ticks / divisions * quarter
        step = length / n
        bars.append({"number": number, "start_t": t, "end_t": t + length, "n_beats": n, "implicit": False,
                     "time": {"beats": n, "beat_type": beat_type}, "ticks": ticks, "uniform": False,
                     "key_fifths": key_fifths})
        beats += [{"t": t + k * step, "bar": number, "beat": k + 1} for k in range(n)]
        t += length
    return {"schema_version": 1, "duration": t, "first_sound_t": 0.0, "tuning_offset_cents": 0.0,
            "initial_key": {"tonic": "Ab", "mode": "major", "fifths": key_fifths, "confidence": 1.0},
            "key_changes": [], "meter_changes": [], "beats": beats, "bars": bars,
            "tempo_marks": [{"bar": 1, "bpm": bpm}], "tempo_stability": {"median_bpm": bpm, "bar_bpm_std": 0.0},
            "warnings": []}
