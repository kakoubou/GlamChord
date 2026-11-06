"""Beat-level repair: stretches tracked at a subdivision go back to the main beat."""
import numpy as np

from glamchord.context.beat_level import main_period, normalize_level, redraw_downbeats


def _params(cfg):
    return cfg["context"]["beats"]["level"]


def _song(dense_beats, factor, period=0.8, normal_beats=120):
    """`dense_beats` pulses at period/factor, then `normal_beats` pulses at the main period."""
    dense = np.arange(dense_beats) * period / factor
    normal = dense[-1] + period / factor + np.arange(normal_beats) * period
    return np.concatenate([dense, normal])


def test_main_period_is_time_weighted():
    beats = _song(90, 3, normal_beats=60)
    assert abs(main_period(beats) - 0.8) < 1e-9


def test_steady_song_is_untouched(cfg):
    beats = np.arange(100) * 0.65
    fixed, spans, notes = normalize_level(beats, beats[::4], _params(cfg))
    assert np.array_equal(fixed, beats) and not spans and not notes


def test_quarter_level_run_is_thinned_on_tracked_downbeats(cfg):
    beats = _song(64, 4)
    # Tracker bar lines in the dense stretch fall on dense beats 2, 6, 10, ... (one per main beat).
    downbeats = beats[2:64:4]
    fixed, spans, notes = normalize_level(beats, downbeats, _params(cfg))
    assert len(spans) == 1 and "1/4" in notes[0]
    dense_part = fixed[fixed < beats[64]]
    assert np.allclose(np.diff(dense_part), 0.8)
    assert np.isclose(dense_part[0], beats[2])


def test_two_thirds_level_inserts_midpoints(cfg):
    beats = _song(48, 1.5)
    fixed, spans, notes = normalize_level(beats, np.array([]), _params(cfg))
    assert len(spans) == 1 and "2/3" in notes[0]
    assert np.allclose(np.diff(fixed[fixed < beats[48]]), 0.8)


def test_disabled_changes_nothing(cfg):
    params = dict(_params(cfg), enabled=False)
    beats = _song(64, 4)
    fixed, spans, _ = normalize_level(beats, np.array([]), params)
    assert np.array_equal(fixed, beats) and not spans


def test_downbeats_follow_majority_phase_of_neighbours(cfg):
    beats = np.arange(60) * 0.8
    span = (0.0, float(beats[20]))
    # Neighbouring bar lines every 4 beats from beat 24, plus one stray tracked bar line at beat 22.
    tracked = np.concatenate([[beats[22]], beats[24:60:4], beats[1:20:2]])
    redrawn, notes = redraw_downbeats(beats, tracked, [span], _params(cfg))
    assert not notes
    index = [int(np.argmin(np.abs(beats - t))) for t in redrawn]
    assert 22 not in index
    assert [i for i in index if i <= 20] == [0, 4, 8, 12, 16, 20]
