"""build_bars: which leading pulses form the pickup (bar 0)."""
import numpy as np

from glamchord.context.build import build_bars
from glamchord.context.meter import BarPlan

FOUR = {"beats": 4, "beat_type": 4}


def _plans(first_bar_pulses):
    head = BarPlan(0.0, float(first_bar_pulses), pickup=True)
    rest = [BarPlan(float(first_bar_pulses + 4 * k), float(first_bar_pulses + 4 * (k + 1)), time=dict(FOUR))
            for k in range(2)]
    return [head, *rest]


def _build(plans, beats, first_sound, cfg):
    return build_bars(plans, beats, first_sound, float(beats[-1]) + 1.0, cfg["score"]["divisions"],
                      cfg["context"]["bars"], [])


def test_sound_just_after_a_beat_keeps_that_beat(cfg):
    # Sound starts 0.1 s after the first (extrapolated) beat: that beat is heard, the bar is complete.
    beats = np.arange(13) * 0.65 + 0.88
    bars, rows = _build(_plans(4), beats, 0.98, cfg)
    assert bars[0]["number"] == 1 and not bars[0]["implicit"] and bars[0]["start_t"] == 0.88
    assert bars[0]["ticks"] == 4 * cfg["score"]["divisions"]
    assert rows[0] == {"t": 0.88, "bar": 1, "beat": 1}


def test_beat_wholly_before_sound_is_dropped(cfg):
    # Sound starts after the second beat ends: the first beat is silent and the bar is a three-beat pickup.
    beats = np.arange(13) * 0.5
    bars, rows = _build(_plans(4), beats, 0.6, cfg)
    assert bars[0]["number"] == 0 and bars[0]["implicit"] and bars[0]["start_t"] == 0.5
    assert bars[0]["n_beats"] == 3 and [r["beat"] for r in rows[:3]] == [2, 3, 4]


def test_short_pickup_stays_a_pickup(cfg):
    beats = np.arange(11) * 0.5
    bars, _ = _build(_plans(2), beats, 0.0, cfg)
    assert bars[0]["number"] == 0 and bars[0]["implicit"] and bars[0]["n_beats"] == 2
    assert bars[1]["number"] == 1
