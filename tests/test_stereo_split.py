"""Stereo split of one stem into two players: bar labels, the split decision, and note assignment."""
import numpy as np

from glamchord.parts.stereo_split import (ONE_PLAYER, TWO_PLAYERS, bar_labels, compose, decide_split, pan_masks, remove_bleed,
                                          shared_flags)


def _bars(n, length=2.0):
    return [{"number": i + 1, "start_t": i * length, "end_t": (i + 1) * length} for i in range(n)]


def _notes(bar, pitches, length=2.0, count=4, shift=0.0):
    return [{"start_t": bar * length + k * length / count + shift, "end_t": bar * length + (k + 1) * length / count,
             "pitch": p} for k in range(count) for p in pitches]


def _params(cfg):
    return cfg["stereo_split"]["guitar"]


def test_pan_masks_follow_the_louder_channel(cfg):
    left = np.array([[1.0, 0.0, 1.0]])
    right = np.array([[0.0, 1.0, 1.0]])
    mask_left, mask_right = pan_masks(left, right, _params(cfg))
    assert np.allclose(mask_left, [[1.0, 0.0, 0.5]]) and np.allclose(mask_left + mask_right, 1.0)


def test_shared_flags_need_same_pitch_and_close_onset():
    notes = [{"start_t": 1.0, "pitch": 60}, {"start_t": 2.0, "pitch": 62}, {"start_t": 3.0, "pitch": 64}]
    others = [{"start_t": 1.02, "pitch": 60}, {"start_t": 2.0, "pitch": 63}, {"start_t": 3.3, "pitch": 64}]
    assert shared_flags(notes, others, 0.05).tolist() == [True, False, False]


def _song():
    """Bars 0-3: two players with different notes; bars 4-7: the same notes on both sides."""
    left, right = [], []
    for bar in range(4):
        left += _notes(bar, [52])
        right += _notes(bar, [64, 67], shift=0.1)
    for bar in range(4, 8):
        left += _notes(bar, [55])
        right += _notes(bar, [55])
    return left, right


def test_bar_labels_and_split_decision(cfg):
    left, right = _song()
    bars = _bars(8)
    labels = bar_labels(left, right, bars, _params(cfg))
    assert labels == [TWO_PLAYERS] * 4 + [ONE_PLAYER] * 4
    split, reason = decide_split(left, right, bars, labels, _params(cfg))
    assert split and "50%" in reason


def test_doubled_part_is_not_split(cfg):
    notes = [n for bar in range(8) for n in _notes(bar, [55, 59])]
    bars = _bars(8)
    labels = bar_labels(notes, list(notes), bars, _params(cfg))
    assert set(labels) == {ONE_PLAYER}
    assert not decide_split(notes, notes, bars, labels, _params(cfg))[0]


def test_compose_gives_single_player_bars_to_the_louder_side(cfg):
    left, right = _song()
    bars = _bars(8)
    labels = bar_labels(left, right, bars, _params(cfg))
    whole = [n for bar in range(8) for n in _notes(bar, [40])]
    frame_rate = 10.0
    energy_left = np.ones(160)
    energy_right = np.ones(160)
    energy_right[120:160] = 100.0          # bars 6-7: the right side is much louder
    first, second, owners = compose(whole, left, right, bars, labels, (energy_left, energy_right), frame_rate,
                                    _params(cfg))
    assert owners == [0, 0, 0, 0, 0, 0, 1, 1]
    assert {n["pitch"] for n in first if n["start_t"] < 8} == {52}
    assert {n["pitch"] for n in second if n["start_t"] < 8} == {64, 67}
    assert {n["pitch"] for n in first if 8 <= n["start_t"] < 12} == {40}
    assert {n["pitch"] for n in second if n["start_t"] >= 12} == {40}
    assert not [n for n in first if n["start_t"] >= 12]


def test_split_stem_loses_only_its_score_files(tmp_path, cfg):
    from types import SimpleNamespace
    from glamchord.parts.runner import SCORE_OUTPUTS, remove_score_outputs
    folder = tmp_path / "parts" / "guitar"
    (folder / "split").mkdir(parents=True)
    keep = ["raw_notes.json", "clean_notes.json", "quantized.json", "stem.wav", "split/split.json"]
    for name in [*SCORE_OUTPUTS, *keep]:
        (folder / name).write_text("x")
    removed = remove_score_outputs(SimpleNamespace(dir=tmp_path, cfg=cfg), "guitar")
    assert sorted(removed) == sorted(SCORE_OUTPUTS)
    assert all((folder / name).exists() for name in keep)
    assert not any((folder / name).exists() for name in SCORE_OUTPUTS)


def test_bleed_goes_to_the_player_whose_register_it_fits(cfg):
    # Left plays low chords, right plays a high line; the right side also picked up some low notes.
    left, right = [], []
    for bar in range(6):
        left += _notes(bar, [41, 46, 53])
        right += _notes(bar, [69, 72], shift=0.1)
    right += _notes(2, [46])                  # bleed with a matching note on the left
    right += [{"start_t": 10.9, "end_t": 11.0, "pitch": 40}]  # bleed the left side missed: no matching note
    bars = _bars(6)
    labels = bar_labels(left, right, bars, _params(cfg))
    (kept_left, kept_right), (dropped_left, dropped_right) = remove_bleed(left, right, bars, labels,
                                                                          _params(cfg)["bleed"])
    assert not dropped_left and len(kept_left) == len(left)
    assert {n["pitch"] for n in kept_right} == {69, 72}
    assert {n["reason"] for n in dropped_right} == {"bleed:paired", "bleed:register"}


def test_bleed_filter_can_be_turned_off(cfg):
    left = _notes(0, [41])
    right = _notes(0, [41, 70])
    params = dict(_params(cfg)["bleed"], enabled=False)
    kept, dropped = remove_bleed(left, right, _bars(1), ["two"], params)
    assert kept == [left, right] and dropped == [[], []]
