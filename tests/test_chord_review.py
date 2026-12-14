"""Chord review by the user's rules (glamchord.chord_review)."""
from glamchord.chord_review import review_chords

TICKS = 48            # a 4/4 bar at 12 ticks per quarter
BEAT = 12


def _context(n_bars: int, fifths: int = 2) -> dict:
    bars = [{"number": i + 1, "ticks": TICKS, "n_beats": 4, "key_fifths": fifths, "start_t": 2.0 * i, "end_t": 2.0 * (i + 1),
             "time": {"beats": 4, "beat_type": 4}} for i in range(n_bars)]
    return {"bars": bars}


def _note(bar: int, beat: int, pitch: int, beats: int = 1) -> dict:
    start = (bar - 1) * TICKS + beat * BEAT
    return {"abs_start": start, "abs_end": start + beats * BEAT, "pitch": pitch}


def _triad(bar: int, beat: int, pitches: tuple, beats: int = 2) -> list[dict]:
    return [_note(bar, beat, p, beats) for p in pitches]


def _chord(bar: int, beat: int, root: str, quality: str) -> dict:
    return {"bar": bar, "tick": beat * BEAT, "root": root, "quality": quality, "bass": None}


def _labels(chords):
    return [(c["bar"], c["tick"] // BEAT + 1, c["root"], c["quality"], c["bass"]) for c in chords]


def test_every_bar_marked_and_extra_chords_dropped(cfg):
    params = cfg["chords"]["review"]
    # D major for two bars: bass D on beats 1 and 3, chord tones above; the recognised chords are late and repeat-merged.
    piano = []
    for bar in (1, 2):
        piano += [_note(bar, 0, 38, 2), _note(bar, 2, 38, 2)] + _triad(bar, 0, (62, 66, 69), 4)
    recognised = [_chord(1, 1, "D", "maj"), _chord(1, 3, "E", "min7")]
    reviewed, summary = review_chords(recognised, {"piano": piano}, _context(2), params)
    assert _labels(reviewed) == [(1, 1, "D", "maj", None), (2, 1, "D", "maj", None)]
    assert summary["bass_parts"] == {"piano": 2}


def test_alternating_bass_is_not_a_chord_change(cfg):
    params = cfg["chords"]["review"]
    # G major with the bass alternating root and fifth (G on 1, D on 3): still one G chord.
    piano = [_note(1, 0, 43, 2), _note(1, 2, 38, 2)] + _triad(1, 0, (67, 71, 74), 4)
    reviewed, _ = review_chords([_chord(1, 0, "G", "maj")], {"piano": piano}, _context(1), params)
    assert _labels(reviewed) == [(1, 1, "G", "maj", None)]


def test_root_change_on_beat_three_gives_two_chords(cfg):
    params = cfg["chords"]["review"]
    # G for two beats, then A for two beats, each with its own bass root.
    piano = ([_note(1, 0, 43, 2), *_triad(1, 0, (67, 71, 74))]
             + [_note(1, 2, 45, 2), *_triad(1, 2, (69, 73, 76))])
    reviewed, _ = review_chords([_chord(1, 0, "G", "maj")], {"piano": piano}, _context(1), params)
    assert _labels(reviewed) == [(1, 1, "G", "maj", None), (1, 3, "A", "maj", None)]


def test_bass_moving_to_the_fifth_with_new_harmony_gives_two_chords(cfg):
    params = cfg["chords"]["review"]
    # Bm for two beats, then F# for two beats (bass B then F#, the fifth of Bm): two chords, not one Bm.
    piano = ([_note(1, 0, 47, 2), *_triad(1, 0, (71, 74, 78))]
             + [_note(1, 2, 42, 2), *_triad(1, 2, (66, 70, 73))])
    reviewed, _ = review_chords([_chord(1, 0, "B", "min")], {"piano": piano}, _context(1), params)
    assert _labels(reviewed) == [(1, 1, "B", "min", None), (1, 3, "F#", "maj", None)]


def test_bass_moving_to_the_seventh_gives_two_chords(cfg):
    params = cfg["chords"]["review"]
    # E for two beats, then D for two beats: two chords, not one E7.
    piano = ([_note(1, 0, 40, 2), *_triad(1, 0, (64, 68, 71))]
             + [_note(1, 2, 38, 2), *_triad(1, 2, (62, 66, 69))])
    reviewed, _ = review_chords([_chord(1, 0, "E", "maj")], {"piano": piano}, _context(1), params)
    assert _labels(reviewed) == [(1, 1, "E", "maj", None), (1, 3, "D", "maj", None)]


def test_bass_alternating_root_and_fifth_in_both_halves_is_one_chord(cfg):
    params = cfg["chords"]["review"]
    # G struck on beat 1, then a bass G D D D with nothing above: the D already sounds in the first half,
    # so the bar is one G chord with an alternating bass, even though the recognised chords say G then D.
    piano = ([_note(1, 0, 43, 1), _note(1, 1, 38, 1), _note(1, 2, 38, 1), _note(1, 3, 38, 1)]
             + _triad(1, 0, (67, 71, 74), 2))
    recognised = [_chord(1, 0, "G", "maj"), _chord(1, 2, "D", "maj")]
    reviewed, _ = review_chords(recognised, {"piano": piano}, _context(1), params)
    assert [c[2] for c in _labels(reviewed)] == ["G"]


def test_bass_resting_in_second_half_takes_the_keyboard_bass(cfg):
    params = cfg["chords"]["review"]
    # The bass part plays only E on beat 1; the piano moves its bass to D on beat 3 under a D chord: E then D.
    bass = [_note(1, 0, 28, 1)]
    piano = ([_note(1, 0, 40, 2), *_triad(1, 0, (64, 68, 71))]
             + [_note(1, 2, 38, 2), *_triad(1, 2, (62, 66, 69))])
    reviewed, summary = review_chords([_chord(1, 0, "E", "maj")], {"bass": bass, "piano": piano}, _context(1), params)
    assert _labels(reviewed) == [(1, 1, "E", "maj", None), (1, 3, "D", "maj", None)]
    assert summary["bass_fallback"] == {"piano": 1}
    off, _ = review_chords([_chord(1, 0, "E", "maj")], {"bass": bass, "piano": piano}, _context(1),
                           {**params, "bass_fallback": False})
    assert [c[2] for c in _labels(off)] == ["E"]


def test_inversion_written_only_from_bass_or_keyboard(cfg):
    params = cfg["chords"]["review"]
    # D major over F# in the bass.
    notes = [_note(1, 0, 42, 4), *_triad(1, 0, (62, 66, 69), 4)]
    from_piano, _ = review_chords([_chord(1, 0, "D", "maj")], {"piano": notes}, _context(1), params)
    from_guitar, _ = review_chords([_chord(1, 0, "D", "maj")], {"guitar": notes}, _context(1), params)
    assert _labels(from_piano) == [(1, 1, "D", "maj", "F#")]
    assert _labels(from_guitar) == [(1, 1, "D", "maj", None)]


def test_silent_bar_keeps_recognised_or_previous_chord(cfg):
    params = cfg["chords"]["review"]
    piano = [_note(1, 0, 43, 4), *_triad(1, 0, (67, 71, 74), 4)]
    reviewed, summary = review_chords([_chord(1, 0, "G", "maj")], {"piano": piano}, _context(2), params)
    assert _labels(reviewed) == [(1, 1, "G", "maj", None), (2, 1, "G", "maj", None)]
    assert summary["doubtful_bars"] == [2]
