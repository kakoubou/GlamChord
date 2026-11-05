import pytest

from glamchord import chords as C
from glamchord.constants import CHORD_QUALITIES
from glamchord.pitch import spell_note, spell_root, written_octave
from conftest import simple_context


BTC_LABELS = {"G#": ("G#", "maj"), "A#:min7": ("A#", "min7"), "D#:7": ("D#", "7"), "C:min": ("C", "min"),
              "F:dim": ("F", "dim"), "F:aug": ("F", "aug"), "F:min6": ("F", "min6"), "F:maj6": ("F", "maj6"),
              "F:minmaj7": ("F", "minmaj7"), "F:maj7": ("F", "maj7"), "F:dim7": ("F", "dim7"),
              "F:hdim7": ("F", "hdim7"), "F:sus2": ("F", "sus2"), "F:sus4": ("F", "sus4")}


@pytest.mark.parametrize("label,expected", BTC_LABELS.items())
def test_btc_labels(label, expected):
    parsed = C.parse_label(label)
    assert (parsed["root"], parsed["quality"]) == expected


def test_all_14_qualities_covered():
    assert {v[1] for v in BTC_LABELS.values()} == set(CHORD_QUALITIES)
    assert len(CHORD_QUALITIES) == 14


def test_no_chord():
    assert C.parse_label("N") is None
    assert C.parse_label("X") is None


def test_root_respelled_by_key():
    assert spell_root(8, -4).text == "Ab"    # G# in the tool's output
    assert spell_root(3, -4).text == "Eb"
    assert spell_root(10, -4).text == "Bb"
    assert spell_root(1, 2).text == "C#"


def test_note_spelling_key_only():
    assert spell_note(56, -4, None).text == "Ab"


def test_note_spelling_chord_first():
    assert spell_note(56, -4, {"root": "E", "quality": "maj"}).text == "G#"
    assert spell_note(56, -4, {"root": "Ab", "quality": "maj"}).text == "Ab"


def test_written_octave_boundary():
    assert written_octave(60, spell_note(60, 0, None)) == 4
    from glamchord.pitch import Spelling
    assert written_octave(59, Spelling("C", -1)) == 4      # Cb4 sounds as B3
    assert written_octave(60, Spelling("B", 1)) == 3       # B#3 sounds as C4


def _params(cfg):
    return cfg["chords"]


def test_debounce_and_same_root_unify(cfg):
    context = simple_context([(4, 4)] * 4, bpm=120)
    rows = [{"start_t": 0.0, "end_t": 2.0, "label": "C:min7"}, {"start_t": 2.0, "end_t": 2.1, "label": "C:min"},
            {"start_t": 2.1, "end_t": 4.0, "label": "C:min7"}, {"start_t": 4.0, "end_t": 8.0, "label": "F"}]
    out = C.clean_chords(rows, context, _params(cfg), 12)
    assert [(c["root"], c["quality"], c["bar"], c["tick"]) for c in out] == [("C", "min7", 1, 0), ("F", "maj", 3, 0)]


def test_chord_identity_independent_of_key(cfg):
    rows = [{"start_t": 0.0, "end_t": 8.0, "label": "G#"}]
    flat = C.clean_chords(rows, simple_context([(4, 4)] * 4, key_fifths=-4), _params(cfg), 12)
    sharp = C.clean_chords(rows, simple_context([(4, 4)] * 4, key_fifths=4), _params(cfg), 12)
    assert flat[0]["root"] == "Ab" and sharp[0]["root"] == "G#"
    assert flat[0]["quality"] == sharp[0]["quality"] and flat[0]["bar"] == sharp[0]["bar"]


def test_refine_inversion_and_unrelated_bass(cfg):
    context = simple_context([(4, 4)] * 2)
    chords = [{"start_t": 0.0, "end_t": 2.0, "bar": 1, "tick": 0, "root": "Eb", "quality": "maj", "bass": None, "raw": "D#", "confidence": "medium"},
              {"start_t": 2.0, "end_t": 4.0, "bar": 2, "tick": 0, "root": "Ab", "quality": "maj", "bass": None, "raw": "G#", "confidence": "medium"}]
    bass = [{"start_t": 0.0, "end_t": 1.0, "pitch": 43, "amp": 0.8}, {"start_t": 2.0, "end_t": 3.0, "pitch": 38, "amp": 0.8}]
    params = {"boundary_tolerance_beats": 1.0, "tick_grid": 3}
    refined, notes = C.refine_with_bass(chords, bass, context, params)
    assert refined[0]["bass"] == "G"
    assert refined[1]["bass"] is None and len(notes) == 1
