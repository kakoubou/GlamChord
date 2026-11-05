"""Line-of-fifths spelling. Facts about notation only; no tunable parameters."""
from __future__ import annotations

from dataclasses import dataclass

from glamchord.constants import (
    ACCIDENTAL_SYMBOLS, C_INDEX_IN_LETTERS_BY_FIFTH, CHORD_QUALITIES, CHORD_TONE_FIFTHS, C_PITCH_CLASS,
    DIATONIC_WINDOW_CENTER, FIFTH_SEMITONES, LETTER_COUNT, LETTER_PITCH_CLASS, LETTERS_BY_FIFTH,
    MIDI_C_OCTAVE_OFFSET, SEMITONES_PER_OCTAVE,
)


@dataclass(frozen=True)
class Spelling:
    """A pitch name: letter plus alteration in semitones."""
    step: str
    alter: int

    @property
    def text(self) -> str:
        return self.step + ACCIDENTAL_SYMBOLS[self.alter]


def fifths_to_spelling(position: int) -> Spelling:
    """Position on the line of fifths, where 0 is C, +1 is G, -1 is F."""
    index = position + C_INDEX_IN_LETTERS_BY_FIFTH
    letter = LETTERS_BY_FIFTH[index % LETTER_COUNT]
    return Spelling(letter, index // LETTER_COUNT)


def spelling_to_fifths(name: str) -> int:
    """Parse names such as 'Ab', 'F#', 'Bb'."""
    letter, accidentals = name[0], name[1:]
    alter = accidentals.count("#") - accidentals.count("b")
    return LETTERS_BY_FIFTH.index(letter) - C_INDEX_IN_LETTERS_BY_FIFTH + alter * LETTER_COUNT


def fifths_to_pitch_class(position: int) -> int:
    return (C_PITCH_CLASS + position * FIFTH_SEMITONES) % SEMITONES_PER_OCTAVE


def pitch_class_of(name: str) -> int:
    return fifths_to_pitch_class(spelling_to_fifths(name))


def nearest_fifths(pitch_class: int, center: int) -> int:
    """Line-of-fifths position of `pitch_class` closest to `center`; ties go to the fewer accidentals."""
    base = next(pos for pos in range(SEMITONES_PER_OCTAVE) if fifths_to_pitch_class(pos) == pitch_class)
    candidates = [base + k * SEMITONES_PER_OCTAVE for k in (-1, 0, 1)]
    candidates += [base - SEMITONES_PER_OCTAVE - SEMITONES_PER_OCTAVE]
    return min(candidates, key=lambda pos: (abs(pos - center), abs(fifths_to_spelling(pos).alter)))


def key_center(key_fifths: int) -> int:
    return key_fifths + DIATONIC_WINDOW_CENTER


def spell_root(pitch_class: int, key_fifths: int) -> Spelling:
    """Chord root spelling: closest to the current signature on the circle of fifths (spec 9.7 rule 1)."""
    return fifths_to_spelling(nearest_fifths(pitch_class, key_center(key_fifths)))


def chord_tone_spellings(root: str, quality: str) -> dict[int, Spelling]:
    """Pitch class -> spelling for every tone of a chord, derived from its root and quality."""
    root_pos = spelling_to_fifths(root)
    return {fifths_to_pitch_class(root_pos + offset): fifths_to_spelling(root_pos + offset)
            for offset in CHORD_TONE_FIFTHS[quality]}


def chord_pitch_classes(root: str, quality: str) -> set[int]:
    root_pc = pitch_class_of(root)
    return {(root_pc + i) % SEMITONES_PER_OCTAVE for i in CHORD_QUALITIES[quality]["intervals"]}


def spell_note(midi: int, key_fifths: int, chord: dict | None) -> Spelling:
    """Chord first, then signature (spec 9.7). `chord` carries root and quality, or is None."""
    pitch_class = midi % SEMITONES_PER_OCTAVE
    if chord is not None:
        tones = chord_tone_spellings(chord["root"], chord["quality"])
        if pitch_class in tones:
            return tones[pitch_class]
    return fifths_to_spelling(nearest_fifths(pitch_class, key_center(key_fifths)))


def written_octave(midi: int, spelling: Spelling) -> int:
    """MusicXML octave. Cb and B# cross the octave boundary relative to their sounding pitch."""
    natural = LETTER_PITCH_CLASS[spelling.step] + spelling.alter
    return (midi - natural) // SEMITONES_PER_OCTAVE - MIDI_C_OCTAVE_OFFSET
