"""Facts and definitions only. Nothing here is a tunable parameter (docs/spec.md 5.3)."""

SCHEMA_VERSION = 1

# Arithmetic helpers that are definitions, not tuning.
TWO = 2                       # halves, midpoints, stereo channel count
THREE = 3                     # compound-meter beat division
FOUR = 4                      # whole-note ratio
HUNDRED = 100.0               # percent
SECONDS_PER_MINUTE = 60.0
TIME_DECIMALS = 4             # spec 6.1: floating-point times keep 3-4 decimals
CENTS_PER_SEMITONE = 100.0

# Pitch definitions.
SEMITONES_PER_OCTAVE = 12
A4_MIDI = 69
A4_HZ = 440.0
MIDI_C_OCTAVE_OFFSET = 1      # MIDI 60 is C4: octave = midi // 12 - 1

# Note-value ratios: quarter = 1. A whole note is 4 quarters; beat_type 8 is half a quarter.
QUARTERS_PER_WHOLE = 4

# Fifths representation of pitch classes. Tonic pitch class of the major key with `fifths` sharps.
FIFTH_SEMITONES = 7
C_PITCH_CLASS = 0
MAJOR_SCALE = (0, 2, 4, 5, 7, 9, 11)
NATURAL_MINOR_RELATIVE_OFFSET = 9   # relative minor tonic, in semitones above the major tonic
RELATIVE_MINOR_FIFTHS_OFFSET = 3    # a minor key shares its signature with the major 3 semitones up

# Line-of-fifths letter order: F C G D A E B. Position 0 is C; each step is a perfect fifth.
LETTERS_BY_FIFTH = ("F", "C", "G", "D", "A", "E", "B")
C_INDEX_IN_LETTERS_BY_FIFTH = 1
LETTER_COUNT = 7
LETTER_PITCH_CLASS = {"C": 0, "D": 2, "E": 4, "F": 5, "G": 7, "A": 9, "B": 11}
ACCIDENTAL_SYMBOLS = {-2: "bb", -1: "b", 0: "", 1: "#", 2: "##"}

# Krumhansl-Schmuckler key profiles (published constants, Krumhansl 1990).
KS_MAJOR = (6.35, 2.23, 3.48, 2.33, 4.38, 4.09, 2.52, 5.19, 2.39, 3.66, 2.29, 2.88)
KS_MINOR = (6.33, 2.68, 3.52, 5.38, 2.60, 3.53, 2.54, 4.75, 3.98, 2.69, 3.34, 3.17)

# Chord qualities: BTC large-vocabulary labels (14 kinds) mapped to intervals above the root
# and the MusicXML <kind> value. This is the tool's vocabulary, not tuning.
CHORD_QUALITIES = {
    "maj":     {"btc": ("", "maj"),  "intervals": (0, 4, 7),        "kind": "major"},
    "min":     {"btc": ("min",),     "intervals": (0, 3, 7),        "kind": "minor"},
    "dim":     {"btc": ("dim",),     "intervals": (0, 3, 6),        "kind": "diminished"},
    "aug":     {"btc": ("aug",),     "intervals": (0, 4, 8),        "kind": "augmented"},
    "min6":    {"btc": ("min6",),    "intervals": (0, 3, 7, 9),     "kind": "minor-sixth"},
    "maj6":    {"btc": ("maj6",),    "intervals": (0, 4, 7, 9),     "kind": "major-sixth"},
    "min7":    {"btc": ("min7",),    "intervals": (0, 3, 7, 10),    "kind": "minor-seventh"},
    "minmaj7": {"btc": ("minmaj7",), "intervals": (0, 3, 7, 11),    "kind": "major-minor"},
    "maj7":    {"btc": ("maj7",),    "intervals": (0, 4, 7, 11),    "kind": "major-seventh"},
    "7":       {"btc": ("7",),       "intervals": (0, 4, 7, 10),    "kind": "dominant"},
    "dim7":    {"btc": ("dim7",),    "intervals": (0, 3, 6, 9),     "kind": "diminished-seventh"},
    "hdim7":   {"btc": ("hdim7",),   "intervals": (0, 3, 6, 10),    "kind": "half-diminished"},
    "sus2":    {"btc": ("sus2",),    "intervals": (0, 2, 7),        "kind": "suspended-second"},
    "sus4":    {"btc": ("sus4",),    "intervals": (0, 5, 7),        "kind": "suspended-fourth"},
}
NO_CHORD_LABEL = "N"
UNKNOWN_CHORD_LABEL = "X"

# Chord review: a triad has three tones; in a seventh chord the seventh is the fourth tone (index 3).
TRIAD_SIZE = 3
SEVENTH_INDEX = 3
# Name of the bass's role by its index in a chord's tones (root position, first and second inversion).
CHORD_TONE_ROLES = ("root", "third", "fifth")
CHORD_TONE_ROLE_OTHER = "other"

# Line-of-fifths offset of each chord tone above the root, parallel to "intervals".
# M3=+4, m3=-3, P5=+1, d5=-6, A5=+8, M6=+3, d7=-9, m7=-2, M7=+5, M2=+2, P4=-1.
CHORD_TONE_FIFTHS = {
    "maj": (0, 4, 1), "min": (0, -3, 1), "dim": (0, -3, -6), "aug": (0, 4, 8),
    "min6": (0, -3, 1, 3), "maj6": (0, 4, 1, 3), "min7": (0, -3, 1, -2),
    "minmaj7": (0, -3, 1, 5), "maj7": (0, 4, 1, 5), "7": (0, 4, 1, -2),
    "dim7": (0, -3, -6, -9), "hdim7": (0, -3, -6, -2), "sus2": (0, 2, 1), "sus4": (0, -1, 1),
}
# Tonic of the major key sits at this position within its diatonic window F..B of fifths (-1..+5).
DIATONIC_WINDOW_CENTER = 2

# MusicXML note types by length in whole notes, longest first (format definition).
NOTE_TYPES = (
    ("whole", 1.0), ("half", 0.5), ("quarter", 0.25), ("eighth", 0.125),
    ("16th", 0.0625), ("32nd", 0.03125),
)
DOT_FACTOR = 1.5

READ_CHUNK_BYTES = 1048576      # file hashing buffer; has no effect on results
FILE_MODE = 0o644               # output files are readable like any other file the user creates

# Process exit codes (spec 14.1).
EXIT_OK = 0
EXIT_FAILED = 1
EXIT_USAGE = 2
EXIT_TOOL_MISSING = 3
