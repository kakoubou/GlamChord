"""Key signature: initial key and clearly marked modulations only (spec 7.3, decision D8)."""
from __future__ import annotations

import numpy as np

from glamchord.constants import (
    FIFTH_SEMITONES, KS_MAJOR, KS_MINOR, MAJOR_SCALE, NATURAL_MINOR_RELATIVE_OFFSET, SEMITONES_PER_OCTAVE, THREE,
)
from glamchord.pitch import chord_pitch_classes, fifths_to_pitch_class, fifths_to_spelling, pitch_class_of


def tonic_pitch_class(fifths: int) -> int:
    return fifths_to_pitch_class(fifths)


def scale_pitch_classes(fifths: int) -> set[int]:
    tonic = tonic_pitch_class(fifths)
    return {(tonic + step) % SEMITONES_PER_OCTAVE for step in MAJOR_SCALE}


def chord_in_key(chord: dict, fifths: int, dominant_counts: bool) -> bool:
    """Diatonic chords belong; so do dominant sevenths of the major and the relative minor when enabled."""
    if chord_pitch_classes(chord["root"], chord["quality"]) <= scale_pitch_classes(fifths):
        return True
    if not dominant_counts or chord["quality"] != "7":
        return False
    tonic = tonic_pitch_class(fifths)
    dominants = {(tonic + FIFTH_SEMITONES) % SEMITONES_PER_OCTAVE,
                 (tonic + NATURAL_MINOR_RELATIVE_OFFSET + FIFTH_SEMITONES) % SEMITONES_PER_OCTAVE}
    return _root_pc(chord) in dominants


def _root_pc(chord: dict) -> int:
    return pitch_class_of(chord["root"])


def is_tonic_or_relative(chord: dict, fifths: int) -> bool:
    tonic = tonic_pitch_class(fifths)
    relative = (tonic + NATURAL_MINOR_RELATIVE_OFFSET) % SEMITONES_PER_OCTAVE
    pc = _root_pc(chord)
    return (pc == tonic and chord["quality"] in ("maj", "maj7", "maj6", "7")) or (
        pc == relative and chord["quality"] in ("min", "min7", "min6"))


def profile_correlations(chroma: np.ndarray) -> dict[str, np.ndarray]:
    """Correlation of a 12-vector with the rotated major and minor profiles, indexed by tonic pitch class."""
    major = np.array([np.corrcoef(chroma, np.roll(KS_MAJOR, k))[0, 1] for k in range(SEMITONES_PER_OCTAVE)])
    minor = np.array([np.corrcoef(chroma, np.roll(KS_MINOR, k))[0, 1] for k in range(SEMITONES_PER_OCTAVE)])
    return {"major": np.nan_to_num(major), "minor": np.nan_to_num(minor)}


def signature_chroma_score(chroma: np.ndarray, fifths: int) -> float:
    corr = profile_correlations(chroma)
    tonic = tonic_pitch_class(fifths)
    relative = (tonic + NATURAL_MINOR_RELATIVE_OFFSET) % SEMITONES_PER_OCTAVE
    return float(max(corr["major"][tonic], corr["minor"][relative]))


def _weighted_share(segments: list[dict], predicate) -> float:
    total = sum(s["duration"] for s in segments)
    if total <= 0:
        return 0.0
    return sum(s["duration"] for s in segments if predicate(s)) / total


def initial_key(segments: list[dict], chroma: np.ndarray, params: dict) -> dict:
    """Combine chord durations with the mix chroma to pick one of 12 signatures, then name the mode."""
    scores: dict[int, float] = {}
    for fifths in range(params["fifths_min"], params["fifths_max"] + 1):
        chord_share = _weighted_share(segments, lambda s: chord_in_key(s, fifths, params["dominant_counts_in_key"]))
        tonic_share = _weighted_share(segments, lambda s: is_tonic_or_relative(s, fifths))
        scores[fifths] = (params["chord_weight"] * chord_share + params["tonic_weight"] * tonic_share
                          + params["chroma_weight"] * signature_chroma_score(chroma, fifths))
    ranked = sorted(scores, key=scores.get, reverse=True)
    best, runner_up = ranked[0], ranked[1]
    margin = scores[best] - scores[runner_up]
    confidence = min(1.0, margin / params["full_confidence_margin"])

    tonic = tonic_pitch_class(best)
    relative = (tonic + NATURAL_MINOR_RELATIVE_OFFSET) % SEMITONES_PER_OCTAVE
    corr = profile_correlations(chroma)
    major_time = _weighted_share(segments, lambda s: _root_pc(s) == tonic and s["quality"] in ("maj", "maj7", "maj6", "7"))
    minor_time = _weighted_share(segments, lambda s: _root_pc(s) == relative and s["quality"] in ("min", "min7", "min6"))
    mode_gap = (major_time - minor_time) * params["mode_chord_weight"] + (corr["major"][tonic] - corr["minor"][relative])
    if abs(mode_gap) < params["mode_min_gap"]:
        mode = "major"
        confidence *= params["ambiguous_mode_confidence_factor"]
    else:
        mode = "major" if mode_gap > 0 else "minor"
    name_position = best if mode == "major" else best + THREE   # relative minor: three fifths up
    return {"tonic": fifths_to_spelling(name_position).text, "mode": mode, "fifths": best,
            "confidence": round(float(confidence), params["round_digits"])}


def opening_key(fifths: int, whole_song: dict, params: dict) -> dict:
    """The signature heard at the opening, with the whole-song confidence reduced."""
    return {"tonic": fifths_to_spelling(fifths).text, "mode": "major", "fifths": fifths,
            "confidence": round(whole_song["confidence"] * params["ambiguous_mode_confidence_factor"], params["round_digits"])}


def find_key_changes(bar_segments: list[list[dict]], bar_chroma: np.ndarray, start_fifths: int, params: dict) -> list[dict]:
    """Mark a change only when all four conditions of spec 7.3 hold. Missing one is better than a false one."""
    if params["key_changes"] == "off":
        return []
    window = params["min_bars"]
    current = start_fifths
    changes: list[dict] = []
    bar = 1
    total = len(bar_segments)
    candidates = [f for f in range(params["fifths_min"], params["fifths_max"] + 1)]
    while bar + window <= total:
        found = _candidate_at(bar_segments, bar_chroma, bar, current, candidates, params)
        if found is None:
            bar += 1
            continue
        # Do not count borrowed lead-in bars: the new signature must begin on bars strictly inside it,
        # and a full window must still qualify from there.
        start = bar
        while start < bar + window and not _strictly_in_key(bar_segments[start], found):
            start += 1
        if start + window > total or _candidate_at(bar_segments, bar_chroma, start, current, [found], params) is None:
            bar += 1
            continue
        changes.append({"bar_index": start, "fifths": found, "confidence": params["auto_change_confidence"],
                        "reasons": [f"{window}+ bars fit the new signature"], "source": "auto"})
        current = found
        bar = start + window
    return changes


def _strictly_in_key(segments: list[dict], fifths: int) -> bool:
    return bool(segments) and all(chord_in_key(seg, fifths, False) for seg in segments)


def _candidate_at(bar_segments: list[list[dict]], bar_chroma: np.ndarray, bar: int, current: int,
                  candidates: list[int], params: dict) -> int | None:
    """The new signature satisfying all four conditions on the window at `bar`, or None."""
    window = params["min_bars"]
    dominant = params["dominant_counts_in_key"]
    span = [seg for segs in bar_segments[bar:bar + window] for seg in segs]
    if not span or _weighted_share(span, lambda s: chord_in_key(s, current, dominant)) > params["max_old_key_share"]:
        return None
    chroma = bar_chroma[bar:bar + window].sum(axis=0)
    fits = []
    for fifths in candidates:
        share = _weighted_share(span, lambda s: chord_in_key(s, fifths, dominant))
        if (fifths != current and share >= params["min_new_key_share"]
                and _weighted_share(span, lambda s: is_tonic_or_relative(s, fifths)) >= params["min_tonic_share"]
                and signature_chroma_score(chroma, fifths) > signature_chroma_score(chroma, current)):
            fits.append((share + signature_chroma_score(chroma, fifths), fifths))
    return max(fits)[1] if fits else None
