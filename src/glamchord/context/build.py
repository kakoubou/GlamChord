"""S3: assemble context.json from beats, meter, key, tempo, and tuning."""
from __future__ import annotations

from pathlib import Path

import librosa
import numpy as np
import yaml

from glamchord.constants import (
    QUARTERS_PER_WHOLE, SECONDS_PER_MINUTE, TIME_DECIMALS, CENTS_PER_SEMITONE,
)
from glamchord.chords import parse_lab, parse_label
from glamchord.context import evidence as ev
from glamchord.context.beat_level import normalize_level, redraw_downbeats
from glamchord.context.beats import regularize_beats
from glamchord.context import key as keymod
from glamchord.context import meter as metermod
from glamchord.pitch import fifths_to_spelling


def load_overrides(path: Path) -> dict:
    if not path.exists():
        return {"meter": [], "key": []}
    data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    meter = [{"start_t": float(e["start_t"]), "beats": int(e["beats"]), "beat_type": int(e["beat_type"]),
              "n_bars": e["n_bars"] if "n_bars" in e else None} for e in data["meter"]] if "meter" in data else []
    keys = [{"start_t": float(e["start_t"]), "fifths": e["fifths"]} for e in data["key"]] if "key" in data else []
    return {"meter": meter, "key": keys}


def sound_range(y: np.ndarray, sr: int, params: dict) -> tuple[float, float]:
    """First and last times the short-time energy passes a threshold relative to the loudest frame."""
    rms = librosa.feature.rms(y=y, frame_length=params["frame_length"], hop_length=params["hop_length"])[0]
    db = librosa.amplitude_to_db(rms, ref=np.max(rms) if rms.max() > 0 else 1.0)
    above = np.nonzero(db >= params["threshold_db"])[0]
    first = int(above[0]) if len(above) else 0
    last = int(above[-1]) if len(above) else len(rms) - 1
    return tuple(float(librosa.frames_to_time(i, sr=sr, hop_length=params["hop_length"])) for i in (first, last))


def extend_beats(beats: np.ndarray, first_sound: float, duration: float, params: dict) -> np.ndarray:
    """Add pulses outside the tracked range, at the nearest beat length, to cover the audio."""
    period_head = float(np.median(np.diff(beats)[:params["extend_period_beats"]]))
    period_tail = float(np.median(np.diff(beats)[-params["extend_period_beats"]:]))
    head = []
    t = beats[0] - period_head
    while beats[0] > first_sound + params["first_beat_tolerance"] and t > first_sound - period_head:
        head.append(t)
        t -= period_head
    tail = []
    t = beats[-1] + period_tail
    while t < duration + period_tail * params["tail_extra_bars_beats"]:
        tail.append(t)
        t += period_tail
    return np.concatenate([head[::-1], beats, tail])


def time_signature_for(pulses: int, is_triple: bool, bpm: float, params: dict) -> dict:
    compound = params["compound"]
    if is_triple and str(pulses) in compound["triple_map"]:
        beats, beat_type = compound["triple_map"][str(pulses)]
        return {"beats": beats, "beat_type": beat_type}
    if bpm >= compound["eighth_pulse_min_bpm"] and str(pulses) in compound["eighth_pulse_map"]:
        beats, beat_type = compound["eighth_pulse_map"][str(pulses)]
        return {"beats": beats, "beat_type": beat_type}
    return {"beats": pulses, "beat_type": params["default_beat_type"]}


def bar_ticks(time: dict, divisions: int) -> int:
    """Bar length in ticks. With 12 divisions: 4/4 is 48, 6/8 is 36, 7/8 is 42."""
    return time["beats"] * QUARTERS_PER_WHOLE * divisions // time["beat_type"]


def assign_meters(plans: list[metermod.BarPlan], beats: np.ndarray, env: np.ndarray, env_times: np.ndarray,
                  params: dict) -> None:
    """Fill in BarPlan.time for automatic bars, one meter per run of equal pulse counts."""
    groups: list[list[metermod.BarPlan]] = []
    for plan in plans:
        if plan.time is not None or plan.pickup:
            continue
        pulses = round(plan.end - plan.start)
        if groups and round(groups[-1][-1].end - groups[-1][-1].start) == pulses and groups[-1][-1].end == plan.start:
            groups[-1].append(plan)
        else:
            groups.append([plan])
    for group in groups:
        pulses = round(group[0].end - group[0].start)
        lo, hi = int(group[0].start), min(int(group[-1].end), len(beats) - 1)
        span = beats[lo:hi + 1]
        triple = metermod.subdivision_is_triple(env, env_times, span, params["subdivision"]) if len(span) > 1 else False
        bpm = SECONDS_PER_MINUTE / float(np.median(np.diff(span))) if len(span) > 1 else 0.0
        time = time_signature_for(pulses, triple, bpm, params)
        compound = params["compound"]
        if str(pulses) in compound["mid_accent_map"]:
            starts = [index_to_time(plan.start, beats) for plan in group]
            ends = [index_to_time(plan.end, beats) for plan in group]
            if metermod.mid_bar_accented(env, env_times, starts, ends, compound["mid_accent"]):
                beats_in_bar, beat_type = compound["mid_accent_map"][str(pulses)]
                time = {"beats": beats_in_bar, "beat_type": beat_type}
        for plan in group:
            plan.time = time


def _drop_silent_tail(plans: list[metermod.BarPlan], beats: np.ndarray, env: np.ndarray, env_times: np.ndarray,
                      sound_end: float, params: dict) -> None:
    """A last bar holding only the decay of the previous note has no attack in it, so it is not a bar."""
    if len(plans) < len(("previous", "last")):
        return
    start = index_to_time(plans[-1].start, beats)
    mask = (env_times >= start) & (env_times <= sound_end)
    reference = np.percentile(env, params["tail_onset_percentile"])
    if not mask.any() or env[mask].max() < params["tail_onset_ratio"] * reference:
        plans.pop()


def index_to_time(index: float, beats: np.ndarray) -> float:
    """Beat index to seconds. Fractional indices interpolate; indices past the end extrapolate."""
    last = len(beats) - 1
    if index >= last:
        return float(beats[last] + (index - last) * (beats[last] - beats[last - 1]))
    return float(np.interp(index, np.arange(len(beats)), beats))


def build_bars(plans: list[metermod.BarPlan], beats: np.ndarray, first_sound: float, duration: float,
               divisions: int, params: dict, warnings: list[str]) -> tuple[list[dict], list[dict]]:
    """Convert plans to bars: drop silent bars, form the pickup, and number from 1 (pickup is 0)."""
    tolerance = params["first_beat_tolerance"]
    resolved = [p for p in plans if index_to_time(p.end, beats) > first_sound + tolerance
                and index_to_time(p.start, beats) < duration]
    if not resolved:
        raise ValueError("no bars remain after applying the first-sound time and the audio length")
    bars: list[dict] = []
    beat_rows: list[dict] = []
    number = 1
    for position, plan in enumerate(resolved):
        full_time = plan.time if plan.time is not None else _next_time(resolved, position)
        ticks_full = bar_ticks(full_time, divisions)
        full_pulses = _pulses_in_full_bar(plan, resolved, position)
        first_index = int(np.ceil(plan.start))
        pulse_rows = list(range(first_index, int(np.ceil(plan.end))))
        if position == 0:
            # A pulse is heard when sound starts before the pulse ends, not only when it starts on the beat:
            # a note just after an extrapolated beat belongs to that beat, not to the next one.
            sounded = [i for i in pulse_rows if index_to_time(i + 1, beats) > first_sound + tolerance]
            # A pickup plan that is heard from its first pulse is as long as a full bar, so it is a full bar.
            if len(sounded) < len(pulse_rows) or (plan.pickup and len(sounded) < full_pulses):
                count = max(len(sounded), 1)
                offset = full_pulses - count
                ticks = ticks_full * count // full_pulses if not plan.uniform else ticks_full
                kept = sounded or pulse_rows[-1:]
                bars.append(_bar(0, index_to_time(kept[0], beats), index_to_time(plan.end, beats), count, True,
                                 full_time, ticks, plan.uniform))
                beat_rows += [{"t": _round(beats[i]), "bar": 0, "beat": offset + k + 1} for k, i in enumerate(kept)]
                continue
        bars.append(_bar(number, index_to_time(plan.start, beats), index_to_time(plan.end, beats),
                         max(len(pulse_rows), 1), False, full_time, ticks_full, plan.uniform))
        beat_rows += [{"t": _round(index_to_time(i, beats)), "bar": number, "beat": k + 1}
                      for k, i in enumerate(pulse_rows)]
        number += 1
    return bars, beat_rows


def _next_time(plans: list[metermod.BarPlan], position: int) -> dict:
    for later in plans[position + 1:]:
        if later.time is not None:
            return later.time
    raise ValueError("a pickup bar has no following bar to take its meter from")


def _pulses_in_full_bar(plan: metermod.BarPlan, plans: list[metermod.BarPlan], position: int) -> int:
    if not plan.pickup:
        return round(plan.end - plan.start)
    following = plans[position + 1] if position + 1 < len(plans) else plan
    return round(following.end - following.start)


def _round(t: float) -> float:
    return round(float(t), TIME_DECIMALS)


def _bar(number: int, start: float, end: float, n_beats: int, implicit: bool, time: dict, ticks: int, uniform: bool) -> dict:
    return {"number": number, "start_t": _round(start), "end_t": _round(end), "n_beats": n_beats, "implicit": implicit,
            "time": dict(time), "ticks": ticks, "uniform": uniform}


def tempo_marks(bars: list[dict], divisions: int, params: dict) -> tuple[list[dict], dict]:
    """Quarter-note BPM per bar; a new mark needs a large enough deviation over enough bars."""
    bpms = np.array([SECONDS_PER_MINUTE * (b["ticks"] / divisions) / (b["end_t"] - b["start_t"]) for b in bars])
    usable = bpms[[not b["implicit"] for b in bars]] if len(bars) > 1 else bpms
    median = float(np.median(usable))
    digits = params["round_digits"]
    marks = [{"bar": bars[0]["number"], "bpm": round(median, digits)}]
    current = median
    needed = params["min_bars"]
    for i in range(len(bars) - needed + 1):
        span = bpms[i:i + needed]
        if np.all(np.abs(span - current) / current >= params["min_deviation"]) and np.all(np.sign(span - current) == np.sign(span[0] - current)):
            current = float(np.median(span))
            marks.append({"bar": bars[i]["number"], "bpm": round(current, digits)})
    return marks, {"median_bpm": round(median, digits), "bar_bpm_std": round(float(np.std(usable)), digits)}


def chord_segments_by_bar(lab: list[dict], bars: list[dict]) -> list[list[dict]]:
    """Overlap each bar with each parsed chord; entries carry root, quality, and overlap duration."""
    rows = []
    for bar in bars:
        segs = []
        for chord in lab:
            overlap = min(bar["end_t"], chord["end_t"]) - max(bar["start_t"], chord["start_t"])
            if overlap > 0:
                segs.append({"root": chord["root"], "quality": chord["quality"], "duration": overlap})
        rows.append(segs)
    return rows


def bar_chroma_matrix(chroma: np.ndarray, times: np.ndarray, bars: list[dict]) -> np.ndarray:
    rows = []
    for bar in bars:
        mask = (times >= bar["start_t"]) & (times < bar["end_t"])
        rows.append(chroma[:, mask].mean(axis=1) if mask.any() else np.zeros(chroma.shape[0]))
    return np.array(rows)


def build_context(*, mix_path: Path, stems_dir: Path, lab_path: Path, beats_raw: dict, overrides: dict, cfg: dict) -> dict:
    params = cfg["context"]
    analysis = params["analysis"]
    divisions = cfg["score"]["divisions"]
    y, sr = librosa.load(mix_path, sr=analysis["sample_rate"], mono=True)
    duration = float(len(y) / sr)
    warnings: list[str] = list(beats_raw["warnings"])
    first_sound, last_sound = sound_range(y, sr, params["first_sound"])
    regular, beat_notes = regularize_beats(np.array(beats_raw["beats"]), params["beats"]["regularize"])
    warnings += beat_notes
    # Stretches tracked at a subdivision go back to the main beat; the joins are regularized again.
    level_params = params["beats"]["level"]
    regular, level_spans, level_notes = normalize_level(regular, np.array(beats_raw["downbeats"]), level_params)
    warnings += level_notes
    if level_spans:
        regular, join_notes = regularize_beats(regular, params["beats"]["regularize"])
        warnings += join_notes
    # Bars end with the sound, not with trailing silence or the tail of a fading note.
    sounding_end = min(duration, last_sound)
    regular = regular[regular < sounding_end]
    beats = extend_beats(regular, first_sound, sounding_end, params["bars"])
    downbeats_all, downbeat_notes = redraw_downbeats(beats, np.array(beats_raw["downbeats"]), level_spans, level_params)
    warnings += downbeat_notes
    downbeats_all = downbeats_all[downbeats_all < sounding_end]
    downbeats = downbeats_all

    # Evidence and overrides feed the bar plan.
    lab = [c for c in (parse_label_row(row) for row in parse_lab(lab_path)) if c is not None]
    chord_changes = np.array([b["start_t"] for a, b in zip(lab, lab[1:]) if (a["root"], a["quality"]) != (b["root"], b["quality"])])
    evidence_params = params["meter"]["evidence"]
    mix_rms = ev._max_window_rms(y, int(evidence_params["active_window_seconds"] * sr))
    accents = {}
    for stem, label in evidence_params["stems"].items():
        path = stems_dir / f"{stem}.wav"
        if ev.stem_is_active(path, evidence_params, mix_rms):
            accents[label] = ev.low_band_accent(path, evidence_params)
    evidence = ev.Evidence(beats, chord_changes, accents, evidence_params)
    plan = metermod.plan_bars(beats, downbeats, overrides["meter"], evidence, params["meter"], sound_end=sounding_end)
    warnings += plan.warnings

    env = librosa.onset.onset_strength(y=y, sr=sr, hop_length=analysis["hop_length"])
    env_times = librosa.frames_to_time(np.arange(len(env)), sr=sr, hop_length=analysis["hop_length"])
    _drop_silent_tail(plan.bars, beats, env, env_times, sounding_end, params["bars"])
    assign_meters(plan.bars, beats, env, env_times, params["meter"])
    bars, beat_rows = build_bars(plan.bars, beats, first_sound, sounding_end, divisions, params["bars"], warnings)
    meter_changes = _meter_changes(plan.changes, bars, beats)

    # Key: initial signature and clear modulations. Chord spelling here is only for membership tests.
    chroma = librosa.feature.chroma_cqt(y=y, sr=sr, hop_length=analysis["hop_length"])
    chroma_times = librosa.frames_to_time(np.arange(chroma.shape[1]), sr=sr, hop_length=analysis["hop_length"])
    segments = [{"root": c["root"], "quality": c["quality"], "duration": c["end_t"] - c["start_t"]} for c in lab]
    key_params = params["key"]
    start_key = keymod.initial_key(segments, chroma.mean(axis=1), key_params)
    bar_segments = chord_segments_by_bar(lab, bars)
    bar_chroma = bar_chroma_matrix(chroma, chroma_times, bars)
    key_changes = keymod.find_key_changes(bar_segments, bar_chroma, start_key["fifths"], key_params)
    # A "change" right at the start means the whole-song vote chose a later key: open in the key that is heard.
    if key_changes and key_changes[0]["bar_index"] <= key_params["initial_reassign_bars"]:
        start_key = keymod.opening_key(key_changes.pop(0)["fifths"], start_key, key_params)
    key_changes = _apply_key_overrides(key_changes, overrides["key"], bars)
    _apply_key_to_bars(bars, start_key["fifths"], key_changes)
    public_key_changes = [_public_key_change(change, bars) for change in key_changes]

    marks, stability = tempo_marks(bars, divisions, params["tempo"])
    tuning_cents = float(librosa.estimate_tuning(y=y, sr=sr)) * CENTS_PER_SEMITONE
    if abs(tuning_cents) > params["tuning"]["warn_cents"]:
        warnings.append(f"混音的音准偏离 A440 {tuning_cents:.0f} 音分，v1 不校正音高")
    if params["meter"]["duple_warning"] and any(b["time"]["beats"] == params["meter"]["duple_warning_beats"] for b in bars):
        warnings.append("两个 2/4 小节和一个 4/4 小节很难只凭音频区分，请核对这些小节线")
    return {
        "duration": round(duration, TIME_DECIMALS),
        "first_sound_t": _round(first_sound),
        "tuning_offset_cents": round(tuning_cents, key_params["round_digits"]),
        "initial_key": start_key,
        "key_changes": public_key_changes,
        "meter_changes": meter_changes,
        "beats": beat_rows,
        "bars": bars,
        "tempo_marks": marks,
        "tempo_stability": stability,
        "warnings": warnings,
    }


def parse_label_row(row: dict) -> dict | None:
    """Keep real chords; root keeps the tool's raw sharp spelling, which only pitch class logic uses."""
    parsed = parse_label(row["label"])
    if parsed is None:
        return None
    return {"start_t": row["start_t"], "end_t": row["end_t"], "root": parsed["root"], "quality": parsed["quality"]}


def _meter_changes(changes: list[dict], bars: list[dict], beats: np.ndarray) -> list[dict]:
    rows = []
    for change in changes:
        start = index_to_time(change["start_beat"], beats)
        bar = min(bars, key=lambda b: abs(b["start_t"] - start))
        rows.append({"bar": bar["number"], "start_t": bar["start_t"], "time": dict(bar["time"]),
                     "confidence": change["confidence"], "reasons": change["reasons"],
                     "source": change["source"] if "source" in change else "auto"})
    return rows


def _apply_key_overrides(changes: list[dict], overrides: list[dict], bars: list[dict]) -> list[dict]:
    result = list(changes)
    for entry in sorted(overrides, key=lambda e: e["start_t"]):
        index = min(range(len(bars)), key=lambda i: abs(bars[i]["start_t"] - entry["start_t"]))
        result = [c for c in result if c["bar_index"] != index]
        if entry["fifths"] != "none" and entry["fifths"] is not None:
            result.append({"bar_index": index, "fifths": int(entry["fifths"]), "confidence": 1.0,
                           "reasons": ["人工指定"], "source": "override"})
    return sorted(result, key=lambda c: c["bar_index"])


def _apply_key_to_bars(bars: list[dict], start: int, changes: list[dict]) -> None:
    by_index = {c["bar_index"]: c["fifths"] for c in changes}
    current = start
    for i, bar in enumerate(bars):
        current = by_index[i] if i in by_index else current
        bar["key_fifths"] = current


def _public_key_change(change: dict, bars: list[dict]) -> dict:
    bar = bars[change["bar_index"]]
    return {"bar": bar["number"], "start_t": bar["start_t"], "fifths": change["fifths"],
            "name": fifths_to_spelling(change["fifths"]).text, "confidence": change["confidence"],
            "reasons": change["reasons"], "source": change["source"]}
