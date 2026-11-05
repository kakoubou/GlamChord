"""Synthetic regression set: known scores rendered by MuseScore, so every note and bar line is known (spec 12.2)."""
from __future__ import annotations

import json
import shutil
from pathlib import Path

import numpy as np

from glamchord.config import load_config, project_root
from glamchord.evaluate import note_f1
from glamchord.jsonio import atomic_write_text, read_json
from glamchord.merge import full_score
from glamchord.musicxml import write_score
from glamchord.notation.score import ScoreContext, apply_score
from glamchord.parts.runner import part_options, run_part_analysis
from glamchord import pipeline
from glamchord.pitch import pitch_class_of
from glamchord.song import Song
from glamchord.tools import musescore_convert

BPM = 100.0
DIV = 12
QUALITY_TONES = {"maj": (0, 4, 7), "min": (0, 3, 7), "7": (0, 4, 7, 10), "min7": (0, 3, 7, 10)}


def _bars(meter_plan, key_plan, bpm):
    quarter = 60.0 / bpm
    bars, beats, t = [], [], 0.0
    for number, (n, beat_type) in enumerate(meter_plan, start=1):
        ticks = n * 4 * DIV // beat_type
        length = ticks / DIV * quarter
        pulses = n // 3 if beat_type == 8 else n
        bars.append({"number": number, "start_t": t, "end_t": t + length, "n_beats": pulses, "implicit": False,
                     "time": {"beats": n, "beat_type": beat_type}, "ticks": ticks, "uniform": False,
                     "key_fifths": key_plan[number - 1]})
        beats += [{"t": t + k * length / pulses, "bar": number, "beat": k + 1} for k in range(pulses)]
        t += length
    return {"bars": bars, "beats": beats, "tempo_marks": [{"bar": 1, "bpm": bpm}], "duration": t}


def _guitar_line(chord, ticks, base, register):
    """Eighth notes through the chord tones; compound bars walk the same tones."""
    root = pitch_class_of(chord[0])
    tones = [register + (root + i) % 12 for i in QUALITY_TONES[chord[1]]]
    notes = []
    for i, tick in enumerate(range(0, ticks, 6)):
        notes.append({"abs_start": base + tick, "abs_end": base + tick + 6, "pitch": tones[i % len(tones)], "amp": 0.8,
                      "confidence": "high", "start_tick": tick})
    return notes


def build_case(meter_plan, chord_plan, key_plan, cfg):
    """Return (context, parts by instrument, guitar truth rows)."""
    context = _bars(meter_plan, key_plan, BPM)
    chords, guitar, bass, drums = [], [], [], []
    kit = {entry["midi"]: entry for entry in cfg["parts"]["drums"]["kit"]}
    cursor = 0
    for bar, chord in zip(context["bars"], chord_plan):
        chords.append({"bar": bar["number"], "tick": 0, "root": chord[0], "quality": chord[1], "bass": None})
        rows = _guitar_line(chord, bar["ticks"], cursor, 60)
        guitar += [{**n, "bar": bar["number"]} for n in rows]
        bass.append({"abs_start": cursor, "abs_end": cursor + bar["ticks"], "pitch": 36 + pitch_class_of(chord[0]),
                     "amp": 0.8, "confidence": "high", "bar": bar["number"], "start_tick": 0})
        beat_ticks = bar["ticks"] // bar["n_beats"]
        for k in range(bar["n_beats"]):
            hit = 35 if k == 0 or (bar["n_beats"] >= 4 and k == 2) else 38
            for pitch in (hit, 42):
                drums.append({"abs_start": cursor + k * beat_ticks, "abs_end": cursor + k * beat_ticks + 6, "pitch": pitch,
                              "amp": 0.8, "confidence": "high", "bar": bar["number"], "start_tick": k * beat_ticks,
                              "drum": kit[pitch]})
        cursor += bar["ticks"]
    shared = ScoreContext(context=context, chords=chords, divisions=DIV, params=cfg["notation"])
    parts = {}
    for instrument, notes in (("guitar", guitar), ("bass", bass), ("drums", drums)):
        params = cfg["parts"][instrument]
        tuning = params["tunings"][params["tuning"]] if params["layout"] == "tab" else None
        parts[instrument] = apply_score([dict(n) for n in notes], instrument=instrument,
                                        definition=cfg["instruments"][params["display_instrument"]], part_params=params,
                                        shared=shared, repeat_groups=[], tuning=tuning)
    parts["drums"]["drum_kit"] = cfg["parts"]["drums"]["kit"]
    return context, parts, guitar


CASES = {
    "single_bar_change": {"meter": [(4, 4)] * 6 + [(2, 4)] + [(4, 4)] * 7,
                          "chords": [("C", "maj"), ("A", "min"), ("F", "maj"), ("G", "maj")] * 3 + [("C", "maj"), ("G", "maj")],
                          "key": 0, "changes": {7: (2, 4), 8: (4, 4)}, "key_changes": {}},
    "section_change": {"meter": [(4, 4)] * 8 + [(3, 4)] * 8,
                       "chords": [("C", "maj"), ("A", "min"), ("F", "maj"), ("G", "maj")] * 4,
                       "key": 0, "changes": {9: (3, 4)}, "key_changes": {}},
    "six_eight": {"meter": [(4, 4)] * 8 + [(6, 8)] * 8,
                  "chords": [("C", "maj"), ("A", "min"), ("F", "maj"), ("G", "maj")] * 4,
                  "key": 0, "changes": {9: (6, 8)}, "key_changes": {}},
    "modulation": {"meter": [(4, 4)] * 24,
                   "chords": [("C", "maj"), ("F", "maj"), ("G", "7"), ("C", "maj")] * 3
                             + [("Ab", "maj"), ("Db", "maj"), ("Eb", "7"), ("Ab", "maj")] * 3,
                   "key": 0, "key_plan": [0] * 12 + [-4] * 12, "changes": {}, "key_changes": {13: -4}},
    "ii_v_chain": {"meter": [(4, 4)] * 24,
                   "chords": [("D", "min7"), ("G", "7"), ("C", "min7"), ("F", "7"), ("Bb", "min7"), ("Eb", "7"),
                              ("Ab", "min7"), ("Db", "7"), ("Gb", "min7"), ("B", "7"), ("E", "min7"), ("A", "7")] * 2,
                   "key": 0, "changes": {}, "key_changes": {}},
}


def run_case(name: str) -> dict:
    """Render a case, run the real pipeline over it, and return measured results beside the truth."""
    root = project_root()
    cfg = load_config(root, None, {})
    case = CASES[name]
    key_plan = case["key_plan"] if "key_plan" in case else [case["key"]] * len(case["meter"])
    context, parts, guitar_truth = build_case(case["meter"], case["chords"], key_plan, cfg)
    song_name = f"_synth_{name}"
    work = root / cfg["paths"]["outputs_root"] / "_synth_sources" / name
    shutil.rmtree(root / cfg["paths"]["outputs_root"] / song_name, ignore_errors=True)
    work.mkdir(parents=True, exist_ok=True)
    options = part_options(cfg)
    orders = {inst: cfg["instruments"][cfg["parts"][inst]["display_instrument"]]["score_order"] for inst in parts}
    atomic_write_text(work / "mix.musicxml", full_score(list(parts.values()), title=name, orders=orders, keep_tab=True,
                                                        options=options, percussion={"drums"}))
    guitar_doc = {**parts["guitar"], "show_chords": False, "show_tempo": True, "drop_tab": False}
    atomic_write_text(work / "guitar.musicxml", write_score([guitar_doc], name, options))
    for stem in ("mix", "guitar"):
        musescore_convert(root=root, cfg=cfg, song_dir=work, step=f"render_{stem}", source=work / f"{stem}.musicxml", target=work / f"{stem}.wav")

    song = Song.open(root, song_name, {}, False)
    pipeline.step_prepare(song, work / "mix.wav")
    pipeline.step_separate(song)
    pipeline.step_chords_raw(song)
    pipeline.step_context(song)
    pipeline.step_chords(song)
    measured = read_json(song.dir / "context.json")

    # Notes are judged on a clean render of the guitar alone: this tests transcription, clean, and timing logic.
    shutil.copy(work / "guitar.wav", song.dir / cfg["separate"]["stems_dir"] / "guitar.wav")
    run_part_analysis(song, "guitar", None)
    clean = read_json(song.dir / "parts/guitar/clean_notes.json")
    rows = sorted([*clean["kept"], *clean["inferred"]], key=lambda n: n["start_t"])
    quarter = 60.0 / BPM
    truth = (np.array([[n["abs_start"] / DIV * quarter, n["abs_end"] / DIV * quarter] for n in guitar_truth]),
             np.array([n["pitch"] for n in guitar_truth]))
    estimate = (np.array([[n["start_t"], n["end_t"]] for n in rows]), np.array([n["pitch"] for n in rows]))
    scores = note_f1(truth, estimate, cfg["evaluate"]["onset_tolerance"])

    true_starts = np.array([bar["start_t"] for bar in context["bars"]])
    found = [bar for bar in measured["bars"] if not bar["implicit"]]
    found_starts = np.array([bar["start_t"] for bar in found])
    error = float(np.max([np.min(np.abs(found_starts - t)) for t in true_starts]))
    result = {"name": name, "note_f1": scores, "true_bars": len(true_starts), "found_bars": len(found),
              "worst_bar_line_error": round(error, 3),
              "meters": [f"{b['time']['beats']}/{b['time']['beat_type']}" for b in found],
              "true_meters": [f"{n}/{d}" for n, d in case["meter"]],
              "meter_changes": [(c["bar"], c["time"], c["confidence"], c["reasons"]) for c in measured["meter_changes"]],
              "key_changes": [(c["bar"], c["fifths"]) for c in measured["key_changes"]],
              "true_key_changes": case["key_changes"], "initial_key": measured["initial_key"],
              "warnings": measured["warnings"]}
    out = root / cfg["paths"]["outputs_root"] / "_synth_sources" / f"{name}.result.json"
    out.write_text(json.dumps(result, indent=1, ensure_ascii=False))
    return result


__all__ = ["CASES", "build_case", "run_case"]
