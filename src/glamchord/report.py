"""S12: report.md, the human checklist for what to review (spec 15.2)."""
from __future__ import annotations

from collections import defaultdict
from pathlib import Path

from glamchord.jsonio import read_json
from glamchord.pitch import chord_pitch_classes
from glamchord.constants import HUNDRED, SEMITONES_PER_OCTAVE


def bar_flags(quantized: list[dict], chords: list[dict], bars: list[dict], params: dict) -> tuple[list, list]:
    """Bars with the highest low-confidence share and the highest share of notes outside the chord."""
    totals: dict[int, int] = defaultdict(int)
    low: dict[int, int] = defaultdict(int)
    outside: dict[int, int] = defaultdict(int)
    ordered = sorted(chords, key=lambda c: (c["bar"], c["tick"]))
    for note in quantized:
        totals[note["bar"]] += 1
        if note["confidence"] != "high":
            low[note["bar"]] += 1
        current = None
        for chord in ordered:
            if (chord["bar"], chord["tick"]) > (note["bar"], note["start_tick"]):
                break
            current = chord
        if current and note["pitch"] % SEMITONES_PER_OCTAVE not in chord_pitch_classes(current["root"], current["quality"]):
            outside[note["bar"]] += 1
    def worst(counter: dict[int, int]) -> list[tuple[int, float]]:
        rows = [(bar, counter[bar] / totals[bar]) for bar in totals if counter[bar] and totals[bar] >= params["min_notes_in_bar"]]
        return sorted(rows, key=lambda row: -row[1])[:params["top_bars"]]
    return worst(low), worst(outside)


def write_report(song_dir: Path, *, song_name: str, instruments: list[str], failed: dict[str, str], cfg: dict) -> str:
    context = read_json(song_dir / "context.json")
    selection = read_json(song_dir / "selection.json")
    chords_doc = read_json(song_dir / cfg["chords"]["file"])
    params = cfg["report"]
    key = context["initial_key"]
    lines = [f"# {song_name}: transcription report", "", "**This is a draft and needs human review.** "
             "Fingering assumes the configured tuning. Claude cannot hear audio: judgements here come from numbers.", ""]
    lines += ["## Whole song", "",
              f"- Tempo: {context['tempo_stability']['median_bpm']} BPM (bar-to-bar std {context['tempo_stability']['bar_bpm_std']})",
              f"- Initial key: {key['tonic']} {key['mode']} (signature {key['fifths']}, confidence {key['confidence']})",
              f"- Tuning offset: {context['tuning_offset_cents']} cents", f"- Bars: {len(context['bars'])}",
              f"- Chords refined with bass: {'yes' if chords_doc['refined'] else 'no'}"]
    lines.append("- Meter changes: " + ("none" if not context["meter_changes"] else ""))
    for change in context["meter_changes"]:
        lines.append(f"  - Bar {change['bar']} ({change['start_t']:.2f}s): {change['time']['beats']}/{change['time']['beat_type']}, "
                     f"confidence {change['confidence']}, {change['source']}, because: {'; '.join(change['reasons']) or 'bar-line fit only'}")
    lines.append("- Key changes: " + ("none" if not context["key_changes"] else ""))
    for change in context["key_changes"]:
        lines.append(f"  - Bar {change['bar']} ({change['start_t']:.2f}s): {change['name']} (signature {change['fifths']}), "
                     f"confidence {change['confidence']}, {change['source']}, because: {'; '.join(change['reasons'])}")
    if context["warnings"]:
        lines += ["", "### Warnings", ""] + [f"- {w}" for w in context["warnings"]]
    if "notes" in chords_doc and chords_doc["notes"]:
        lines += ["", "### Chord refinement notes", ""] + [f"- {n}" for n in chords_doc["notes"]]

    lines += ["", "## Stems", ""]
    for stem, row in selection["stems"].items():
        lines.append(f"- **{stem}**: {'kept' if row['valid'] else 'skipped'}. {row['reason']}")
    if failed:
        lines += ["", "## FAILED PARTS", ""] + [f"- **{inst}** failed and is missing from the full score: {why}" for inst, why in failed.items()]

    for inst in instruments:
        part_path = song_dir / "parts" / inst
        part = read_json(part_path / "report.json")
        quantized = read_json(part_path / "quantized.json")["notes"]
        stats = part["stats"]
        name = read_json(part_path / "score_part.json")["part_name"]
        lines += ["", f"## {inst} ({name})", ""]
        removed = ", ".join(f"{k} {stats[k]}" for k in params["drop_reasons"] if k in stats and stats[k])
        lines.append(f"- Raw notes {stats['raw']}; removed: {removed or 'none'}; kept {stats['kept']}; inferred {stats['inferred']}")
        is_percussion = inst in params["percussion_parts"]
        if is_percussion:
            lines.append("- Confidence: not available. The drum tool gives every hit the same strength, so all hits are drawn black; "
                         "black does not mean checked here. Listen for wrong drum types, especially toms and hi-hats.")
        else:
            lines.append("- Confidence: " + ", ".join(f"{k} {v}" for k, v in sorted(part["confidence"].items())))
        lines.append(f"- Timing offset removed: {part['offset_seconds'] * params['milliseconds_per_second']:.0f} ms; repeat groups: {part['repeat_groups']}")
        if part["unplayable"]:
            lines.append("- Unplayable notes (usually a transcription error): " + ", ".join(
                f"bar {u['bar']} tick {u['tick']} pitch {u['pitch']}" for u in part["unplayable"][:params["top_list"]]))
        if part["template_missing"]:
            lines.append(f"- Template notes not added for lack of evidence: {len(part['template_missing'])}")
        if part["below_range"] or part["above_range"]:
            lines.append(f"- Outside the written range: {part['below_range']} below, {part['above_range']} above")
        if inst == params["melody_part"]:
            shift = part["octave_shift"]
            outcome = ("raised one octave, so the synthesized audio sounds an octave above the singer" if shift
                       else "not triggered, pitches are as sung")
            lines.append(f"- This line is the vocal melody written for violin. Octave rule: {outcome}.")
        low, outside = bar_flags(quantized, chords_doc["chords"], context["bars"], params)
        if low and not is_percussion:
            lines.append("- **Review first** (share not high-confidence): " + ", ".join(f"bar {b} ({s * HUNDRED:.0f}%)" for b, s in low))
        if outside and not is_percussion:
            lines.append("- Notes outside the chord (reported, not changed): " + ", ".join(f"bar {b} ({s * HUNDRED:.0f}%)" for b, s in outside))
        lines.append(f"- Synthesized audio: `parts/{inst}/part.wav`")
        lines.append(f"- Separated audio from the recording: `parts/{inst}/{cfg['notation']['stem_copy_file']}`")
    lines += ["", "## Full score", "", "- Score: `score/full.mscz`", "- Synthesized audio: `score/full.wav`",
              "- The full score is always rebuilt from the program's score data. Edits you make in `edited/` are not read in v1.", ""]
    return "\n".join(lines)
