"""One instrument's steps: S6 transcribe, S7 clean, S8 quantize, S9 notate, plus rendering."""
from __future__ import annotations

import os
import shutil

import numpy as np

from glamchord.clean import ActivationEvidence, clean_notes
from glamchord.jsonio import atomic_write_text, read_json, write_json
from glamchord.musicxml import write_score
from glamchord.notation.score import ScoreContext, apply_score
from glamchord.parts.stereo_split import run_split, split_result
from glamchord.parts.transcribe import part_dir, transcribe
from glamchord.quantize import quantize_notes
from glamchord.song import Song
from glamchord.tools import musescore_convert, silence_chord_symbols

STEP_ORDER = ["transcribe", "clean", "quantize", "notate"]
# What notate and render write for a part (removed when a split stem is scored as its derived parts).
SCORE_OUTPUTS = ["score_part.json", "part.musicxml", "report.json", "part.mscz", "part.pdf", "part.wav"]


def definition_of(song: Song, instrument: str) -> dict:
    return song.cfg["instruments"][song.cfg["parts"][instrument]["display_instrument"]]


def tuning_of(song: Song, instrument: str) -> list[int] | None:
    params = song.cfg["parts"][instrument]
    if params["layout"] != "tab":
        return None
    return params["tunings"][params["tuning"]]


def _load_evidence(song: Song, instrument: str) -> ActivationEvidence | None:
    params = song.cfg["clean"][instrument]["evidence"]
    path = part_dir(song, instrument) / "tool_output" / params["file"]
    if not params["enabled"] or not path.exists():
        return None
    with np.load(path) as data:
        return ActivationEvidence(data[params["array"]], params["frames_per_second"], params["lowest_midi"])


def _forced(song: Song, step: str, from_step: str | None) -> bool:
    if song.force:
        return True
    return from_step is not None and STEP_ORDER.index(step) >= STEP_ORDER.index(from_step)


def step_stem_copy(song: Song, instrument: str) -> None:
    """Keep this part's separated audio next to its score, as an independent copy."""
    stem = f"{song.cfg['separate']['stems_dir']}/{song.cfg['parts'][instrument]['stem']}.wav"
    name = song.cfg["notation"]["stem_copy_file"]
    target = part_dir(song, instrument) / name

    def action() -> str:
        target.parent.mkdir(parents=True, exist_ok=True)
        tmp = target.with_name(target.name + ".part")
        shutil.copyfile(song.dir / stem, tmp)
        os.replace(tmp, target)
        return "copy"

    song.manifest.run(f"parts.{instrument}.stem", inputs=[stem], outputs=[f"parts/{instrument}/{name}"], cfg=song.cfg,
                      sections=["notation.stem_copy_file", f"parts.{instrument}.stem"], force=song.force, action=action)


def step_transcribe(song: Song, instrument: str, from_step: str | None) -> None:
    stem = f"{song.cfg['separate']['stems_dir']}/{song.cfg['parts'][instrument]['stem']}.wav"
    song.manifest.run(f"parts.{instrument}.transcribe", inputs=[stem], outputs=[f"parts/{instrument}/raw_notes.json"],
                      cfg=song.cfg, sections=[f"parts.{instrument}.tool", f"parts.{instrument}.tool_params"],
                      force=_forced(song, "transcribe", from_step), action=lambda: transcribe(song, instrument))


def step_clean(song: Song, instrument: str, from_step: str | None) -> None:
    out = part_dir(song, instrument)

    def action() -> str:
        definition = definition_of(song, instrument)
        instrument_range = song.cfg["clean"][instrument]["input_range"] or definition["range"]
        data = clean_notes(read_json(out / "raw_notes.json"), read_json(song.dir / "context.json"),
                           song.cfg["clean"][instrument], instrument_range, _load_evidence(song, instrument))
        write_json(out / "clean_notes.json", data)
        return "clean"

    song.manifest.run(f"parts.{instrument}.clean", inputs=[f"parts/{instrument}/raw_notes.json", "context.json"],
                      outputs=[f"parts/{instrument}/clean_notes.json"], cfg=song.cfg,
                      sections=[f"clean.{instrument}", f"parts.{instrument}.display_instrument",
                                f"instruments.{song.cfg['parts'][instrument]['display_instrument']}"],
                      force=_forced(song, "clean", from_step), action=action)


def step_quantize(song: Song, instrument: str, from_step: str | None) -> None:
    out = part_dir(song, instrument)

    def action() -> str:
        params = {**song.cfg["quantize"][instrument], "divisions": song.cfg["score"]["divisions"]}
        write_json(out / "quantized.json", quantize_notes(read_json(out / "clean_notes.json"),
                                                          read_json(song.dir / "context.json"), params))
        return "quantize"

    song.manifest.run(f"parts.{instrument}.quantize", inputs=[f"parts/{instrument}/clean_notes.json", "context.json"],
                      outputs=[f"parts/{instrument}/quantized.json"], cfg=song.cfg,
                      sections=[f"quantize.{instrument}", "score"], force=_forced(song, "quantize", from_step), action=action)


def part_options(cfg: dict) -> dict:
    notation = cfg["notation"]
    return {"divisions": cfg["score"]["divisions"], "clefs": notation["clefs"],
            "colors": notation["colors"] if notation["confidence_colors"] else None,
            "compound": notation["compound_tempo"]}


def step_notate(song: Song, instrument: str, from_step: str | None) -> None:
    out = part_dir(song, instrument)
    chords_file = song.cfg["chords"]["file"]

    def action() -> str:
        cfg = song.cfg
        context = read_json(song.dir / "context.json")
        chords = read_json(song.dir / chords_file)["chords"]
        part_params = cfg["parts"][instrument]
        quantized = read_json(out / "quantized.json")["notes"]
        if part_params["layout"] == "percussion":
            kit = {entry["midi"]: entry for entry in part_params["kit"]}
            for note in quantized:
                note["drum"] = kit[note["pitch"]]
        shared = ScoreContext(context=context, chords=chords, divisions=cfg["score"]["divisions"], params=cfg["notation"])
        score = apply_score(quantized, instrument=instrument, definition=definition_of(song, instrument),
                            part_params=part_params, shared=shared,
                            repeat_groups=read_json(out / "clean_notes.json")["repeat_groups"],
                            tuning=tuning_of(song, instrument))
        if part_params["layout"] == "percussion":
            score["drum_kit"] = part_params["kit"]
        write_json(out / "score_part.json", score)
        single = {**score, "show_chords": part_params["show_chords"], "show_tempo": True, "drop_tab": False}
        atomic_write_text(out / "part.musicxml", write_score([single], f"{song.name} - {score['part_name']}", part_options(cfg)))
        write_json(out / "report.json", _part_report(out, score))
        return "notate"

    song.manifest.run(f"parts.{instrument}.notate",
                      inputs=[f"parts/{instrument}/quantized.json", f"parts/{instrument}/clean_notes.json", "context.json", chords_file],
                      outputs=[f"parts/{instrument}/score_part.json", f"parts/{instrument}/part.musicxml"], cfg=song.cfg,
                      sections=[f"parts.{instrument}", "notation", "score",
                                f"instruments.{song.cfg['parts'][instrument]['display_instrument']}"],
                      force=_forced(song, "notate", from_step), action=action)


def _part_report(out, score: dict) -> dict:
    clean = read_json(out / "clean_notes.json")
    counts: dict[str, int] = {}
    for row in [*clean["kept"], *clean["inferred"]]:
        counts[row["confidence"]] = counts[row["confidence"]] + 1 if row["confidence"] in counts else 1
    return {"instrument": score["instrument"], "stats": clean["stats"], "confidence": counts,
            "offset_seconds": clean["offset_seconds"], "repeat_groups": len(clean["repeat_groups"]),
            "template_missing": clean["template_missing"], **score["report"]}


def step_render(song: Song, instrument: str) -> None:
    out = f"parts/{instrument}"
    outputs = [f"{out}/part.mscz", f"{out}/part.pdf", f"{out}/part.wav"]

    def action() -> str:
        render_outputs(song, song.dir / out / "part.musicxml", [song.dir / rel for rel in outputs], f"parts.{instrument}.render")
        return song.cfg["tools"]["musescore"]["app_id"]

    song.manifest.run(f"parts.{instrument}.render", inputs=[f"{out}/part.musicxml"], outputs=outputs, cfg=song.cfg,
                      sections=["tools.musescore", "notation.chord_playback"], force=song.force, action=action)


def render_outputs(song: Song, source, targets: list, step: str) -> None:
    """The .mscz comes from MusicXML; other formats come from the .mscz, as a user would export them."""
    mscz, *others = targets
    musescore_convert(root=song.root, cfg=song.cfg, song_dir=song.dir, step=step, source=source, target=mscz)
    if not song.cfg["notation"]["chord_playback"]:
        silence_chord_symbols(mscz)
    for target in others:
        musescore_convert(root=song.root, cfg=song.cfg, song_dir=song.dir, step=step, source=mscz, target=target)


def step_split(song: Song, instrument: str, from_step: str | None) -> None:
    """Stereo split of a stem shared by two players; the derived parts get their raw notes here."""
    params = song.cfg["parts"][instrument]
    stem = f"{song.cfg['separate']['stems_dir']}/{params['stem']}.wav"
    song.manifest.run(f"parts.{instrument}.split", inputs=[stem, f"parts/{instrument}/raw_notes.json", "context.json"],
                      outputs=[f"parts/{instrument}/split/split.json"], cfg=song.cfg,
                      sections=[f"stereo_split.{instrument}", f"parts.{instrument}.tool", f"parts.{instrument}.tool_params"],
                      force=_forced(song, "transcribe", from_step), action=lambda: str(run_split(song, instrument)))


def run_part_analysis(song: Song, instrument: str, from_step: str | None) -> None:
    """Derived parts of a stereo split get their raw notes from the split, not from their own transcription."""
    step_stem_copy(song, instrument)
    if "split_from" not in song.cfg["parts"][instrument]:
        step_transcribe(song, instrument, from_step)
    step_clean(song, instrument, from_step)
    step_quantize(song, instrument, from_step)
    splits = song.cfg["stereo_split"]
    if instrument in splits and splits[instrument]["enabled"]:
        step_split(song, instrument, from_step)
        result = split_result(song, instrument)
        if result and result["split"]:
            remove_score_outputs(song, instrument)
            for name in result["parts"]:
                run_part_analysis(song, name, from_step)



def remove_score_outputs(song: Song, instrument: str) -> list[str]:
    """A split stem is scored as its derived parts; its own earlier score files would look like a third part.

    Transcription, cleaning and the split itself stay: the derived parts are built from them.
    """
    removed = []
    for name in SCORE_OUTPUTS:
        path = part_dir(song, instrument) / name
        if path.exists():
            path.unlink()
            removed.append(name)
    if removed:
        print(f"[clean] parts/{instrument}: removed {', '.join(removed)} (scored as split parts)", flush=True)
    return removed


def run_part_score(song: Song, instrument: str, from_step: str | None) -> None:
    step_notate(song, instrument, from_step)
    step_render(song, instrument)
