"""Command-line entry. Option defaults mean "not specified"; values come from configuration."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

from glamchord import pipeline
from glamchord.config import ConfigError, project_root
from glamchord.constants import EXIT_FAILED, EXIT_OK, EXIT_TOOL_MISSING, EXIT_USAGE
from glamchord.jsonio import read_json
from glamchord.manifest import Manifest, MissingInput
from glamchord.parts.runner import STEP_ORDER, run_part_analysis, run_part_score
from glamchord.song import Song
from glamchord.tools import GpuUnavailable, ToolFailed, ToolMissing

RUN_STEPS = ["prepare", "separate", "chords-raw", "context", "chords", "select", "parts", "chord-refine", "notate", "merge", "report"]
SONG_STEPS = {"separate": pipeline.step_separate, "chords-raw": pipeline.step_chords_raw,
              "context": pipeline.step_context, "chords": pipeline.step_chords}
MERGE_HELP = "Build score/full.mscz from program data. Edits you made in edited/ are not read in v1."
HANDLED = (ToolFailed, ToolMissing, MissingInput, FileNotFoundError, ValueError, KeyError)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="glamchord", description="Audio or video in, editable MuseScore scores out.")
    sub = parser.add_subparsers(dest="command", required=True)

    run = sub.add_parser("run", help="run the whole pipeline")
    run.add_argument("input", type=Path)
    run.add_argument("--name")
    run.add_argument("--instruments", help="comma-separated, overrides automatic selection")
    run.add_argument("--from", dest="from_step", choices=RUN_STEPS)
    run.add_argument("--to", choices=RUN_STEPS)
    run.add_argument("--force", action="store_true")
    run.add_argument("--guitar-tuning")
    run.add_argument("--no-score-tab", action="store_true")
    run.add_argument("--no-confidence-colors", action="store_true")

    prepare = sub.add_parser("prepare")
    prepare.add_argument("input", type=Path)
    prepare.add_argument("--name")
    prepare.add_argument("--force", action="store_true")
    for name in SONG_STEPS:
        step = sub.add_parser(name)
        step.add_argument("song")
        step.add_argument("--force", action="store_true")
    select = sub.add_parser("select")
    select.add_argument("song")
    select.add_argument("--instruments")
    select.add_argument("--force", action="store_true")

    part = sub.add_parser("part", help="run one instrument's steps")
    part.add_argument("song")
    part.add_argument("instrument")
    part.add_argument("--from", dest="from_step", choices=STEP_ORDER)
    part.add_argument("--force", action="store_true")
    part.add_argument("--guitar-tuning")
    part.add_argument("--no-confidence-colors", action="store_true")

    refine = sub.add_parser("chord-refine")
    refine.add_argument("song")
    refine.add_argument("--force", action="store_true")

    merge = sub.add_parser("merge", help=MERGE_HELP, description=MERGE_HELP)
    merge.add_argument("song")
    merge.add_argument("--no-score-tab", action="store_true")
    merge.add_argument("--no-confidence-colors", action="store_true")
    merge.add_argument("--force", action="store_true")

    report = sub.add_parser("report")
    report.add_argument("song")
    status = sub.add_parser("status")
    status.add_argument("song")
    evaluate = sub.add_parser("eval", help="score the result against reference MIDI files named <instrument>.mid")
    evaluate.add_argument("song")
    evaluate.add_argument("--reference", type=Path, required=True)
    sub.add_parser("doctor", help="check tools, environments, and paths")
    return parser


def _overrides(args) -> dict:
    """Only options the user actually set become overrides."""
    overrides: dict = {}
    if getattr(args, "guitar_tuning", None):
        overrides.setdefault("parts", {}).setdefault("guitar", {})["tuning"] = args.guitar_tuning
    if getattr(args, "no_score_tab", False):
        overrides.setdefault("merge", {})["keep_tab"] = False
    if getattr(args, "no_confidence_colors", False):
        overrides.setdefault("notation", {})["confidence_colors"] = False
    return overrides


def _song(args, root: Path) -> Song:
    name = args.song if hasattr(args, "song") else (args.name or args.input.stem)
    return Song.open(root, name, _overrides(args), getattr(args, "force", False))


def _instrument_list(text: str | None, cfg: dict) -> list[str] | None:
    if not text:
        return None
    names = [item.strip() for item in text.split(",") if item.strip()]
    unknown = [name for name in names if name not in cfg["parts"]]
    if unknown:
        raise ConfigError(f"unknown instruments: {unknown}; known: {sorted(cfg['parts'])}")
    return names


def _selected(song: Song) -> list[str]:
    """Selected stems; a stem split into two players is still listed once (its analysis does the split)."""
    chosen = read_json(song.dir / "selection.json")["instruments"]
    return [name for name in chosen if name in song.cfg["parts"]]


def _scored(song: Song) -> list[str]:
    """The parts that get a score: split stems are replaced by their derived parts."""
    from glamchord.parts.stereo_split import expand
    return expand(song, _selected(song))


def _finished(song: Song) -> tuple[list[str], dict[str, str]]:
    """Selected instruments that have a score, and the rest with the reason they are missing."""
    done, failed = [], {}
    for name in _scored(song):
        if (song.dir / "parts" / name / "score_part.json").exists():
            done.append(name)
        else:
            failed[name] = f"没有谱面数据，请运行：glamchord part {song.name} {name}"
    return done, failed


def _for_each_part(song: Song, instruments: list[str], failed: dict[str, str], action) -> None:
    """One failed instrument must not stop the others (spec 15.1)."""
    for instrument in instruments:
        if instrument in failed:
            continue
        try:
            action(song, instrument, None)
        except HANDLED as error:  # GpuUnavailable is not in HANDLED: it stops the whole run
            failed[instrument] = str(error)
            print(f"[failed] {instrument}: {error}", file=sys.stderr, flush=True)


def cmd_run(args, root: Path) -> int:
    song = _song(args, root)
    forced = _instrument_list(args.instruments, song.cfg)
    failed: dict[str, str] = {}

    def working() -> list[str]:
        return [name for name in _scored(song) if name not in failed]

    steps = {
        "prepare": lambda: pipeline.step_prepare(song, args.input),
        "separate": lambda: pipeline.step_separate(song),
        "chords-raw": lambda: pipeline.step_chords_raw(song),
        "context": lambda: pipeline.step_context(song),
        "chords": lambda: pipeline.step_chords(song),
        "select": lambda: pipeline.step_select(song, forced),
        "parts": lambda: _for_each_part(song, _selected(song), failed, run_part_analysis),
        "chord-refine": lambda: pipeline.step_chord_refine(song),
        "notate": lambda: _for_each_part(song, _scored(song), failed, run_part_score),
        "merge": lambda: pipeline.step_merge(song, working()) if working() else None,
        "report": lambda: pipeline.step_report(song, working(), failed),
    }
    first = RUN_STEPS.index(args.from_step) if args.from_step else 0
    last = RUN_STEPS.index(args.to) if args.to else len(RUN_STEPS) - 1
    for name in RUN_STEPS[first:last + 1]:
        steps[name]()
    return EXIT_FAILED if failed else EXIT_OK


def cmd_part(args, root: Path) -> int:
    song = _song(args, root)
    if args.instrument not in song.cfg["parts"]:
        raise ConfigError(f"unknown instrument {args.instrument}")
    run_part_analysis(song, args.instrument, args.from_step)
    run_part_score(song, args.instrument, args.from_step)
    return EXIT_OK


def cmd_status(args, root: Path) -> int:
    song = _song(args, root)
    for name, step in Manifest(song.dir).steps.items():
        print(f"{step['status']:8} {name}  {step['finished_at'] or ''}")
    return EXIT_OK


def cmd_doctor(root: Path) -> int:
    from glamchord.doctor import run_doctor
    rows = run_doctor(root)
    for name, ok, detail in rows:
        print(f"{'ok  ' if ok else 'FAIL'} {name:24} {detail}")
    return EXIT_OK if all(ok for _, ok, _ in rows) else EXIT_TOOL_MISSING


def cmd_eval(args, root: Path) -> int:
    from glamchord.evaluate import evaluate_song
    song = _song(args, root)
    for instrument, scores in evaluate_song(song, args.reference).items():
        print(instrument, scores)
    return EXIT_OK


def dispatch(args, root: Path) -> int:
    command = args.command
    if command == "run":
        return cmd_run(args, root)
    if command == "part":
        return cmd_part(args, root)
    if command == "status":
        return cmd_status(args, root)
    if command == "doctor":
        return cmd_doctor(root)
    if command == "eval":
        return cmd_eval(args, root)
    if command == "prepare":
        pipeline.step_prepare(_song(args, root), args.input)
    elif command == "select":
        song = _song(args, root)
        pipeline.step_select(song, _instrument_list(args.instruments, song.cfg))
    elif command == "chord-refine":
        pipeline.step_chord_refine(_song(args, root))
    elif command == "merge":
        song = _song(args, root)
        pipeline.step_merge(song, _finished(song)[0])
    elif command == "report":
        song = _song(args, root)
        pipeline.step_report(song, *_finished(song))
    else:
        SONG_STEPS[command](_song(args, root))
    return EXIT_OK


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    root = project_root()
    try:
        return dispatch(args, root)
    except ConfigError as error:
        print(f"Configuration error: {error}", file=sys.stderr)
        return EXIT_USAGE
    except ToolMissing as error:
        print(f"Missing tool: {error}", file=sys.stderr)
        return EXIT_TOOL_MISSING
    except GpuUnavailable as error:
        print(f"GPU unavailable: {error}", file=sys.stderr)
        return EXIT_FAILED
    except HANDLED as error:
        print(f"Failed: {error}", file=sys.stderr)
        return EXIT_FAILED


if __name__ == "__main__":
    raise SystemExit(main())
