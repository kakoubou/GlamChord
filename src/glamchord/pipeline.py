"""Whole-song steps S1-S4, wired through the manifest cache."""
from __future__ import annotations

from pathlib import Path

import yaml

from glamchord import chords as chordmod
from glamchord import media
from glamchord.constants import SCHEMA_VERSION
from glamchord.jsonio import read_json, write_json
from glamchord.select import decide, max_mix_share, max_window_rms
from glamchord.song import Song
from glamchord.tools import run_adapter


BS_ROFORMER = "bs-roformer"


def _stems(song: Song) -> list[str]:
    params = song.cfg["separate"]
    return [f"{params['stems_dir']}/{name}.wav" for name in params["sources"]]


def _extra_names(song: Song) -> list[str]:
    """Stem names written by the enabled extra separators (`separate.extra`)."""
    return [name for spec in song.cfg["separate"]["extra"].values() if spec["enabled"] for name in spec["keep"].values()]


def _all_stem_names(song: Song) -> list[str]:
    return [*song.cfg["separate"]["sources"], *_extra_names(song)]


def step_prepare(song: Song, source: Path) -> None:
    params = song.cfg["prepare"]
    audio = params["audio_file"]
    if not source.exists():
        raise FileNotFoundError(f"input file not found: {source}")
    # The input's content, not its path, decides reruns: a light fingerprint is the path, size, and mtime.
    fingerprint = song.dir / "logs/source_fingerprint.txt"
    fingerprint.parent.mkdir(parents=True, exist_ok=True)
    stat = source.stat()
    text = f"{source.resolve()}|{stat.st_size}|{stat.st_mtime_ns}\n"
    if not fingerprint.exists() or fingerprint.read_text() != text:
        fingerprint.write_text(text)
    song.manifest.run("prepare", inputs=["logs/source_fingerprint.txt"], outputs=[audio, params["source_file"]],
                      cfg=song.cfg, sections=["prepare"], force=song.force,
                      action=lambda: media.prepare(source, song.dir, song.root, params))


def _separate_bs_roformer(song: Song, settings: dict, keep: dict, step: str) -> str:
    """The model's YAML uses python tuples, so read it here; adapters take JSON only (spec 5.3)."""
    params = song.cfg["separate"]
    loader = type("TupleLoader", (yaml.SafeLoader,), {})
    loader.add_constructor("tag:yaml.org,2002:python/tuple", lambda load, node: load.construct_sequence(node))
    with (song.root / settings["model_config"]).open(encoding="utf-8") as handle:
        model_config = yaml.load(handle, Loader=loader)
    instruments = model_config["training"]["instruments"]
    run_adapter(root=song.root, cfg=song.cfg, song_dir=song.dir, step=step, env_name="bs-roformer",
                adapter="bs_roformer_separate.py", params={
                    "code_path": str(song.root / settings["code_path"]), "weights": str(song.root / settings["weights"]),
                    "input": str(song.dir / song.cfg["prepare"]["audio_file"]), "out_dir": str(song.dir / params["stems_dir"]),
                    "model": model_config["model"], "instruments": instruments,
                    "keep": {name: name for name in instruments} if keep is None else keep,
                    "sample_rate": model_config["audio"]["sample_rate"], "chunk_size": model_config["audio"]["chunk_size"],
                    "num_overlap": settings["num_overlap"], "fade_divisor": settings["fade_divisor"],
                    "batch_size": settings["batch_size"], "use_amp": settings["use_amp"], "device": settings["device"],
                    "seed": params["seed"]})
    return settings["version"]


def step_separate(song: Song) -> None:
    params = song.cfg["separate"]
    audio = song.cfg["prepare"]["audio_file"]

    def action() -> str:
        if params["tool"] == BS_ROFORMER:
            return _separate_bs_roformer(song, params["bs_roformer"], None, "separate")
        run_adapter(root=song.root, cfg=song.cfg, song_dir=song.dir, step="separate", env_name="uvr",
                    adapter="demucs_separate.py", params={
                        "uvr_path": str(song.root / params["uvr_path"]), "weights": str(song.root / params["weights"]),
                        "input": str(song.dir / audio), "out_dir": str(song.dir / params["stems_dir"]),
                        "shifts": params["shifts"], "overlap": params["overlap"], "split": params["split"],
                        "device": params["device"], "seed": params["seed"]})
        return params["version"]

    song.manifest.run("separate", inputs=[audio], outputs=_stems(song), cfg=song.cfg,
                      sections=[f"separate.{key}" for key in params if key != "extra"],
                      force=song.force, action=action)
    for name, spec in params["extra"].items():
        if spec["enabled"]:
            step = f"separate.{name}"
            song.manifest.run(step, inputs=[audio], outputs=[f"{params['stems_dir']}/{stem}.wav" for stem in spec["keep"].values()],
                              cfg=song.cfg, sections=[f"separate.extra.{name}", "separate.stems_dir", "separate.seed"],
                              force=song.force, action=lambda spec=spec, step=step: _separate_bs_roformer(song, spec, spec["keep"], step))


def step_chords_raw(song: Song) -> None:
    audio = song.cfg["prepare"]["audio_file"]
    output = song.cfg["chords"]["raw_file"]
    song.manifest.run("chords-raw", inputs=[audio], outputs=[output], cfg=song.cfg, sections=["tools.btc"],
                      force=song.force, action=lambda: chordmod.run_btc(
                          root=song.root, cfg=song.cfg, song_dir=song.dir, audio=song.dir / audio, output=song.dir / output))


def step_beats(song: Song) -> None:
    """Beat tracking is cached by itself so that meter or key tuning does not rerun the model."""
    from glamchord.context.beats import track_beats
    params = song.cfg["context"]
    audio = song.cfg["prepare"]["audio_file"]
    raw = params["beats"]["raw_file"]
    song.manifest.run("context.beats", inputs=[audio], outputs=[raw], cfg=song.cfg,
                      sections=["context.beats.checkpoint", "context.beats.dbn", "context.beats.device", "context.beats.min_beats", "context.fallback_grid"], force=song.force,
                      action=lambda: track_beats(song))


def step_context(song: Song) -> None:
    from glamchord.context.build import build_context, load_overrides
    step_beats(song)
    params = song.cfg["context"]
    audio = song.cfg["prepare"]["audio_file"]
    raw = params["beats"]["raw_file"]
    lab = song.cfg["chords"]["raw_file"]
    overrides_name = song.cfg["paths"]["overrides"]

    def action() -> str:
        data = build_context(mix_path=song.dir / audio, stems_dir=song.dir / song.cfg["separate"]["stems_dir"],
                             lab_path=song.dir / lab, beats_raw=read_json(song.dir / raw),
                             overrides=load_overrides(song.dir / overrides_name), cfg=song.cfg)
        write_json(song.dir / "context.json", data)
        return params["tool"]

    song.manifest.run("context", inputs=[audio, raw, lab, *_stems(song)], optional_inputs=[overrides_name],
                      outputs=["context.json"], cfg=song.cfg,
                      sections=["context.analysis", "context.first_sound", "context.bars", "context.meter",
                                "context.tempo", "context.key", "context.tuning", "context.beats.regularize", "score"],
                      force=song.force, action=action)


def step_chords(song: Song) -> None:
    params = song.cfg["chords"]

    def action() -> str:
        context = read_json(song.dir / "context.json")
        rows = chordmod.parse_lab(song.dir / params["raw_file"])
        chords = chordmod.clean_chords(rows, context, params, song.cfg["score"]["divisions"])
        doc = {"source": "btc", "refined": False, "chords": chords}
        write_json(song.dir / params["refine"]["unrefined_file"], doc)
        write_json(song.dir / params["file"], doc)
        return f"schema {SCHEMA_VERSION}"

    song.manifest.run("chords", inputs=[params["raw_file"], "context.json"],
                      outputs=[params["file"], params["refine"]["unrefined_file"]], cfg=song.cfg,
                      sections=["chords.raw_file", "chords.file", "chords.min_beats", "chords.snap_half_beat", "chords.tick_grid",
                                "chords.medium_confidence_min_beats", "chords.refine.unrefined_file", "score"],
                      force=song.force, action=action)


def step_select(song: Song, forced: list[str] | None) -> None:
    params = song.cfg["select"]
    stems = song.cfg["separate"]

    def action() -> str:
        paths = {name: song.dir / stems["stems_dir"] / f"{name}.wav" for name in _all_stem_names(song)}
        mix = song.dir / song.cfg["prepare"]["audio_file"]
        levels = {name: max_window_rms(path, params["window_seconds"]) for name, path in paths.items()}
        shares = {name: max_mix_share(path, mix, params["window_seconds"], params["mix_floor_ratio"])
                  for name, path in paths.items()}
        write_json(song.dir / "selection.json", decide(levels, params, forced, shares))
        return "select"

    marker = song.dir / "logs" / "instruments_request.txt"
    marker.parent.mkdir(parents=True, exist_ok=True)
    marker.write_text(",".join(forced) if forced else "auto")
    extra = [f"{stems['stems_dir']}/{name}.wav" for name in _extra_names(song)]
    song.manifest.run("select", inputs=[*_stems(song), *extra, song.cfg["prepare"]["audio_file"], "logs/instruments_request.txt"], outputs=["selection.json"], cfg=song.cfg,
                      sections=["select"], force=song.force, action=action)


def step_chord_refine(song: Song, instruments: list[str]) -> None:
    """S10: bass inversions and boundaries (from the bass part), then the review by the user's chord rules
    (from every part's quantized notes). Only rewrites the chord layer, starting each time from the
    unrefined chords so that turning either off takes effect."""
    from glamchord.chord_review import review_chords
    params = song.cfg["chords"]
    refine, review = params["refine"], params["review"]
    base = refine["unrefined_file"]
    bass_clean = "parts/bass/clean_notes.json"
    use_bass = refine["enabled"] and (song.dir / bass_clean).exists()
    quantized = {name: f"parts/{name}/quantized.json" for name in instruments
                 if review["enabled"] and (song.dir / "parts" / name / "quantized.json").exists()}

    def action() -> str:
        doc = read_json(song.dir / base)
        context = read_json(song.dir / "context.json")
        chords, notes = doc["chords"], []
        if use_bass:
            chords, notes = chordmod.refine_with_bass(chords, read_json(song.dir / bass_clean)["kept"], context, refine)
        out = {"source": doc["source"], "refined": use_bass, "chords": chords, "notes": notes}
        if review["enabled"]:
            parts = {name: read_json(song.dir / rel)["notes"] for name, rel in quantized.items()}
            out["chords"], out["review"] = review_chords(chords, parts, context, review)
        write_json(song.dir / params["file"], out)
        return "refine+review" if review["enabled"] else "refine"

    song.manifest.run("chord-refine", inputs=[base, "context.json", *([bass_clean] if use_bass else []), *quantized.values()],
                      outputs=[params["file"]], cfg=song.cfg, sections=["chords.refine", "chords.review", "score"],
                      force=song.force, action=action)


def step_merge(song: Song, instruments: list[str]) -> None:
    """S11: from score_part.json only, so this takes seconds."""
    from glamchord.jsonio import atomic_write_text
    from glamchord.merge import full_score
    from glamchord.parts.runner import part_options, render_outputs
    params = song.cfg["merge"]
    score_dir = params["score_dir"]
    inputs = [f"parts/{inst}/score_part.json" for inst in instruments]
    xml = f"{score_dir}/full.musicxml"

    def build() -> str:
        cfg = song.cfg
        parts = [read_json(song.dir / rel) for rel in inputs]
        for part in parts:
            if part["instrument"] == "drums" and "drum_kit" not in part:
                part["drum_kit"] = cfg["parts"]["drums"]["kit"]
        orders = {inst: cfg["instruments"][cfg["parts"][inst]["display_instrument"]]["score_order"] for inst in instruments}
        percussion = {inst for inst in instruments if cfg["parts"][inst]["layout"] == "percussion"}
        atomic_write_text(song.dir / xml, full_score(parts, title=song.title, orders=orders, keep_tab=params["keep_tab"],
                                                     options=part_options(cfg), percussion=percussion))
        return "merge"

    song.manifest.run("merge", inputs=inputs, outputs=[xml], cfg=song.cfg, sections=["merge", "notation", "score"],
                      force=song.force, action=build)
    outputs = [f"{score_dir}/full.mscz", f"{score_dir}/full.pdf", f"{score_dir}/full.wav"]

    def render() -> str:
        render_outputs(song, song.dir / xml, [song.dir / rel for rel in outputs], "merge.render")
        return song.cfg["tools"]["musescore"]["app_id"]

    song.manifest.run("merge.render", inputs=[xml], outputs=outputs, cfg=song.cfg, sections=["tools.musescore", "notation.chord_playback"],
                      force=song.force, action=render)


def step_report(song: Song, instruments: list[str], failed: dict[str, str]) -> None:
    from glamchord.jsonio import atomic_write_text
    from glamchord.report import write_report
    text = write_report(song.dir, song_name=song.name, instruments=instruments, failed=failed, cfg=song.cfg)
    atomic_write_text(song.dir / song.cfg["report"]["file"], text)
