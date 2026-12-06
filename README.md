# GlamChord

GlamChord turns audio, or a video with sound, into scores you can edit in MuseScore. You get a chord chart plus a
note-level part for each instrument it hears (guitar, bass, piano, drums, violin and more), and a full score that puts every
instrument on its own staff.

## How it works

```
audio / video → extract audio (ffmpeg)
  ├─ full mix → beat map, meter, key          (shared by the whole song)
  ├─ full mix → BTC → chord chart             (shared by the whole song)
  ├─ full mix → BS-RoFormer SW stem separation
  └─ full mix → bowed-strings separation → violin stem
       └─ each stem: transcribe → clean → quantize → notate → part (.mscz)
                               (before notate: chord review from the quantized parts)
all parts → merge → full score (.mscz, one staff per instrument)
```

The chord review rewrites the recognised chords bar by bar: the bass line decides the root and where the
chord changes, only triads and seventh chords are written, every bar gets a chord even when it repeats,
and a bar gets a second chord only where the bass root clearly changes mid-bar. The recognised chords
are kept in `chords_unrefined.json`; settings are under `chords.review`.

Every step writes its result to `outputs/<song>/`, so you can run steps one at a time and resume from any of them.

## Requirements

- Linux with an NVIDIA GPU and CUDA. The AI models run on the GPU only and stop with an error if no GPU is available.
- [uv](https://docs.astral.sh/uv/), `ffmpeg`/`ffprobe`, `git`
- MuseScore 4 from Flatpak (`org.musescore.MuseScore`)
- A Hugging Face account, needed to download the MuScriptor weights

## Setup

```bash
scripts/setup.sh
```

The script installs everything inside the project directory. External code is cloned into `vendor/` at pinned commits,
each tool gets its own environment under `envs/`, and weights and caches go to `vendor/` and `.cache/`. Running it again
is safe.

MuScriptor's weights are gated. Accept the license on its Hugging Face model page, then log in once:

```bash
HF_HOME=.cache/huggingface envs/muscriptor/bin/hf auth login
```

The weights download on the first run.

Optional transcribers (Transkun for piano, ADTOF for drums):

```bash
scripts/setup.sh transkun adtof
```

To check that tools, environments and paths are in place:

```bash
uv run glamchord doctor
```

## Usage

Run the whole pipeline:

```bash
uv run glamchord run path/to/song.mp3 --name my_song
```

Useful options:

- `--instruments guitar,bass`: transcribe these instruments instead of the ones picked automatically
- `--from <step>` / `--to <step>`: run only part of the pipeline
- `--guitar-tuning`: set a non-standard guitar tuning
- `--force`: redo steps whose results already exist

Run a single step, or one instrument's steps:

```bash
uv run glamchord merge my_song
uv run glamchord part my_song guitar --from quantize
uv run glamchord status my_song
```

Steps, in order: `prepare`, `separate`, `chords-raw`, `context`, `chords`, `select`, `parts`, `chord-refine`
(bass inversions and the chord review), `notate`, `merge`, `report`.

### Output

```
outputs/<song>/
  parts/<instrument>/part.mscz   one part per instrument (also .musicxml, .pdf, .wav)
  score/full.mscz                full score
  report.md                      summary and bars worth checking by hand
```

## Configuration

Every parameter lives in YAML; none are hard-coded:

- `config/default.yaml`: all pipeline parameters
- `config/instruments.yaml`: range, clef, tuning, MIDI program and staves for each instrument
- `config/vendor.yaml`: pinned external code, weights and environments
- `outputs/<song>/config.yaml`: per-song overrides. For example, `parts.<instrument>.tool` switches an instrument's
  transcription tool to another entry in its `tool_options`.
- `separate.extra`: extra separators run on the full mix. `separate.extra.strings` extracts the bowed strings
  (violin, viola and cello together) as the `violin` stem; set its `enabled` to `false` to skip it.

`config/schema.json` is generated from the configuration. Regenerate it after adding or removing options:

```bash
uv run python scripts/gen_schema.py
```

## Tests

```bash
uv run pytest                                                      # unit tests
uv run pytest -m external tests/test_synthetic_external.py        # synthetic end-to-end run, needs GPU and tools
```

## Third-party tools and licenses

GlamChord calls these tools as subprocesses. It neither includes nor redistributes them; `scripts/setup.sh` fetches
them from their upstream sources.

| Role | Tool |
|---|---|
| Chord recognition | [BTC](https://github.com/jayg996/BTC-ISMIR19) |
| Beat tracking | [Beat This!](https://github.com/CPJKU/beat_this) |
| Stem separation (default) | [Music-Source-Separation-Training](https://github.com/ZFTurbo/Music-Source-Separation-Training) with [BS-RoFormer SW](https://huggingface.co/FractalSurfer/BS-RoFormer-SW-6stem) weights |
| Violin stem separation | [gilliaan bowed-strings BS-RoFormer](https://huggingface.co/gilliaan/Stem-Separation-Models) weights, run with Music-Source-Separation-Training |
| Stem separation (alternative) | Demucs via [Ultimate Vocal Remover](https://github.com/Anjok07/ultimatevocalremovergui) |
| Transcription (default) | [MuScriptor](https://github.com/muscriptor/muscriptor) |
| Transcription (alternatives) | [Basic Pitch](https://github.com/spotify/basic-pitch), Transkun, [ADTOF-pytorch](https://github.com/xavriley/ADTOF-pytorch) |

Some model weights carry restrictions of their own:

- **MuScriptor weights:** CC BY-NC 4.0 (non-commercial use only).
- **BS-RoFormer SW weights:** no license is declared, so treat them as personal use only.
- **Bowed-strings separation weights:** CC BY-NC-SA 4.0 (non-commercial use only).

Each tool's own license applies to that tool. The MIT license below covers only the code in this repository.

## License

[MIT](LICENSE)
