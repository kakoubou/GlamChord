"""Transcribe with MuScriptor. Usage: <envs/muscriptor python> muscriptor_transcribe.py params.json

MuScriptor gives no velocity or confidence, so every note gets the same configured `amp`.
`pitch_map` (or null) maps its General MIDI drum numbers onto the part's kit; the original is kept as `source_pitch`.
"""
import json
import sys
from pathlib import Path

import torch
from muscriptor.events import NoteEndEvent
from muscriptor.transcription_model import TranscriptionModel

params = json.loads(Path(sys.argv[1]).read_text())
device = params["device"]
if not device.startswith("cuda") or not torch.cuda.is_available():
    sys.exit(f"ERROR: GPU unavailable (device {device!r}); AI models are not run on the CPU")
model = TranscriptionModel.load_model(weights_path=params["model"], device=device)
pitch_map = params["pitch_map"]
notes = []
for event in model.transcribe(params["input"], instruments=params["instruments"], beam_size=params["beam_size"]):
    if isinstance(event, NoteEndEvent):
        start = event.start_event
        pitch = int(start.pitch)
        if pitch_map is not None:
            if str(pitch) not in pitch_map:
                print(f"WARNING: pitch {pitch} has no entry in pitch_map; dropped", file=sys.stderr)
                continue
            mapped = pitch_map[str(pitch)]
        else:
            mapped = pitch
        notes.append({"start_t": float(start.start_time), "end_t": float(event.end_time), "pitch": mapped,
                      "source_pitch": pitch, "amp": params["amp"], "source_instrument": start.instrument})
notes.sort(key=lambda n: (n["start_t"], n["pitch"]))
Path(params["output"]).write_text(json.dumps({"notes": notes}))
