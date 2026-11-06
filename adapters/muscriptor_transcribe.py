"""Transcribe with MuScriptor. Usage: <envs/muscriptor python> muscriptor_transcribe.py params.json

MuScriptor gives no velocity or confidence, so every note gets the same configured `amp`.
"""
import json
import sys
from pathlib import Path

import torch
from muscriptor.events import NoteEndEvent
from muscriptor.transcription_model import TranscriptionModel

params = json.loads(Path(sys.argv[1]).read_text())
device = params["device"]
if device.startswith("cuda") and not torch.cuda.is_available():
    print("WARNING: GPU unavailable, falling back to CPU", file=sys.stderr)
    device = "cpu"
model = TranscriptionModel.load_model(weights_path=params["model"], device=device)
notes = []
for event in model.transcribe(params["input"], instruments=params["instruments"], beam_size=params["beam_size"]):
    if isinstance(event, NoteEndEvent):
        start = event.start_event
        notes.append({"start_t": float(start.start_time), "end_t": float(event.end_time), "pitch": int(start.pitch),
                      "amp": params["amp"], "source_instrument": start.instrument})
notes.sort(key=lambda n: (n["start_t"], n["pitch"]))
Path(params["output"]).write_text(json.dumps({"notes": notes}))
