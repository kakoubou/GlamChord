"""Transcribe with Basic Pitch. Usage: <envs/basic-pitch python> basic_pitch_transcribe.py params.json"""
import json
import sys
from pathlib import Path

import numpy as np
from basic_pitch import ICASSP_2022_MODEL_PATH
from basic_pitch.inference import predict

params = json.loads(Path(sys.argv[1]).read_text())
out = Path(params["tool_output"])
out.mkdir(parents=True, exist_ok=True)
model_output, midi, events = predict(params["input"], ICASSP_2022_MODEL_PATH,
                                     onset_threshold=params["onset_threshold"],
                                     frame_threshold=params["frame_threshold"],
                                     minimum_note_length=params["minimum_note_length"],
                                     minimum_frequency=params["minimum_frequency"],
                                     maximum_frequency=params["maximum_frequency"])
midi.write(str(out / "basic_pitch.mid"))
np.savez_compressed(out / "model_output.npz", note=model_output["note"], onset=model_output["onset"])
notes = sorted(({"start_t": float(s), "end_t": float(e), "pitch": int(p), "amp": float(a)}
                for s, e, p, a, *_ in events), key=lambda n: (n["start_t"], n["pitch"]))
Path(params["output"]).write_text(json.dumps({"notes": notes}))
