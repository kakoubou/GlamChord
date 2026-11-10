"""Transcribe with Basic Pitch on the GPU. Usage: <envs/basic-pitch python> basic_pitch_transcribe.py params.json

Basic Pitch's own loader runs its ONNX model on the CPU only, so the adapter opens the bundled ONNX model
(`model_file`, next to the default model) with onnxruntime-gpu itself and hands that to `predict`.
There is no CPU fallback: if CUDA cannot be used the adapter exits with an error.
"""
import json
import sys
from pathlib import Path

import numpy as np
import onnxruntime as ort
from basic_pitch import ICASSP_2022_MODEL_PATH
from basic_pitch.inference import Model, predict

CUDA = "CUDAExecutionProvider"
params = json.loads(Path(sys.argv[1]).read_text())
if not params["device"].startswith("cuda"):
    sys.exit(f"ERROR: GPU unavailable (device {params['device']!r}); AI models are not run on the CPU")
ort.preload_dlls()
onnx_path = Path(ICASSP_2022_MODEL_PATH).parent / params["model_file"]
_, _, device_index = params["device"].partition(":")
device_id = int(device_index or 0)
session = ort.InferenceSession(str(onnx_path), providers=[(CUDA, {"device_id": device_id})])
if session.get_providers()[0] != CUDA:
    sys.exit("ERROR: GPU unavailable for onnxruntime; AI models are not run on the CPU")
model = Model.__new__(Model)
model.model_type = Model.MODEL_TYPES.ONNX
model.model = session

out = Path(params["tool_output"])
out.mkdir(parents=True, exist_ok=True)
model_output, midi, events = predict(params["input"], model,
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
