"""Track beats and downbeats with Beat This!. Usage: <envs/beat-this python> beat_this_track.py params.json"""
import json
import sys
from pathlib import Path

import torch
from beat_this.inference import File2Beats

params = json.loads(Path(sys.argv[1]).read_text())
device = params["device"]
if device.startswith("cuda") and not torch.cuda.is_available():
    print("WARNING: GPU unavailable, falling back to CPU", file=sys.stderr)
    device = "cpu"
tracker = File2Beats(checkpoint_path=params["checkpoint"], device=device, dbn=params["dbn"])
beats, downbeats = tracker(params["input"])
Path(params["output"]).write_text(json.dumps({
    "schema_version": params["schema_version"],
    "tool": "beat-this",
    "beats": [float(t) for t in beats],
    "downbeats": [float(t) for t in downbeats],
}))
