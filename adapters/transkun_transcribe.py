"""Transcribe piano with Transkun through its command line. Usage: <envs/transkun python> transkun_transcribe.py params.json"""
import json
import shutil
import subprocess
import sys
from pathlib import Path

import pretty_midi
import torch

params = json.loads(Path(sys.argv[1]).read_text())
device = params["device"]
if not device.startswith("cuda") or not torch.cuda.is_available():
    sys.exit(f"ERROR: GPU unavailable (device {device!r}); AI models are not run on the CPU")
command = shutil.which("transkun", path=str(Path(sys.executable).parent))
subprocess.run([command, params["input"], params["midi"], "--device", device], check=True)
midi = pretty_midi.PrettyMIDI(params["midi"])
notes = [{"start_t": float(n.start), "end_t": float(n.end), "pitch": int(n.pitch), "amp": n.velocity / params["velocity_max"]}
         for instrument in midi.instruments for n in instrument.notes]
notes.sort(key=lambda n: (n["start_t"], n["pitch"]))
Path(params["output"]).write_text(json.dumps({"notes": notes}))
