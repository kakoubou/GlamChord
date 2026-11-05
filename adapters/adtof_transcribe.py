"""Transcribe drums with ADTOF-pytorch through its command line. Usage: <envs/adtof python> adtof_transcribe.py params.json"""
import json
import shutil
import subprocess
import sys
from pathlib import Path

import pretty_midi

params = json.loads(Path(sys.argv[1]).read_text())
command = shutil.which("adtof", path=str(Path(sys.executable).parent))
subprocess.run([command, "--audio", params["input"], "--out", params["midi"]], check=True)
midi = pretty_midi.PrettyMIDI(params["midi"])
notes = [{"start_t": float(n.start), "end_t": float(n.start) + params["note_seconds"], "pitch": int(n.pitch),
          "amp": n.velocity / params["velocity_max"]}
         for instrument in midi.instruments for n in instrument.notes]
notes.sort(key=lambda n: (n["start_t"], n["pitch"]))
Path(params["output"]).write_text(json.dumps({"notes": notes}))
