"""Run Demucs from vendor/uvr. Usage: <envs/uvr python> demucs_separate.py params.json"""
import json
import random
import sys
from pathlib import Path

params = json.loads(Path(sys.argv[1]).read_text())
sys.path.insert(0, params["uvr_path"])

import librosa
import numpy as np
import soundfile as sf
import torch
from demucs.apply import apply_model
from demucs.states import load_model

# Demucs picks its time shifts at random; without a seed every run gives different stems.
random.seed(params["seed"])
np.random.seed(params["seed"])
torch.manual_seed(params["seed"])
device = params["device"]
if not device.startswith("cuda") or not torch.cuda.is_available():
    sys.exit(f"ERROR: GPU unavailable (device {device!r}); AI models are not run on the CPU")
package = torch.load(params["weights"], map_location="cpu", weights_only=False)
model = load_model(package).to(device).eval()
wav, _ = librosa.load(params["input"], sr=model.samplerate, mono=False)
wav = torch.from_numpy(np.atleast_2d(wav)).float()
if wav.shape[0] == 1:
    wav = wav.repeat(model.audio_channels, 1)
reference = wav.mean(0)
mean, std = reference.mean(), reference.std()
with torch.no_grad():
    stems = apply_model(model, ((wav - mean) / std)[None], shifts=params["shifts"], overlap=params["overlap"],
                        split=params["split"], device=device)[0]
stems = stems * std + mean
out = Path(params["out_dir"])
out.mkdir(parents=True, exist_ok=True)
for name, stem in zip(model.sources, stems):
    tmp = out / f"{name}.part.wav"
    sf.write(tmp, stem.cpu().numpy().T, model.samplerate)
    tmp.replace(out / f"{name}.wav")
    print(name, flush=True)
