"""Separate with a BS-RoFormer model, overlap-adding fixed-size chunks; `keep` maps the model stems to write to their file names. Usage: <envs/bs-roformer python> bs_roformer_separate.py params.json"""
import json
import sys
from pathlib import Path

import numpy as np
import soundfile as sf
import torch

params = json.loads(Path(sys.argv[1]).read_text())
sys.path.insert(0, params["code_path"])
from models.bs_roformer.bs_roformer import BSRoformer

torch.manual_seed(params["seed"])
device = params["device"]
if not device.startswith("cuda") or not torch.cuda.is_available():
    sys.exit(f"ERROR: GPU unavailable (device {device!r}); AI models are not run on the CPU")

settings = dict(params["model"])
settings = {key: tuple(value) if isinstance(value, list) else value for key, value in settings.items()}
model = BSRoformer(**settings)
# weights_only refuses to run code from the checkpoint; it may hold tensors and plain containers only.
state = torch.load(params["weights"], map_location="cpu", weights_only=True)
model.load_state_dict(state["state_dict"] if "state_dict" in state else state)
model = model.to(device).eval()

audio, rate = sf.read(params["input"], always_2d=True, dtype="float32")
if rate != params["sample_rate"]:
    raise SystemExit(f"expected {params['sample_rate']} Hz audio, got {rate}")
channels = settings["stereo"] + 1
if audio.shape[1] < channels:
    audio = np.repeat(audio, channels, axis=1)
mix = torch.from_numpy(audio.T)
length = mix.shape[-1]
chunk = params["chunk_size"]
step = chunk // params["num_overlap"]
fade = chunk // params["fade_divisor"]
window = torch.ones(chunk)
window[:fade] = torch.linspace(0, 1, fade)
window[-fade:] = torch.linspace(1, 0, fade)

# Pad both ends so that the first and last samples are also covered at full weight.
padded = torch.nn.functional.pad(mix[None], (chunk, chunk), mode="reflect")[0]
total = padded.shape[-1]
stems = len(params["instruments"])
result = torch.zeros(stems, mix.shape[0], total)
weight = torch.zeros(total)
starts = list(range(0, total - chunk + 1, step))
if starts[-1] != total - chunk:
    starts.append(total - chunk)
with torch.inference_mode(), torch.autocast(device_type=device.split(":")[0], enabled=params["use_amp"]):
    for first in range(0, len(starts), params["batch_size"]):
        group = starts[first:first + params["batch_size"]]
        batch = torch.stack([padded[:, s:s + chunk] for s in group]).to(device)
        output = model(batch).float().cpu()
        for row, s in zip(output, group):
            result[:, :, s:s + chunk] += row[:, :, :chunk] * window
            weight[s:s + chunk] += window
result = (result / weight.clamp_min(torch.finfo(torch.float32).eps))[:, :, chunk:chunk + length]

out = Path(params["out_dir"])
out.mkdir(parents=True, exist_ok=True)
for name, stem in zip(params["instruments"], result):
    if name not in params["keep"]:
        continue
    target = params["keep"][name]
    tmp = out / f"{target}.part.wav"
    sf.write(tmp, stem.numpy().T, rate)
    tmp.replace(out / f"{target}.wav")
    print(name, "->", target, flush=True)
