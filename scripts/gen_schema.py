"""Regenerate config/schema.json from config/default.yaml and config/instruments.yaml.

Every key is required and unknown keys are rejected at any depth. Types follow the default value.
Run after adding or removing a parameter: uv run python scripts/gen_schema.py
"""
import json
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
# Keys whose map keys are free-form. A null default accepts any type.
FREE_FORM_MAPS = {"env_paths", "env_values", "env", "stems", "bar_prior_cost", "triple_map", "eighth_pulse_map", "mid_accent_map",
                  "instruments", "tunings", "meter_groups", "colors", "pitch_map", "keep"}
# Per-part maps: a song config may add a part (e.g. the other stem) shaped like any existing one.
EXTENSIBLE_MAPS = {"parts", "clean", "quantize"}


def infer(value, key=""):
    if isinstance(value, bool):
        schema = {"type": "boolean"}
    elif isinstance(value, int):
        schema = {"type": "integer"}
    elif isinstance(value, float):
        schema = {"type": "number"}
    elif isinstance(value, str):
        schema = {"type": "string"}
        if key == "device":  # AI models run on the GPU only
            schema["pattern"] = "^cuda(:[0-9]+)?$"
    elif value is None:
        schema = {}
    elif isinstance(value, list):
        schema = {"type": "array"}
        if value and all(type(item) is type(value[0]) for item in value) and not isinstance(value[0], (dict, list)):
            schema["items"] = infer(value[0])
    elif isinstance(value, dict):
        if key in FREE_FORM_MAPS:
            schema = {"type": "object"}
        else:
            properties = {k: infer(v, k) for k, v in value.items()}
            extra = False
            if key in EXTENSIBLE_MAPS:
                shapes = []
                for shape in properties.values():
                    if shape not in shapes:
                        shapes.append(shape)
                extra = {"anyOf": shapes}
            schema = {"type": "object", "additionalProperties": extra, "required": sorted(value),
                      "properties": properties}
    else:
        raise TypeError(key)
    return schema


def main():
    data = yaml.safe_load((ROOT / "config/default.yaml").read_text())
    data["instruments"] = yaml.safe_load((ROOT / "config/instruments.yaml").read_text())
    schema = {"$schema": "https://json-schema.org/draft/2020-12/schema", **infer(data)}
    # float parameters accept whole numbers written without a decimal point.
    (ROOT / "config/schema.json").write_text(json.dumps(schema, indent=1) + "\n")


if __name__ == "__main__":
    main()
