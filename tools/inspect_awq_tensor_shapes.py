#!/usr/bin/env python3
from __future__ import annotations

from pathlib import Path
import json

from safetensors import safe_open


def main() -> int:
    with Path("configs/model_config.json").open("r", encoding="utf-8") as f:
        model_config = json.load(f)
    root = Path(model_config["awq_model_dir"])
    keys = [
        "model.layers.0.self_attn.q_proj.qweight",
        "model.layers.0.mlp.gate_proj.qweight",
        "model.layers.0.mlp.gate_proj.qzeros",
        "model.layers.0.mlp.gate_proj.scales",
        "model.layers.0.mlp.down_proj.qweight",
        "model.layers.0.mlp.down_proj.qzeros",
        "model.layers.0.mlp.down_proj.scales",
    ]
    index: dict[str, Path] = {}
    for path in sorted(root.glob("*.safetensors")):
        with safe_open(path, framework="pt", device="cpu") as f:
            for key in f.keys():
                index[key] = path

    for key in keys:
        path = index.get(key)
        print(key, "file", path.name if path else None)
        if path is None:
            continue
        with safe_open(path, framework="pt", device="cpu") as f:
            tensor = f.get_tensor(key)
        if tensor.is_floating_point():
            tmin = float(tensor.min())
            tmax = float(tensor.max())
        else:
            tmin = int(tensor.min())
            tmax = int(tensor.max())
        print("  shape", tuple(tensor.shape), "dtype", tensor.dtype, "min", tmin, "max", tmax)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
