#!/usr/bin/env python3
from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path

import torch
from safetensors import safe_open

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common.project import dump_json, resolve_path


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Validate AWQ qweight/scales/zeros metadata for selected Linear modules.")
    p.add_argument("--awq-model-dir", default="models/awq_qwen2.5_1.5b")
    p.add_argument("--output", default="reference/outputs/awq_weight_validation.json")
    p.add_argument("--max-layers", type=int, default=28)
    return p.parse_args()


def collect_tensors(model_dir: Path) -> dict[str, dict]:
    tensors: dict[str, dict] = {}
    for file_path in sorted(model_dir.glob("*.safetensors")):
        with safe_open(file_path, framework="pt", device="cpu") as f:
            for key in f.keys():
                meta = {"file": file_path.name, "shape": list(f.get_tensor(key).shape), "dtype": str(f.get_tensor(key).dtype)}
                tensors[key] = meta
    return tensors


def main() -> int:
    args = parse_args()
    model_dir = resolve_path(args.awq_model_dir)
    tensors = collect_tensors(model_dir)
    if not tensors:
        raise FileNotFoundError(f"No AWQ safetensors found in {model_dir}")

    required_suffixes = ("qweight", "scales", "qzeros")
    modules = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
    checks = []
    ok = True

    for layer in range(args.max_layers):
        for module in modules:
            prefix = f"model.layers.{layer}.self_attn.{module}" if module in {"q_proj", "k_proj", "v_proj", "o_proj"} else f"model.layers.{layer}.mlp.{module}"
            present = {suffix: next((k for k in tensors if k.startswith(prefix) and k.endswith(suffix)), None) for suffix in required_suffixes}
            layer_ok = all(present.values())
            ok = ok and layer_ok
            checks.append({"prefix": prefix, "ok": layer_ok, "keys": present})

    dump_json(args.output, {"ok": ok, "checks": checks})
    print(f"[awq-validate] ok={ok} checks={len(checks)} output={args.output}")
    return 0 if ok else 2


if __name__ == "__main__":
    raise SystemExit(main())
