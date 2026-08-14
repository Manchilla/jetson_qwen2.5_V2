#!/usr/bin/env python3
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from safetensors import safe_open


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Compare project AWQ dequant formulas with original HF weights.")
    p.add_argument("--hf-model-dir", default="models/hf_qwen2.5_1.5b")
    p.add_argument("--awq-model-dir", default="models/awq_qwen2.5_1.5b")
    p.add_argument(
        "--prefix",
        action="append",
        default=[
            "model.layers.0.self_attn.q_proj",
            "model.layers.0.self_attn.k_proj",
            "model.layers.0.self_attn.v_proj",
            "model.layers.0.self_attn.o_proj",
            "model.layers.0.mlp.gate_proj",
            "model.layers.0.mlp.up_proj",
            "model.layers.0.mlp.down_proj",
        ],
    )
    return p.parse_args()


class TensorIndex:
    def __init__(self, root: str | Path):
        self.root = Path(root)
        self.index: dict[str, Path] = {}
        for path in sorted(self.root.glob("*.safetensors")):
            with safe_open(path, framework="pt", device="cpu") as f:
                for key in f.keys():
                    self.index[key] = path

    def get(self, key: str) -> np.ndarray:
        if key not in self.index:
            raise KeyError(f"missing tensor {key}")
        with safe_open(self.index[key], framework="pt", device="cpu") as f:
            tensor = f.get_tensor(key).detach().cpu()
        if str(tensor.dtype) == "torch.bfloat16":
            tensor = tensor.float()
        return tensor.numpy()

    def has(self, key: str) -> bool:
        return key in self.index


def unpack(qweight: np.ndarray, qzeros: np.ndarray, scales: np.ndarray, zero_offset: int) -> np.ndarray:
    bits = 4
    group_size = int(qweight.shape[0]) // int(scales.shape[0])
    shifts = np.arange(0, 32, bits, dtype=np.uint32)
    qweight_u = np.ascontiguousarray(qweight.astype(np.int32, copy=False)).view(np.uint32)
    qzeros_u = np.ascontiguousarray(qzeros.astype(np.int32, copy=False)).view(np.uint32)
    iweight = ((qweight_u[:, :, None] >> shifts[None, None, :]) & np.uint32(0xF)).reshape(qweight_u.shape[0], -1)
    izeros = ((qzeros_u[:, :, None] >> shifts[None, None, :]) & np.uint32(0xF)).reshape(qzeros_u.shape[0], -1)
    reverse = np.arange(iweight.shape[1], dtype=np.int32).reshape(-1, 8)[:, [0, 4, 1, 5, 2, 6, 3, 7]].reshape(-1)
    iweight = iweight[:, reverse].astype(np.int16)
    izeros = izeros[:, reverse].astype(np.int16) + np.int16(zero_offset)
    dequant = (
        (iweight - np.repeat(izeros, group_size, axis=0)).astype(np.float32)
        * np.repeat(scales.astype(np.float32), group_size, axis=0)
    )
    return np.ascontiguousarray(dequant.T)


def metrics(ref: np.ndarray, actual: np.ndarray) -> dict[str, float]:
    diff = actual.astype(np.float32) - ref.astype(np.float32)
    abs_diff = np.abs(diff)
    denom = np.maximum(np.abs(ref.astype(np.float32)), 1e-6)
    return {
        "mae": float(abs_diff.mean()),
        "max": float(abs_diff.max()),
        "rmse": float(np.sqrt(np.mean(diff * diff))),
        "rel_mean": float((abs_diff / denom).mean()),
    }


def main() -> int:
    args = parse_args()
    hf = TensorIndex(args.hf_model_dir)
    awq = TensorIndex(args.awq_model_dir)
    print("prefix,zero_offset,mae,rmse,max,rel_mean")
    for prefix in args.prefix:
        ref = hf.get(f"{prefix}.weight").astype(np.float32)
        qweight = awq.get(f"{prefix}.qweight")
        qzeros = awq.get(f"{prefix}.qzeros")
        scales = awq.get(f"{prefix}.scales")
        for zero_offset in (0, 1):
            actual = unpack(qweight, qzeros, scales, zero_offset)
            m = metrics(ref, actual)
            print(
                f"{prefix},{zero_offset},{m['mae']:.8f},{m['rmse']:.8f},"
                f"{m['max']:.8f},{m['rel_mean']:.8f}"
            )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
