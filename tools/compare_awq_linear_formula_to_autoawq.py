#!/usr/bin/env python3
from __future__ import annotations

import argparse
from pathlib import Path
import sys

import numpy as np
import torch
from safetensors import safe_open
from transformers import AutoTokenizer

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "engine"))
from awq_weight_loader import AWQDequantFP16WeightLoader  # noqa: E402


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Compare project AWQ dequant linear output with AutoAWQ module output.")
    p.add_argument("--model-dir", default="models/awq_qwen2.5_1.5b")
    p.add_argument("--prefix", default="model.layers.0.self_attn.q_proj")
    p.add_argument("--module", default="model.model.layers.0.self_attn.q_proj")
    p.add_argument("--prompt", default="简单介绍一下 Jetson Orin Nano。")
    return p.parse_args()


def stats(tag: str, tensor: torch.Tensor) -> None:
    t = tensor.detach().float().cpu()
    flat = t.reshape(-1)
    finite = torch.isfinite(flat)
    vals = flat[finite]
    print(
        f"[{tag}] shape={tuple(t.shape)} dtype={tensor.dtype} "
        f"min={float(vals.min()):.6g} max={float(vals.max()):.6g} "
        f"mean={float(vals.mean()):.6g} std={float(vals.std(unbiased=False)):.6g} "
        f"first8={[float(x) for x in flat[:8]]}"
    )


def diff_stats(tag: str, ref: torch.Tensor, actual: torch.Tensor) -> None:
    d = (actual.detach().float().cpu() - ref.detach().float().cpu()).reshape(-1)
    ad = d.abs()
    print(
        f"[{tag}] mae={float(ad.mean()):.8f} rmse={float(torch.sqrt((d*d).mean())):.8f} "
        f"max={float(ad.max()):.8f} first8={[float(x) for x in d[:8]]}"
    )


def main() -> int:
    args = parse_args()
    from awq import AutoAWQForCausalLM

    tokenizer = AutoTokenizer.from_pretrained(args.model_dir, local_files_only=True, trust_remote_code=True)
    model = AutoAWQForCausalLM.from_quantized(
        args.model_dir,
        trust_remote_code=True,
        safetensors=True,
        fuse_layers=False,
        device_map="auto" if torch.cuda.is_available() else "cpu",
    )
    model.eval()
    device = next(model.parameters()).device
    messages = [{"role": "user", "content": args.prompt}]
    text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    input_ids = tokenizer(text, return_tensors="pt", add_special_tokens=False)["input_ids"].to(device)

    captures: dict[str, torch.Tensor] = {}
    modules = dict(model.named_modules())

    def save(name: str):
        def hook(_module, _inputs, output):
            captures[name] = output[0] if isinstance(output, tuple) else output
        return hook

    h1 = modules["model.model.layers.0.input_layernorm"].register_forward_hook(save("norm"))
    h2 = modules[args.module].register_forward_hook(save("autoawq"))
    with torch.no_grad():
        model(input_ids=input_ids, use_cache=False)
    h1.remove()
    h2.remove()

    norm = captures["norm"].detach().to(torch.float16).contiguous()
    autoawq = captures["autoawq"].detach().to(torch.float16).contiguous()
    stats("norm", norm)
    stats("autoawq", autoawq)

    loader = AWQDequantFP16WeightLoader(ROOT / args.model_dir)
    weight_np, bias_np = loader.linear(args.prefix)
    weight = torch.from_numpy(weight_np).to(device=device, dtype=torch.float16)
    actual_no_bias = torch.matmul(norm, weight.t())
    stats("project_formula_no_bias", actual_no_bias)
    actual = actual_no_bias
    if bias_np is not None:
        actual = actual + torch.from_numpy(bias_np).to(device=device, dtype=torch.float16).view(1, 1, -1)
    stats("project_formula", actual)
    diff_stats("project_formula_vs_autoawq", autoawq, actual)

    module = modules[args.module]
    for field in ["qweight", "qzeros", "scales", "bias"]:
        if hasattr(module, field):
            value = getattr(module, field)
            if torch.is_tensor(value):
                stats(f"module.{field}", value)
    with safe_open(ROOT / args.model_dir / "model.safetensors", framework="pt", device="cpu") as f:
        for suffix in ["qweight", "qzeros", "scales", "bias"]:
            key = f"{args.prefix}.{suffix}"
            if key in f.keys():
                tensor = f.get_tensor(key)
                if str(tensor.dtype) == "torch.bfloat16":
                    tensor = tensor.float()
                stats(f"safetensors.{suffix}", tensor)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
