#!/usr/bin/env python3
from __future__ import annotations

import argparse
from collections.abc import Iterable

import torch
from transformers import AutoTokenizer


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Print AutoAWQ intermediate tensor stats for one prompt.")
    p.add_argument("--model-dir", default="models/awq_qwen2.5_1.5b")
    p.add_argument("--prompt", default="简单介绍一下 Jetson Orin Nano。")
    p.add_argument("--layer", type=int, default=0)
    return p.parse_args()


def tensor_from_output(output):
    if torch.is_tensor(output):
        return output
    if isinstance(output, (tuple, list)):
        for item in output:
            if torch.is_tensor(item):
                return item
    return None


def stats(name: str, tensor: torch.Tensor) -> None:
    t = tensor.detach().float().cpu()
    flat = t.reshape(-1)
    finite = torch.isfinite(flat)
    vals = flat[finite]
    first = [float(x) for x in flat[:8]]
    print(
        f"[awq_ref:{name}] shape={tuple(t.shape)} dtype={tensor.dtype} "
        f"finite={int(finite.sum())}/{flat.numel()} "
        f"min={float(vals.min()):.6g} max={float(vals.max()):.6g} "
        f"mean={float(vals.mean()):.6g} std={float(vals.std(unbiased=False)):.6g} "
        f"first8={first}"
    )


def named_modules(model, names: Iterable[str]):
    lookup = dict(model.named_modules())
    for name in names:
        if name not in lookup:
            raise KeyError(f"missing module {name}")
        yield name, lookup[name]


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
    prompt_text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    input_ids = tokenizer(prompt_text, return_tensors="pt", add_special_tokens=False)["input_ids"].to(device)
    print(f"[awq_ref] prompt_tokens={input_ids.shape[-1]} device={device}")

    layer = args.layer
    module_names = [
        f"model.model.layers.{layer}.input_layernorm",
        f"model.model.layers.{layer}.self_attn.q_proj",
        f"model.model.layers.{layer}.self_attn.k_proj",
        f"model.model.layers.{layer}.self_attn.v_proj",
        f"model.model.layers.{layer}.self_attn.o_proj",
        f"model.model.layers.{layer}.self_attn",
        f"model.model.layers.{layer}.post_attention_layernorm",
        f"model.model.layers.{layer}.mlp.gate_proj",
        f"model.model.layers.{layer}.mlp.up_proj",
        f"model.model.layers.{layer}.mlp.down_proj",
        f"model.model.layers.{layer}.mlp",
        f"model.model.layers.{layer}",
    ]
    handles = []

    def make_hook(name: str):
        def hook(_module, _inputs, output):
            tensor = tensor_from_output(output)
            if tensor is not None:
                stats(name, tensor)
        return hook

    for name, module in named_modules(model, module_names):
        handles.append(module.register_forward_hook(make_hook(name)))

    with torch.no_grad():
        out = model(input_ids=input_ids, use_cache=False, output_hidden_states=True)
        logits = out.logits[:, -1, :].float()
        vals, ids = torch.topk(logits[0], 8)
        print("[awq_ref:logits] top8:")
        for rank, (tid, val) in enumerate(zip(ids.tolist(), vals.tolist()), start=1):
            print(f"  #{rank:02d} id={tid} logit={val:.6g} text={tokenizer.decode([tid], skip_special_tokens=False)!r}")

    for handle in handles:
        handle.remove()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
