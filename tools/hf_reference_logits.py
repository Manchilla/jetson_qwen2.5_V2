#!/usr/bin/env python3
from __future__ import annotations

import argparse

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Print HF Qwen reference greedy/top-k tokens.")
    p.add_argument("--model-dir", default="models/hf_qwen2.5_1.5b")
    p.add_argument("--prompt", default="简单介绍一下 Jetson Orin Nano。")
    p.add_argument("--topk", type=int, default=10)
    p.add_argument("--max-new-tokens", type=int, default=8)
    p.add_argument("--device", default="cuda")
    return p.parse_args()


def main() -> int:
    args = parse_args()
    tokenizer = AutoTokenizer.from_pretrained(args.model_dir, local_files_only=True, trust_remote_code=True)
    messages = [{"role": "user", "content": args.prompt}]
    prompt_text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    enc = tokenizer(prompt_text, return_tensors="pt", add_special_tokens=False)
    device = torch.device(args.device if torch.cuda.is_available() and args.device == "cuda" else "cpu")
    dtype = torch.bfloat16 if device.type == "cuda" else torch.float32
    model = AutoModelForCausalLM.from_pretrained(
        args.model_dir,
        local_files_only=True,
        trust_remote_code=True,
        torch_dtype=dtype,
        device_map=None,
    ).to(device)
    model.eval()
    input_ids = enc["input_ids"].to(device)
    print(f"[hf] prompt_tokens={input_ids.shape[-1]} device={device} dtype={dtype}")
    generated: list[int] = []
    with torch.no_grad():
        for step in range(args.max_new_tokens):
            out = model(input_ids=input_ids, use_cache=False)
            logits = out.logits[:, -1, :].float()
            vals, ids = torch.topk(logits[0], min(args.topk, logits.shape[-1]))
            print(f"[hf_step{step}] top{len(ids)}:")
            for rank, (tid, val) in enumerate(zip(ids.tolist(), vals.tolist()), start=1):
                print(f"  #{rank:02d} id={tid} logit={val:.6g} text={tokenizer.decode([tid], skip_special_tokens=False)!r}")
            next_id = int(ids[0])
            generated.append(next_id)
            input_ids = torch.cat([input_ids, torch.tensor([[next_id]], device=device, dtype=input_ids.dtype)], dim=-1)
    print(f"[hf_generated] ids={generated}")
    print(f"[hf_generated] text={tokenizer.decode(generated, skip_special_tokens=True)!r}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
