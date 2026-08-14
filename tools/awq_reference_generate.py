#!/usr/bin/env python3
from __future__ import annotations

import argparse

import torch
from transformers import AutoTokenizer


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Run AutoAWQ reference generation from the saved AWQ model.")
    p.add_argument("--model-dir", default="models/awq_qwen2.5_1.5b")
    p.add_argument("--prompt", default="简单介绍一下 Jetson Orin Nano。")
    p.add_argument("--topk", type=int, default=8)
    p.add_argument("--max-new-tokens", type=int, default=8)
    return p.parse_args()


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
    messages = [{"role": "user", "content": args.prompt}]
    prompt_text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    device = next(model.parameters()).device
    input_ids = tokenizer(prompt_text, return_tensors="pt", add_special_tokens=False)["input_ids"].to(device)
    print(f"[awq_ref] prompt_tokens={input_ids.shape[-1]} device={device}")
    generated: list[int] = []
    with torch.no_grad():
        for step in range(args.max_new_tokens):
            out = model(input_ids=input_ids, use_cache=False)
            logits = out.logits[:, -1, :].float()
            vals, ids = torch.topk(logits[0], min(args.topk, logits.shape[-1]))
            print(f"[awq_step{step}] top{len(ids)}:")
            for rank, (tid, val) in enumerate(zip(ids.tolist(), vals.tolist()), start=1):
                print(f"  #{rank:02d} id={tid} logit={val:.6g} text={tokenizer.decode([tid], skip_special_tokens=False)!r}")
            next_id = int(ids[0])
            generated.append(next_id)
            input_ids = torch.cat([input_ids, torch.tensor([[next_id]], device=input_ids.device, dtype=input_ids.dtype)], dim=-1)
    print(f"[awq_generated] ids={generated}")
    print(f"[awq_generated] text={tokenizer.decode(generated, skip_special_tokens=True)!r}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
