#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common.project import dump_json, ensure_dir, iter_jsonl, load_json, prompt_to_text, resolve_path


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Generate deterministic HF reference outputs.")
    p.add_argument("--config", default="configs/model_config.json")
    p.add_argument("--prompts", default="data/reference_prompts.jsonl")
    p.add_argument("--output-dir", default="reference/outputs/hf_reference")
    p.add_argument("--limit", type=int, default=0, help="Optional prompt limit for smoke tests.")
    p.add_argument("--max-prompt-len", type=int, default=1024)
    p.add_argument("--default-max-new-tokens", type=int, default=128)
    p.add_argument("--max-new-tokens-override", type=int, default=0)
    p.add_argument("--device", default="auto", choices=["auto", "cuda", "cpu"])
    p.add_argument("--save-hidden-states", action="store_true")
    p.add_argument("--top-k", type=int, default=8)
    return p.parse_args()


def choose_dtype(config: dict, device: str) -> torch.dtype:
    requested = str(config.get("torch_dtype", "float16")).lower()
    if device == "cpu":
        return torch.float32
    if requested in {"bfloat16", "bf16"}:
        if torch.cuda.is_available() and torch.cuda.is_bf16_supported():
            return torch.bfloat16
        return torch.float16
    return torch.float16


def safe_name(text: str) -> str:
    return "".join(ch if ch.isalnum() or ch in "-_" else "_" for ch in text)[:96]


@torch.inference_mode()
def main() -> int:
    args = parse_args()
    cfg = load_json(args.config)
    model_dir = resolve_path(cfg["hf_model_dir"])
    out_dir = ensure_dir(args.output_dir)

    device = "cuda" if args.device == "auto" and torch.cuda.is_available() else args.device
    if device == "auto":
        device = "cpu"
    dtype = choose_dtype(cfg, device)

    tokenizer = AutoTokenizer.from_pretrained(model_dir, trust_remote_code=True, use_fast=True)
    model = AutoModelForCausalLM.from_pretrained(
        model_dir,
        torch_dtype=dtype,
        trust_remote_code=True,
        low_cpu_mem_usage=True,
    )
    model.eval()
    model.to(device)

    manifest: list[dict] = []
    prompts = list(iter_jsonl(args.prompts))
    if args.limit > 0:
        prompts = prompts[: args.limit]

    for index, item in enumerate(prompts):
        prompt_id = item.get("id", f"prompt_{index:04d}")
        prompt_text = prompt_to_text(tokenizer, item["messages"], add_generation_prompt=True)

        encoded = tokenizer(prompt_text, return_tensors="pt", truncation=True, max_length=args.max_prompt_len)
        input_ids = encoded["input_ids"].to(device)
        attention_mask = encoded.get("attention_mask")
        if attention_mask is not None:
            attention_mask = attention_mask.to(device)

        # Qwen uses absolute position ids in the standard HF path. Exporting
        # them here makes later TensorRT prefill/decode correctness checks
        # compare against the exact same token positions.
        position_ids = torch.arange(input_ids.shape[1], device=device, dtype=torch.long).unsqueeze(0)

        outputs = model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            position_ids=position_ids,
            use_cache=True,
            output_hidden_states=args.save_hidden_states,
        )
        logits_last = outputs.logits[:, -1, :].detach().float().cpu()
        topk_values, topk_indices = torch.topk(logits_last, k=args.top_k, dim=-1)

        max_new_tokens = int(args.max_new_tokens_override or item.get("max_new_tokens", args.default_max_new_tokens))
        generated = model.generate(
            input_ids=input_ids,
            attention_mask=attention_mask,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            eos_token_id=cfg.get("eos_token_id"),
            pad_token_id=cfg.get("pad_token_id"),
        )
        generated_ids = generated[0, input_ids.shape[1] :].detach().cpu()
        generated_text = tokenizer.decode(generated_ids, skip_special_tokens=True)

        case_dir = out_dir / f"{index:04d}_{safe_name(prompt_id)}"
        case_dir.mkdir(parents=True, exist_ok=True)
        np.save(case_dir / "input_ids.npy", input_ids.detach().cpu().numpy().astype(np.int64))
        np.save(case_dir / "position_ids.npy", position_ids.detach().cpu().numpy().astype(np.int64))
        np.save(case_dir / "last_logits_fp32.npy", logits_last.numpy().astype(np.float32))
        np.save(case_dir / "generated_ids.npy", generated_ids.numpy().astype(np.int64))
        (case_dir / "prompt.txt").write_text(prompt_text, encoding="utf-8")
        (case_dir / "generated.txt").write_text(generated_text, encoding="utf-8")

        topk = {
            "indices": topk_indices.squeeze(0).tolist(),
            "values": topk_values.squeeze(0).tolist(),
        }
        dump_json(case_dir / "topk_logits.json", topk)

        if args.save_hidden_states and outputs.hidden_states is not None:
            hidden_dir = case_dir / "hidden_states"
            hidden_dir.mkdir(parents=True, exist_ok=True)
            for layer_idx, tensor in enumerate(outputs.hidden_states):
                np.save(hidden_dir / f"hidden_{layer_idx:02d}.npy", tensor.detach().float().cpu().numpy())

        manifest.append(
            {
                "id": prompt_id,
                "category": item.get("category"),
                "case_dir": str(case_dir.relative_to(out_dir)),
                "prompt_tokens": int(input_ids.shape[1]),
                "generated_tokens": int(generated_ids.numel()),
                "top1_token_id": int(topk_indices[0, 0]),
                "top1_logit": float(topk_values[0, 0]),
            }
        )
        print(f"[reference] {prompt_id}: prompt_tokens={input_ids.shape[1]} generated={generated_ids.numel()}")

    dump_json(out_dir / "manifest.json", {"model_dir": str(model_dir), "device": device, "dtype": str(dtype), "cases": manifest})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
