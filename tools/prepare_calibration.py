#!/usr/bin/env python3
from __future__ import annotations

import argparse
import sys
from pathlib import Path

from transformers import AutoTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common.project import iter_jsonl, load_json, prompt_to_text, resolve_path, write_jsonl


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Serialize AWQ calibration chat samples with the Qwen chat template.")
    p.add_argument("--config", default="configs/model_config.json")
    p.add_argument("--input", default="data/awq_calibration_seed.jsonl")
    p.add_argument("--output", default="reference/outputs/awq_calibration_text.jsonl")
    p.add_argument("--max-samples", type=int, default=0)
    return p.parse_args()


def main() -> int:
    args = parse_args()
    cfg = load_json(args.config)
    tokenizer = AutoTokenizer.from_pretrained(resolve_path(cfg["tokenizer_dir"]), trust_remote_code=True, use_fast=True)

    rows = []
    for idx, item in enumerate(iter_jsonl(args.input)):
        if args.max_samples and idx >= args.max_samples:
            break
        text = prompt_to_text(tokenizer, item["messages"], add_generation_prompt=False)
        rows.append({"id": item.get("id", f"calib_{idx:04d}"), "text": text})

    write_jsonl(args.output, rows)
    print(f"[calibration] wrote {len(rows)} samples to {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
