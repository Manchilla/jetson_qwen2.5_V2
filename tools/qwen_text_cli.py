#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
from pathlib import Path

from transformers import AutoTokenizer


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Tokenize text, run qwen_trt_cli, and decode generated token ids.")
    p.add_argument("--root", default=".")
    p.add_argument("--question", default="简单介绍一下 Jetson Orin Nano。")
    p.add_argument("--runtime-config", default="configs/runtime_config.json")
    p.add_argument("--cli", default="build/app/qwen_trt_cli")
    p.add_argument("--max-new-tokens", type=int, default=64)
    return p.parse_args()


def main() -> int:
    args = parse_args()
    root = Path(args.root).resolve()
    runtime_config = root / args.runtime_config
    cfg = json.loads(runtime_config.read_text(encoding="utf-8"))
    tokenizer_dir = root / cfg.get("tokenizer_dir", "models/tokenizer")
    if not tokenizer_dir.exists():
        tokenizer_dir = root / "models/tokenizer"

    tokenizer = AutoTokenizer.from_pretrained(tokenizer_dir, local_files_only=True)
    messages = [{"role": "user", "content": args.question}]
    prompt_text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    input_ids = tokenizer(prompt_text, add_special_tokens=False)["input_ids"]
    id_text = ",".join(str(int(x)) for x in input_ids)

    cli = root / args.cli
    env = os.environ.copy()
    plugin_dir = str((root / "build/plugins").resolve())
    cuda_dir = "/usr/local/cuda/lib64"
    env["LD_LIBRARY_PATH"] = ":".join(
        part for part in [plugin_dir, cuda_dir, env.get("LD_LIBRARY_PATH", "")] if part
    )
    cmd = [
        str(cli),
        "--runtime-config",
        str(runtime_config),
        "--input-ids",
        id_text,
        "--max-new-tokens",
        str(args.max_new_tokens),
    ]
    print(f"[question] {args.question}")
    print(f"[prompt_tokens] {len(input_ids)}")
    result = subprocess.run(cmd, cwd=root, env=env, text=True, capture_output=True)
    if result.stdout:
        print(result.stdout.rstrip())
    if result.stderr:
        print(result.stderr.rstrip())
    if result.returncode != 0:
        return result.returncode

    match = re.search(r"generated token ids:\s*([0-9\s-]+)", result.stdout)
    if not match:
        print("[decode] failed to parse generated token ids")
        return 2
    generated = [int(x) for x in match.group(1).split()]
    print(f"[generated_ids] {generated}")
    print("[answer]")
    print(tokenizer.decode(generated, skip_special_tokens=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
