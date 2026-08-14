#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

from transformers import AutoTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common.project import dump_json, iter_jsonl, load_json, prompt_to_text, resolve_path


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Quantize Qwen2.5-1.5B with AutoAWQ W4A16.")
    p.add_argument("--config", default="configs/model_config.json")
    p.add_argument("--calibration", default="data/awq_calibration_seed.jsonl")
    p.add_argument("--output-dir", default="models/awq_qwen2.5_1.5b")
    p.add_argument("--w-bit", type=int, default=4)
    p.add_argument("--q-group-size", type=int, default=128)
    p.add_argument("--zero-point", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--version", default="GEMM", choices=["GEMM", "GEMV"])
    p.add_argument("--max-calib-samples", type=int, default=128)
    p.add_argument("--max-calib-seq-len", type=int, default=512)
    p.add_argument("--n-parallel-calib-samples", type=int, default=1)
    p.add_argument("--device-map", default="auto")
    p.add_argument("--export-compatible", action="store_true")
    return p.parse_args()


def main() -> int:
    args = parse_args()
    cfg = load_json(args.config)
    model_dir = resolve_path(cfg["hf_model_dir"])
    output_dir = resolve_path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    #引入AutoAWQ模块，用于量化模型
    try:
        from awq import AutoAWQForCausalLM
    except Exception as exc:
        raise RuntimeError("AutoAWQ import failed. Activate /home/manchill/trt_env first.") from exc

    tokenizer = AutoTokenizer.from_pretrained(model_dir, trust_remote_code=True, use_fast=True)
    calib_texts = [
        prompt_to_text(tokenizer, item["messages"], add_generation_prompt=False)
        for item in iter_jsonl(args.calibration)
    ]
    calib_texts = calib_texts[: args.max_calib_samples]

    quant_config = {
        "zero_point": args.zero_point,
        "q_group_size": args.q_group_size,
        "w_bit": args.w_bit,
        "version": args.version,
    }

    # Quantization is intentionally kept as a PC/WSL step. The Jetson target
    # should consume the saved qweight/scales/zeros rather than recalibrating.
    #9.加载原始FP16模型
    model = AutoAWQForCausalLM.from_pretrained(
        str(model_dir),
        torch_dtype="auto",
        trust_remote_code=True,
        safetensors=True,
        device_map=args.device_map,
        low_cpu_mem_usage=True,
    )
    #10.awq触发量化
    model.quantize(
        tokenizer,
        quant_config=quant_config,
        calib_data=calib_texts,
        max_calib_samples=len(calib_texts),
        max_calib_seq_len=args.max_calib_seq_len,
        n_parallel_calib_samples=args.n_parallel_calib_samples,
        export_compatible=args.export_compatible,
    )
    model.save_quantized(str(output_dir), safetensors=True, shard_size="5GB")
    tokenizer.save_pretrained(output_dir)

    dump_json(
        output_dir / "quantization_run.json",
        {
            "source_model_dir": str(model_dir),
            "calibration": args.calibration,
            "calibration_samples": len(calib_texts),
            "max_calib_seq_len": args.max_calib_seq_len,
            "quant_config": quant_config,
            "export_compatible": args.export_compatible,
        },
    )

    # Keep tokenizer files in the task-book tokenizer directory as well. This
    # makes rsync rules simple and explicit for Jetson deployment.
    tokenizer_dir = resolve_path("models/tokenizer")
    tokenizer_dir.mkdir(parents=True, exist_ok=True)
    for name in ["tokenizer.json", "tokenizer_config.json", "vocab.json", "merges.txt", "generation_config.json"]:
        src = output_dir / name
        if src.exists():
            shutil.copy2(src, tokenizer_dir / name)

    print(f"[awq] saved quantized model to {output_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
