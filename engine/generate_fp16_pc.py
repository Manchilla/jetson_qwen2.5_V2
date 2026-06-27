#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import torch

from build_utils import load_json
from run_fp16_pc_engine import torch_dtype_for_trt


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Greedy rolling-window generation smoke test for the PC FP16 engine.")
    p.add_argument("--engine", default="plans/fp16_pc_engine.plan")
    p.add_argument("--model-config", default="configs/model_config.json")
    p.add_argument("--fixtures", default="tests/fixtures/reference")
    p.add_argument("--case-index", type=int, default=0)
    p.add_argument("--max-new-tokens", type=int, default=16)
    p.add_argument("--output", default="reference/outputs/fp16_pc_engine_generation.json")
    p.add_argument("--compare-hf", action="store_true")
    return p.parse_args()


def resolve(root: Path, path: str | Path) -> Path:
    p = Path(path)
    return p if p.is_absolute() else root / p


def load_case(fixtures: Path, case_index: int) -> tuple[np.ndarray, dict[str, Any]]:
    manifest = load_json(fixtures / "manifest.json")
    case = manifest["cases"][case_index]
    ids = np.load(fixtures / case["case_dir"] / "input_ids.npy").astype(np.int64)
    return ids.reshape(-1), case


def run_trt_tokens(engine_path: Path, seed_ids: list[int], seq_len: int, steps: int) -> list[int]:
    import tensorrt as trt

    logger = trt.Logger(trt.Logger.WARNING)
    runtime = trt.Runtime(logger)
    engine = runtime.deserialize_cuda_engine(engine_path.read_bytes())
    if engine is None:
        raise RuntimeError(f"Failed to deserialize {engine_path}")
    context = engine.create_execution_context()
    names = [engine.get_tensor_name(i) for i in range(engine.num_io_tensors)]
    input_name = next(name for name in names if engine.get_tensor_mode(name) == trt.TensorIOMode.INPUT)
    output_name = next(name for name in names if engine.get_tensor_mode(name) == trt.TensorIOMode.OUTPUT)
    output_shape = tuple(context.get_tensor_shape(output_name))
    output_dtype = torch_dtype_for_trt(trt, engine.get_tensor_dtype(output_name))
    output_tensor = torch.empty(output_shape, device="cuda", dtype=output_dtype)

    generated: list[int] = []
    tokens = list(seed_ids)
    for _ in range(steps):
        window = np.asarray(tokens[-seq_len:], dtype=np.int32).reshape(1, seq_len)
        input_tensor = torch.from_numpy(window).to(device="cuda", dtype=torch.int32).contiguous()
        context.set_tensor_address(input_name, input_tensor.data_ptr())
        context.set_tensor_address(output_name, output_tensor.data_ptr())
        ok = context.execute_async_v3(torch.cuda.current_stream().cuda_stream)
        torch.cuda.synchronize()
        if not ok:
            raise RuntimeError("TensorRT execute_async_v3 returned false")
        next_id = int(torch.argmax(output_tensor.float(), dim=-1).item())
        generated.append(next_id)
        tokens.append(next_id)

    del output_tensor, context, engine, runtime
    torch.cuda.empty_cache()
    return generated


def run_hf_tokens(model_dir: Path, seed_ids: list[int], seq_len: int, steps: int) -> list[int]:
    from transformers import AutoModelForCausalLM

    model = AutoModelForCausalLM.from_pretrained(
        model_dir,
        torch_dtype=torch.float16,
        device_map=None,
        local_files_only=True,
        trust_remote_code=True,
    ).eval().to("cuda")
    generated: list[int] = []
    tokens = list(seed_ids)
    with torch.inference_mode():
        for _ in range(steps):
            window = torch.tensor([tokens[-seq_len:]], device="cuda", dtype=torch.long)
            logits = model(input_ids=window, use_cache=False).logits[:, -1, :]
            next_id = int(torch.argmax(logits.float(), dim=-1).item())
            generated.append(next_id)
            tokens.append(next_id)
    del model
    torch.cuda.empty_cache()
    return generated


def main() -> int:
    args = parse_args()
    root = Path(__file__).resolve().parents[1]
    engine_path = resolve(root, args.engine)
    metadata = load_json(engine_path.with_suffix(engine_path.suffix + ".json"))
    seq_len = int(metadata["seq_len"])
    if not metadata.get("is_final_qwen_engine"):
        raise ValueError("Generation requires the full final logits engine")
    if args.max_new_tokens < 1 or args.max_new_tokens > 32:
        raise ValueError("--max-new-tokens must be in [1, 32] for the stage-6 PC smoke test")

    model_config = load_json(resolve(root, args.model_config))
    model_dir = resolve(root, model_config["hf_model_dir"])
    seed, case = load_case(resolve(root, args.fixtures), args.case_index)
    if seed.shape[0] < seq_len:
        raise ValueError(f"Fixture has only {seed.shape[0]} tokens; need at least seq_len={seq_len}")
    seed_ids = seed[:seq_len].astype(int).tolist()

    trt_tokens = run_trt_tokens(engine_path, seed_ids, seq_len, args.max_new_tokens)
    result: dict[str, Any] = {
        "engine": str(engine_path),
        "case_id": case["id"],
        "seq_len": seq_len,
        "max_new_tokens": args.max_new_tokens,
        "trt_token_ids": trt_tokens,
    }
    if args.compare_hf:
        hf_tokens = run_hf_tokens(model_dir, seed_ids, seq_len, args.max_new_tokens)
        result["hf_token_ids"] = hf_tokens
        result["token_match_count"] = sum(a == b for a, b in zip(trt_tokens, hf_tokens))
        result["passed"] = trt_tokens == hf_tokens
    else:
        result["passed"] = True

    out_path = resolve(root, args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0 if result["passed"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
