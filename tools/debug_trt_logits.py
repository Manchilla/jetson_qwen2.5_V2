#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import torch


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Inspect TensorRT Qwen prefill/decode logits on Jetson.")
    p.add_argument("--root", default=".", help="Deployment root containing plans/, build/, models/.")
    p.add_argument("--prompt", default="简单介绍一下 Jetson Orin Nano。")
    p.add_argument("--topk", type=int, default=10)
    p.add_argument("--max-new-tokens", type=int, default=4)
    p.add_argument("--prefill-engine", default="plans/qwen2_5_1_5b_awq_prefill.plan")
    p.add_argument("--decode-engine", default="plans/qwen2_5_1_5b_awq_decode.plan")
    p.add_argument("--skip-decode", action="store_true")
    return p.parse_args()


def torch_dtype_for_trt(trt, dtype):
    if dtype == trt.float32:
        return torch.float32
    if dtype == trt.float16:
        return torch.float16
    if dtype == trt.int32:
        return torch.int32
    raise TypeError(f"Unsupported TensorRT dtype: {dtype}")


def load_engine(trt, root: Path, engine_path: Path):
    logger = trt.Logger(trt.Logger.WARNING)
    runtime = trt.Runtime(logger)
    engine = runtime.deserialize_cuda_engine(engine_path.read_bytes())
    if engine is None:
        raise RuntimeError(f"Failed to deserialize {engine_path}")
    context = engine.create_execution_context()
    if context is None:
        raise RuntimeError(f"Failed to create execution context for {engine_path}")
    names = [engine.get_tensor_name(i) for i in range(engine.num_io_tensors)]
    inputs = [name for name in names if engine.get_tensor_mode(name) == trt.TensorIOMode.INPUT]
    outputs = [name for name in names if engine.get_tensor_mode(name) == trt.TensorIOMode.OUTPUT]
    return engine, context, inputs, outputs


def describe_logits(tag: str, logits: torch.Tensor, tokenizer, topk: int) -> int:
    flat = logits.reshape(-1).float().cpu()
    finite = torch.isfinite(flat)
    finite_count = int(finite.sum().item())
    nan_count = int(torch.isnan(flat).sum().item())
    posinf_count = int(torch.isposinf(flat).sum().item())
    neginf_count = int(torch.isneginf(flat).sum().item())
    print(f"[{tag}] shape={tuple(logits.shape)} dtype={logits.dtype} numel={flat.numel()} finite={finite_count}/{flat.numel()}")
    print(f"[{tag}] nan={nan_count} +inf={posinf_count} -inf={neginf_count}")
    if finite_count:
        vals = flat[finite]
        print(
            f"[{tag}] min={float(vals.min()):.6g} max={float(vals.max()):.6g} "
            f"mean={float(vals.mean()):.6g} std={float(vals.std(unbiased=False)):.6g}"
        )
    else:
        print(f"[{tag}] all logits are non-finite")
        return 0
    safe = flat.clone()
    safe[~finite] = -math.inf
    k = min(topk, safe.numel())
    top_vals, top_ids = torch.topk(safe, k)
    print(f"[{tag}] top{k}:")
    for rank, (tid, val) in enumerate(zip(top_ids.tolist(), top_vals.tolist()), start=1):
        piece = ""
        if tokenizer is not None:
            try:
                piece = tokenizer.decode([int(tid)], skip_special_tokens=False)
            except Exception as exc:  # pragma: no cover - debug only
                piece = f"<decode-error {exc}>"
        print(f"  #{rank:02d} id={tid} logit={val:.6g} text={piece!r}")
    return int(top_ids[0].item())


def describe_tensor(tag: str, tensor: torch.Tensor) -> None:
    flat = tensor.reshape(-1).float().cpu()
    finite = torch.isfinite(flat)
    finite_count = int(finite.sum().item())
    nan_count = int(torch.isnan(flat).sum().item())
    posinf_count = int(torch.isposinf(flat).sum().item())
    neginf_count = int(torch.isneginf(flat).sum().item())
    print(f"[{tag}] shape={tuple(tensor.shape)} dtype={tensor.dtype} numel={flat.numel()} finite={finite_count}/{flat.numel()}")
    print(f"[{tag}] nan={nan_count} +inf={posinf_count} -inf={neginf_count}")
    if finite_count:
        vals = flat[finite]
        print(
            f"[{tag}] min={float(vals.min()):.6g} max={float(vals.max()):.6g} "
            f"mean={float(vals.mean()):.6g} std={float(vals.std(unbiased=False)):.6g}"
        )


def main() -> int:
    args = parse_args()
    root = Path(args.root).resolve()
    sys.path.insert(0, str(root / "engine"))
    from plugin_loader import load_plugin_library

    import tensorrt as trt
    from transformers import AutoTokenizer

    plugin_library = root / "build/plugins/libqwen_trt_plugins.so"
    load_plugin_library(plugin_library)

    tokenizer = AutoTokenizer.from_pretrained(root / "models/tokenizer", local_files_only=True)
    messages = [{"role": "user", "content": args.prompt}]
    prompt_text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    prompt_ids = tokenizer(prompt_text, add_special_tokens=False)["input_ids"]

    prefill_engine_path = root / args.prefill_engine
    decode_engine_path = root / args.decode_engine
    prefill_meta = json.loads(prefill_engine_path.with_suffix(prefill_engine_path.suffix + ".json").read_text(encoding="utf-8"))
    decode_meta = json.loads(decode_engine_path.with_suffix(decode_engine_path.suffix + ".json").read_text(encoding="utf-8"))
    prefill_seq_len = int(prefill_meta["seq_len"])
    max_seq_len = int(prefill_meta.get("max_seq_len") or 1024)
    pad = tokenizer.pad_token_id or 151643
    if len(prompt_ids) > prefill_seq_len:
        input_ids = prompt_ids[-prefill_seq_len:]
        pad_count = 0
        prompt_len = prefill_seq_len
    else:
        pad_count = prefill_seq_len - len(prompt_ids)
        input_ids = prompt_ids + [pad] * pad_count
        prompt_len = len(prompt_ids)
    last_token_index = prompt_len - 1

    print(f"[prompt] raw_tokens={len(prompt_ids)} prefill_seq_len={prefill_seq_len} right_pad={pad_count}")
    print(f"[prompt] last_token_index={last_token_index} prompt_len={prompt_len}")
    print(f"[prompt] tail_ids={input_ids[-16:]}")
    print(f"[prompt] tail_text={tokenizer.decode(input_ids[-64:], skip_special_tokens=False)!r}")

    prefill_engine, prefill_ctx, prefill_inputs, prefill_outputs = load_engine(
        trt, root, prefill_engine_path
    )
    print(f"[prefill] inputs={len(prefill_inputs)} outputs={prefill_outputs}")
    if not args.skip_decode:
        decode_engine, decode_ctx, decode_inputs, decode_outputs = load_engine(trt, root, decode_engine_path)
        print(f"[decode] inputs={len(decode_inputs)} outputs={decode_outputs}")

    cache_tensors: dict[str, torch.Tensor] = {}
    bindings: dict[str, torch.Tensor] = {
        "input_ids": torch.tensor([input_ids], device="cuda", dtype=torch.int32)
    }
    for name in prefill_inputs:
        if name == "input_ids":
            continue
        if name == "last_token_index":
            bindings[name] = torch.tensor([last_token_index], device="cuda", dtype=torch.int32)
            continue
        shape = tuple(prefill_ctx.get_tensor_shape(name))
        dtype = torch_dtype_for_trt(trt, prefill_engine.get_tensor_dtype(name))
        tensor = torch.zeros(shape, device="cuda", dtype=dtype)
        bindings[name] = tensor
        cache_tensors[name] = tensor

    prefill_output_name = prefill_outputs[0]
    prefill_out = torch.empty(
        tuple(prefill_ctx.get_tensor_shape(prefill_output_name)),
        device="cuda",
        dtype=torch_dtype_for_trt(trt, prefill_engine.get_tensor_dtype(prefill_output_name)),
    )
    for name, tensor in bindings.items():
        if not prefill_ctx.set_tensor_address(name, tensor.data_ptr()):
            raise RuntimeError(f"Failed to bind prefill {name}")
    prefill_ctx.set_tensor_address(prefill_output_name, prefill_out.data_ptr())
    torch.cuda.synchronize()
    if not prefill_ctx.execute_async_v3(torch.cuda.current_stream().cuda_stream):
        raise RuntimeError("prefill execute_async_v3 returned false")
    torch.cuda.synchronize()

    if prefill_output_name != "logits_last":
        describe_tensor("prefill_output", prefill_out)
        if args.skip_decode:
            return 0
    next_token = describe_logits("prefill", prefill_out, tokenizer, args.topk)
    if args.skip_decode:
        return 0
    generated = [next_token]
    print(f"[sample] prefill_next={next_token} text={tokenizer.decode([next_token], skip_special_tokens=False)!r}")

    decode_output_name = decode_outputs[0]
    decode_out = torch.empty(
        tuple(decode_ctx.get_tensor_shape(decode_output_name)),
        device="cuda",
        dtype=torch_dtype_for_trt(trt, decode_engine.get_tensor_dtype(decode_output_name)),
    )
    decode_token = torch.empty((1, 1), device="cuda", dtype=torch.int32)
    past_len = torch.empty((1,), device="cuda", dtype=torch.int32)
    if not decode_ctx.set_tensor_address("input_ids", decode_token.data_ptr()):
        raise RuntimeError("Failed to bind decode input_ids")
    if "past_len" in decode_inputs and not decode_ctx.set_tensor_address("past_len", past_len.data_ptr()):
        raise RuntimeError("Failed to bind decode past_len")
    for name in decode_inputs:
        if name in {"input_ids", "past_len"}:
            continue
        if name not in cache_tensors:
            raise RuntimeError(f"Decode cache input missing from prefill cache tensors: {name}")
        if not decode_ctx.set_tensor_address(name, cache_tensors[name].data_ptr()):
            raise RuntimeError(f"Failed to bind decode {name}")
    decode_ctx.set_tensor_address(decode_output_name, decode_out.data_ptr())

    current_len = prompt_len
    for step in range(1, args.max_new_tokens):
        decode_token.fill_(int(next_token))
        past_len.fill_(int(current_len))
        if not decode_ctx.execute_async_v3(torch.cuda.current_stream().cuda_stream):
            raise RuntimeError(f"decode step {step} execute_async_v3 returned false")
        torch.cuda.synchronize()
        current_len += 1
        next_token = describe_logits(f"decode_step{step}", decode_out, tokenizer, args.topk)
        generated.append(next_token)
        print(f"[sample] decode_step{step}_next={next_token} text={tokenizer.decode([next_token], skip_special_tokens=False)!r}")

    print(f"[generated] ids={generated}")
    print(f"[generated] text={tokenizer.decode(generated, skip_special_tokens=True)!r}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
