#!/usr/bin/env python3
from __future__ import annotations

import json
import sys
from pathlib import Path

import torch

from debug_trt_logits import load_engine, torch_dtype_for_trt


def run_engine(trt, engine, context, inputs: dict[str, torch.Tensor], output_name: str) -> torch.Tensor:
    for name, tensor in inputs.items():
        if not context.set_tensor_address(name, tensor.data_ptr()):
            raise RuntimeError(f"Failed to bind {name}")
    out_shape = tuple(context.get_tensor_shape(output_name))
    out_dtype = torch_dtype_for_trt(trt, engine.get_tensor_dtype(output_name))
    output = torch.empty(out_shape, device="cuda", dtype=out_dtype)
    if not context.set_tensor_address(output_name, output.data_ptr()):
        raise RuntimeError(f"Failed to bind output {output_name}")
    torch.cuda.synchronize()
    if not context.execute_async_v3(torch.cuda.current_stream().cuda_stream):
        raise RuntimeError("execute_async_v3 returned false")
    torch.cuda.synchronize()
    return output


def stats(tag: str, tensor: torch.Tensor) -> None:
    flat = tensor.reshape(-1).float()
    finite = torch.isfinite(flat)
    print(
        f"[{tag}] shape={tuple(tensor.shape)} dtype={tensor.dtype} "
        f"finite={int(finite.sum())}/{flat.numel()} "
        f"min={float(flat[finite].min()) if finite.any() else 'nan'} "
        f"max={float(flat[finite].max()) if finite.any() else 'nan'} "
        f"mean={float(flat[finite].mean()) if finite.any() else 'nan'} "
        f"std={float(flat[finite].std(unbiased=False)) if finite.any() else 'nan'}"
    )


def main() -> int:
    root = Path(".").resolve()
    sys.path.insert(0, str(root / "engine"))
    import tensorrt as trt
    from plugin_loader import load_plugin_library
    from transformers import AutoTokenizer

    load_plugin_library(root / "build/plugins/libqwen_trt_plugins.so")
    tokenizer = AutoTokenizer.from_pretrained(root / "models/tokenizer", local_files_only=True)
    messages = [{"role": "user", "content": "简单介绍一下 Jetson Orin Nano。"}]
    text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    prompt_ids = tokenizer(text, add_special_tokens=False)["input_ids"]

    meta = json.loads((root / "plans/debug_awq_plugin_input_norm.plan.json").read_text(encoding="utf-8"))
    seq_len = int(meta["seq_len"])
    pad = tokenizer.pad_token_id or 151643
    input_ids = ([pad] * max(0, seq_len - len(prompt_ids)) + prompt_ids)[-seq_len:]
    input_ids_t = torch.tensor([input_ids], device="cuda", dtype=torch.int32)

    norm_engine, norm_ctx, norm_inputs, norm_outputs = load_engine(trt, root, root / "plans/debug_awq_plugin_input_norm.plan")
    qproj_engine, qproj_ctx, qproj_inputs, qproj_outputs = load_engine(trt, root, root / "plans/debug_awq_plugin_q_proj.plan")
    single_engine_path = root / "plans/validate_q_proj_rank3_r256.plan"
    if not single_engine_path.exists():
        single_engine_path = root / "plans/validate_q_proj_r256.plan"
    single_engine, single_ctx, single_inputs, single_outputs = load_engine(trt, root, single_engine_path)

    norm_bindings = {"input_ids": input_ids_t}
    for name in norm_inputs:
        if name != "input_ids":
            shape = tuple(norm_ctx.get_tensor_shape(name))
            dtype = torch_dtype_for_trt(trt, norm_engine.get_tensor_dtype(name))
            norm_bindings[name] = torch.zeros(shape, device="cuda", dtype=dtype)
    norm = run_engine(trt, norm_engine, norm_ctx, norm_bindings, norm_outputs[0])
    stats("norm", norm)
    print("[first8_norm]", [float(x) for x in norm.reshape(-1).float()[:8].cpu()])

    single_out = run_engine(
        trt,
        single_engine,
        single_ctx,
        {single_inputs[0]: norm if len(tuple(single_ctx.get_tensor_shape(single_inputs[0]))) == 3 else norm.reshape(256, 1536).contiguous()},
        single_outputs[0],
    )
    stats("single_qproj_from_norm", single_out)

    qproj_bindings = {"input_ids": input_ids_t}
    for name in qproj_inputs:
        if name != "input_ids":
            shape = tuple(qproj_ctx.get_tensor_shape(name))
            dtype = torch_dtype_for_trt(trt, qproj_engine.get_tensor_dtype(name))
            qproj_bindings[name] = torch.zeros(shape, device="cuda", dtype=dtype)
    qproj = run_engine(trt, qproj_engine, qproj_ctx, qproj_bindings, qproj_outputs[0])
    stats("network_qproj", qproj)

    a = single_out.reshape(-1).float()
    b = qproj.reshape(-1).float()
    diff = (a - b).abs()
    stats("abs_diff", diff)
    print("[first8_single]", [float(x) for x in a[:8].cpu()])
    print("[first8_network]", [float(x) for x in b[:8].cpu()])
    print("[first8_diff]", [float(x) for x in diff[:8].cpu()])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
