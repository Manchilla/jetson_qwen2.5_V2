#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import torch

from build_utils import load_json


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Validate PC FP16 TensorRT logits against local HF FP16 Qwen.")
    p.add_argument("--engine", default="plans/fp16_pc_engine.plan")
    p.add_argument("--model-config", default="configs/model_config.json")
    p.add_argument("--fixtures", default="tests/fixtures/reference")
    p.add_argument("--case-index", type=int, default=0)
    p.add_argument("--output", default="reference/outputs/fp16_pc_engine_validation.json")
    p.add_argument("--min-cosine", type=float, default=0.98)
    p.add_argument("--max-mean-abs", type=float, default=1.0)
    return p.parse_args()


def resolve_root_path(root: Path, value: str | Path) -> Path:
    path = Path(value)
    return path if path.is_absolute() else root / path


def torch_dtype_for_trt(trt: Any, dtype: Any) -> torch.dtype:
    if dtype == trt.float32:
        return torch.float32
    if dtype == trt.float16:
        return torch.float16
    if dtype == trt.int32:
        return torch.int32
    raise TypeError(f"Unsupported TensorRT dtype: {dtype}")


def load_fixture_input(fixtures: Path, case_index: int, seq_len: int) -> tuple[np.ndarray, dict[str, Any]]:
    manifest = load_json(fixtures / "manifest.json")
    case = manifest["cases"][case_index]
    ids = np.load(fixtures / case["case_dir"] / "input_ids.npy").astype(np.int32)
    if ids.shape[1] < seq_len:
        pad = np.full((ids.shape[0], seq_len - ids.shape[1]), 151643, dtype=np.int32)
        ids = np.concatenate([ids, pad], axis=1)
    return ids[:, :seq_len], case


def run_trt_logits(engine_path: Path, input_ids_np: np.ndarray) -> np.ndarray:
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

    input_tensor = torch.from_numpy(input_ids_np).to(device="cuda", dtype=torch.int32).contiguous()
    output_shape = tuple(context.get_tensor_shape(output_name))
    output_dtype = torch_dtype_for_trt(trt, engine.get_tensor_dtype(output_name))
    output_tensor = torch.empty(output_shape, device="cuda", dtype=output_dtype)

    context.set_tensor_address(input_name, input_tensor.data_ptr())
    context.set_tensor_address(output_name, output_tensor.data_ptr())
    ok = context.execute_async_v3(torch.cuda.current_stream().cuda_stream)
    torch.cuda.synchronize()
    if not ok:
        raise RuntimeError("TensorRT execute_async_v3 returned false")

    logits = output_tensor.detach().float().cpu().numpy()
    del output_tensor, input_tensor, context, engine, runtime
    torch.cuda.empty_cache()
    return logits


def run_hf_output(
    model_dir: Path,
    input_ids_np: np.ndarray,
    *,
    output_hidden: bool,
    num_layers: int,
    total_layers: int,
) -> np.ndarray:
    from transformers import AutoModelForCausalLM

    model = AutoModelForCausalLM.from_pretrained(
        model_dir,
        torch_dtype=torch.float16,
        device_map=None,
        local_files_only=True,
        trust_remote_code=True,
    ).eval().to("cuda")
    input_ids = torch.from_numpy(input_ids_np).to(device="cuda", dtype=torch.long)
    captured: dict[str, torch.Tensor] = {}
    hook_handle = None
    if output_hidden and num_layers == total_layers:
        # Transformers records hidden_states[-1] after the final model.norm.
        # The debug TensorRT hidden engine intentionally stops before that norm,
        # so capture the norm input for apples-to-apples decoder validation.
        def capture_norm_input(_module: torch.nn.Module, inputs: tuple[torch.Tensor, ...]) -> None:
            captured["pre_final_norm"] = inputs[0].detach()

        hook_handle = model.model.norm.register_forward_pre_hook(capture_norm_input)
    with torch.inference_mode():
        outputs = model(input_ids=input_ids, use_cache=False, output_hidden_states=output_hidden)
    if hook_handle is not None:
        hook_handle.remove()
    if output_hidden:
        if num_layers == total_layers:
            out_tensor = captured["pre_final_norm"]
        else:
            # hidden_states[0] is the embedding output; hidden_states[n] is after
            # n decoder layers for n < total_layers.
            out_tensor = outputs.hidden_states[num_layers]
    else:
        # Compare the same last-token logits that the TensorRT graph exports.
        out_tensor = outputs.logits[:, -1, :]
    out = out_tensor.detach().float().cpu().numpy()
    del outputs, out_tensor, input_ids, model
    torch.cuda.empty_cache()
    return out


def topk(values: np.ndarray, k: int = 10) -> tuple[list[int], list[float]]:
    flat = values.reshape(-1)
    idx = np.argsort(flat)[-k:][::-1].astype(int)
    return idx.tolist(), flat[idx].astype(float).tolist()


def main() -> int:
    args = parse_args()
    root = Path(__file__).resolve().parents[1]
    engine_path = resolve_root_path(root, args.engine)
    model_config = load_json(resolve_root_path(root, args.model_config))
    model_dir = resolve_root_path(root, model_config["hf_model_dir"])
    metadata = load_json(engine_path.with_suffix(engine_path.suffix + ".json"))
    output_hidden = bool(metadata.get("output_hidden"))
    if not output_hidden and not metadata.get("is_final_qwen_engine"):
        raise ValueError("Logits validation expects a full-layer final engine")
    seq_len = int(metadata["seq_len"])
    num_layers = int(metadata["num_layers"])
    total_layers = int(metadata["total_layers"])
    input_ids_np, case = load_fixture_input(resolve_root_path(root, args.fixtures), args.case_index, seq_len)

    trt_output = run_trt_logits(engine_path, input_ids_np)
    hf_output = run_hf_output(
        model_dir,
        input_ids_np,
        output_hidden=output_hidden,
        num_layers=num_layers,
        total_layers=total_layers,
    )
    if trt_output.shape != hf_output.shape:
        raise ValueError(f"Shape mismatch: TRT {trt_output.shape}, HF {hf_output.shape}")

    diff = trt_output - hf_output
    trt_flat = trt_output.reshape(-1).astype(np.float64)
    hf_flat = hf_output.reshape(-1).astype(np.float64)
    cosine = float(np.dot(trt_flat, hf_flat) / (np.linalg.norm(trt_flat) * np.linalg.norm(hf_flat)))
    trt_top_idx, trt_top_val = topk(trt_output)
    hf_top_idx, hf_top_val = topk(hf_output)
    top_overlap = len(set(trt_top_idx) & set(hf_top_idx))

    result = {
        "engine": str(engine_path),
        "case_id": case["id"],
        "target": "hidden_states" if output_hidden else "last_token_logits",
        "seq_len": seq_len,
        "num_layers": num_layers,
        "trt_finite": bool(np.isfinite(trt_output).all()),
        "hf_finite": bool(np.isfinite(hf_output).all()),
        "shape": list(trt_output.shape),
        "cosine": cosine,
        "max_abs_error": float(np.max(np.abs(diff))),
        "mean_abs_error": float(np.mean(np.abs(diff))),
        "top10_overlap": top_overlap,
        "trt_top10_indices": trt_top_idx,
        "hf_top10_indices": hf_top_idx,
        "trt_top10_values": trt_top_val,
        "hf_top10_values": hf_top_val,
        "passed": bool(
            np.isfinite(trt_output).all()
            and np.isfinite(hf_output).all()
            and cosine >= args.min_cosine
            and float(np.mean(np.abs(diff))) <= args.max_mean_abs
        ),
        "thresholds": {"min_cosine": args.min_cosine, "max_mean_abs": args.max_mean_abs},
    }

    print(json.dumps(result, ensure_ascii=False, indent=2))
    out_path = resolve_root_path(root, args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return 0 if result["passed"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
