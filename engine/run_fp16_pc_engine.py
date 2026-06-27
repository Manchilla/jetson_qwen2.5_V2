#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Run a PC FP16 TensorRT engine against exported reference fixtures.")
    p.add_argument("--engine", required=True)
    p.add_argument("--fixtures", default="tests/fixtures/reference")
    p.add_argument("--case-index", type=int, default=0)
    p.add_argument("--output", default="")
    p.add_argument("--indices", default="", help="Comma-separated flat output indices to include in the JSON report.")
    return p.parse_args()


def tensor_names(engine) -> list[str]:
    return [engine.get_tensor_name(i) for i in range(engine.num_io_tensors)]


def torch_dtype_for_trt(trt, dtype):
    if dtype == trt.float32:
        return torch.float32
    if dtype == trt.float16:
        return torch.float16
    if dtype == trt.int32:
        return torch.int32
    raise TypeError(f"Unsupported TensorRT dtype for torch allocation: {dtype}")


def main() -> int:
    args = parse_args()
    import tensorrt as trt

    root = Path(__file__).resolve().parents[1]
    engine_path = Path(args.engine)
    if not engine_path.is_absolute():
        engine_path = root / engine_path
    fixtures = Path(args.fixtures)
    if not fixtures.is_absolute():
        fixtures = root / fixtures

    manifest = json.loads((fixtures / "manifest.json").read_text(encoding="utf-8"))
    case = manifest["cases"][args.case_index]
    case_dir = fixtures / case["case_dir"]
    metadata = json.loads((engine_path.with_suffix(engine_path.suffix + ".json")).read_text(encoding="utf-8"))
    seq_len = int(metadata["seq_len"])

    input_ids_np = np.load(case_dir / "input_ids.npy").astype(np.int32)
    if input_ids_np.shape[1] < seq_len:
        pad = np.full((1, seq_len - input_ids_np.shape[1]), 151643, dtype=np.int32)
        input_ids_np = np.concatenate([input_ids_np, pad], axis=1)
    input_ids_np = input_ids_np[:, :seq_len]

    logger = trt.Logger(trt.Logger.WARNING)
    runtime = trt.Runtime(logger)
    engine = runtime.deserialize_cuda_engine(engine_path.read_bytes())
    if engine is None:
        raise RuntimeError(f"Failed to deserialize {engine_path}")
    context = engine.create_execution_context()

    names = tensor_names(engine)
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

    out = output_tensor.detach().float().cpu().numpy()
    if out.ndim == 2:
        score_vec = out[0]
    else:
        score_vec = out.reshape(-1)
    topk_idx = np.argsort(score_vec)[-8:][::-1].astype(int).tolist()
    topk_val = score_vec[topk_idx].astype(float).tolist()
    result = {
        "engine": str(engine_path),
        "case_id": case["id"],
        "seq_len": seq_len,
        "num_layers": metadata["num_layers"],
        "is_final_qwen_engine": metadata["is_final_qwen_engine"],
        "finite": bool(np.isfinite(out).all()),
        "shape": list(out.shape),
        "output_dtype": str(output_dtype),
        "topk_indices": topk_idx,
        "topk_values": topk_val,
    }
    if args.indices:
        selected = [int(x) for x in args.indices.split(",") if x.strip()]
        flat = out.reshape(-1)
        result["selected_indices"] = selected
        result["selected_values"] = [float(flat[i]) for i in selected]
    print(json.dumps(result, ensure_ascii=False, indent=2))
    if args.output:
        out_path = Path(args.output)
        if not out_path.is_absolute():
            out_path = root / out_path
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return 0 if result["finite"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
