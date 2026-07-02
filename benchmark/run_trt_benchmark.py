#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "engine"))
from plugin_loader import load_plugin_library


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Benchmark a TensorRT Qwen plan with synthetic batch=1 inputs.")
    p.add_argument("--engine", required=True)
    p.add_argument("--kind", choices=["prefill", "decode"], required=True)
    p.add_argument("--iterations", type=int, default=20)
    p.add_argument("--warmup", type=int, default=5)
    p.add_argument("--context", type=int, default=0, help="0 uses engine metadata seq_len.")
    p.add_argument("--plugin-library", default="")
    p.add_argument("--output", default="")
    return p.parse_args()


def torch_dtype_for_trt(trt, dtype):
    if dtype == trt.float32:
        return torch.float32
    if dtype == trt.float16:
        return torch.float16
    if dtype == trt.int32:
        return torch.int32
    raise TypeError(f"Unsupported TensorRT dtype: {dtype}")


def main() -> int:
    args = parse_args()
    import tensorrt as trt

    engine_path = Path(args.engine).resolve()
    root = Path(__file__).resolve().parents[1]
    plugin_library = Path(args.plugin_library) if args.plugin_library else root / "build/plugins/libqwen_trt_plugins.so"
    if plugin_library.exists():
        load_plugin_library(plugin_library)
    metadata_path = engine_path.with_suffix(engine_path.suffix + ".json")
    metadata = json.loads(metadata_path.read_text(encoding="utf-8")) if metadata_path.exists() else {}
    seq_len = int(metadata.get("seq_len") or (1 if args.kind == "decode" else 256))
    context_tokens = int(args.context or metadata.get("context_tokens") or seq_len)
    batch = int(metadata.get("batch_size", 1))
    if batch != 1:
        raise ValueError(f"benchmark expects batch=1, got {batch}")

    logger = trt.Logger(trt.Logger.WARNING)
    runtime = trt.Runtime(logger)
    engine = runtime.deserialize_cuda_engine(engine_path.read_bytes())
    if engine is None:
        raise RuntimeError(f"Failed to deserialize {engine_path}")
    context = engine.create_execution_context()

    names = [engine.get_tensor_name(i) for i in range(engine.num_io_tensors)]
    inputs = [name for name in names if engine.get_tensor_mode(name) == trt.TensorIOMode.INPUT]
    outputs = [name for name in names if engine.get_tensor_mode(name) == trt.TensorIOMode.OUTPUT]
    if "input_ids" not in inputs:
        raise RuntimeError(f"Expected input_ids tensor, got {inputs}")
    output_name = outputs[0]

    input_shape = (batch, seq_len)
    declared_input_shape = tuple(engine.get_tensor_shape("input_ids"))
    fixed_decode_shape = False
    if args.kind == "decode":
        if seq_len != 1 or declared_input_shape != input_shape:
            raise RuntimeError(
                f"Decode benchmark requires a fixed input_ids shape {input_shape}, got {declared_input_shape}"
            )
        fixed_decode_shape = True
    if -1 in declared_input_shape:
        context.set_input_shape("input_ids", input_shape)
    bindings: dict[str, torch.Tensor] = {
        "input_ids": torch.randint(0, int(metadata.get("vocab_size", 151936)), input_shape, device="cuda", dtype=torch.int32)
    }
    for name in inputs:
        if name == "input_ids":
            continue
        shape = tuple(context.get_tensor_shape(name))
        dtype = torch_dtype_for_trt(trt, engine.get_tensor_dtype(name))
        if name == "past_len":
            bindings[name] = torch.tensor([max(0, context_tokens - 1)], device="cuda", dtype=dtype)
        else:
            bindings[name] = torch.zeros(shape, device="cuda", dtype=dtype)

    output_shape = tuple(context.get_tensor_shape(output_name))
    if any(dim < 0 for dim in output_shape):
        raise RuntimeError(f"Output shape is still dynamic after input binding: {output_shape}")
    output_tensor = torch.empty(output_shape, device="cuda", dtype=torch_dtype_for_trt(trt, engine.get_tensor_dtype(output_name)))

    for name, tensor in bindings.items():
        if not context.set_tensor_address(name, tensor.data_ptr()):
            raise RuntimeError(f"Failed to bind input tensor {name}")
    context.set_tensor_address(output_name, output_tensor.data_ptr())
    binding_ptrs = {name: tensor.data_ptr() for name, tensor in bindings.items()}
    output_ptr = output_tensor.data_ptr()

    torch.cuda.synchronize()
    benchmark_stream = torch.cuda.Stream()
    stream_ptr = benchmark_stream.cuda_stream
    torch.cuda.reset_peak_memory_stats()
    with torch.cuda.stream(benchmark_stream):
        for _ in range(args.warmup):
            if not context.execute_async_v3(stream_ptr):
                raise RuntimeError("TensorRT warmup execute_async_v3 returned false")
    benchmark_stream.synchronize()

    start_events = [torch.cuda.Event(enable_timing=True) for _ in range(args.iterations)]
    end_events = [torch.cuda.Event(enable_timing=True) for _ in range(args.iterations)]
    start_total = time.perf_counter()
    with torch.cuda.stream(benchmark_stream):
        for i in range(args.iterations):
            start_events[i].record(benchmark_stream)
            if not context.execute_async_v3(stream_ptr):
                raise RuntimeError("TensorRT execute_async_v3 returned false")
            end_events[i].record(benchmark_stream)
    benchmark_stream.synchronize()
    total_s = time.perf_counter() - start_total
    latencies_ms = [float(start_events[i].elapsed_time(end_events[i])) for i in range(args.iterations)]
    bindings_reused = all(tensor.data_ptr() == binding_ptrs[name] for name, tensor in bindings.items())
    bindings_reused = bindings_reused and output_tensor.data_ptr() == output_ptr

    measured_tokens = seq_len if args.kind == "prefill" else 1
    token_s = (measured_tokens * args.iterations) / total_s if total_s > 0 else 0.0
    result = {
        "engine": str(engine_path),
        "kind": args.kind,
        "batch_size": batch,
        "context_tokens": context_tokens,
        "input_seq_len": seq_len,
        "weight_quantization": metadata.get("weight_quantization", "unknown"),
        "activation_dtype": metadata.get("activation_dtype", "unknown"),
        "engine_kind": metadata.get("engine_kind", "unknown"),
        "is_final_qwen_engine": bool(metadata.get("is_final_qwen_engine", False)),
        "iterations": args.iterations,
        "warmup": args.warmup,
        "latency_ms_mean": float(statistics.mean(latencies_ms)),
        "latency_ms_median": float(statistics.median(latencies_ms)),
        "latency_ms_min": float(min(latencies_ms)),
        "latency_ms_max": float(max(latencies_ms)),
        "tokens_per_second": float(token_s),
        "torch_cuda_peak_allocated_mb": float(torch.cuda.max_memory_allocated() / (1024 * 1024)),
        "engine_size_mb": float(engine_path.stat().st_size / (1024 * 1024)),
        "bindings_reused": bool(bindings_reused),
        "fixed_decode_shape": bool(fixed_decode_shape),
    }
    print(json.dumps(result, ensure_ascii=False, indent=2))
    if args.output:
        out = Path(args.output)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
