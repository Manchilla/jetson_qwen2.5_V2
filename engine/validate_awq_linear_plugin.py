#!/usr/bin/env python3
from __future__ import annotations

import argparse
import ctypes
import json
from pathlib import Path

import numpy as np
import torch

from awq_weight_loader import AWQDequantFP16WeightLoader, AWQWeightLoader
from build_utils import write_json


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Build and validate a single AWQLinearPlugin TensorRT engine.")
    p.add_argument("--awq-model-dir", default="models/awq_qwen2.5_1.5b")
    p.add_argument("--plugin-library", default="build/plugins/libqwen_trt_plugins.so")
    p.add_argument("--prefix", default="model.layers.0.self_attn.q_proj")
    p.add_argument("--output", default="plans/awq_linear_plugin_validation.plan")
    p.add_argument("--report", default="reference/outputs/awq_linear_plugin_validation.json")
    p.add_argument("--rows", type=int, default=1)
    p.add_argument("--rank3", action="store_true", help="Use input shape (1, rows, in_features) instead of (rows, in_features).")
    p.add_argument("--group-size", type=int, default=128)
    return p.parse_args()


def main() -> int:
    args = parse_args()
    import tensorrt as trt

    root = Path(__file__).resolve().parents[1]
    awq_dir = Path(args.awq_model_dir)
    if not awq_dir.is_absolute():
        awq_dir = root / awq_dir
    plugin_library = Path(args.plugin_library)
    if not plugin_library.is_absolute():
        plugin_library = root / plugin_library
    output = Path(args.output)
    if not output.is_absolute():
        output = root / output
    report = Path(args.report)
    if not report.is_absolute():
        report = root / report

    plugin_lib = ctypes.CDLL(str(plugin_library))
    plugin_lib.qwen_awq_linear_w4a16_fp16.argtypes = [
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_void_p,
    ]
    plugin_lib.qwen_awq_linear_w4a16_fp16.restype = ctypes.c_int
    registry = trt.get_plugin_registry()
    creator = registry.get_plugin_creator("AWQLinearPlugin", "1", "")
    if creator is None:
        raise RuntimeError("AWQLinearPlugin creator was not registered")

    awq = AWQWeightLoader(awq_dir)
    pack = awq.linear_pack(args.prefix)
    qweight = np.ascontiguousarray(pack["qweight"].reshape(-1).astype(np.int32))
    qzeros = np.ascontiguousarray(pack["qzeros"].reshape(-1).astype(np.int32))
    scales = np.ascontiguousarray(pack["scales"].reshape(-1).astype(np.float16))
    scales_bits = np.ascontiguousarray(scales.view(np.int16))
    in_features = int(pack["qweight"].shape[0])
    out_features = int(pack["qweight"].shape[1] * 8)

    fields = [
        trt.PluginField("qweight", qweight, trt.PluginFieldType.INT32),
        trt.PluginField("qzeros", qzeros, trt.PluginFieldType.INT32),
        trt.PluginField("scales", scales_bits, trt.PluginFieldType.INT16),
        trt.PluginField("in_features", np.array([in_features], dtype=np.int32), trt.PluginFieldType.INT32),
        trt.PluginField("out_features", np.array([out_features], dtype=np.int32), trt.PluginFieldType.INT32),
        trt.PluginField("group_size", np.array([args.group_size], dtype=np.int32), trt.PluginFieldType.INT32),
    ]
    plugin = creator.create_plugin("awq_linear_validation", trt.PluginFieldCollection(fields))
    if plugin is None:
        raise RuntimeError("Failed to create AWQLinearPlugin")

    logger = trt.Logger(trt.Logger.INFO)
    builder = trt.Builder(logger)
    network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.EXPLICIT_BATCH))
    config = builder.create_builder_config()
    if hasattr(config, "set_flag"):
        config.set_flag(trt.BuilderFlag.FP16)
    if hasattr(config, "set_memory_pool_limit"):
        config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, 256 << 20)

    input_shape = (1, args.rows, in_features) if args.rank3 else (args.rows, in_features)
    output_shape = (1, args.rows, out_features) if args.rank3 else (args.rows, out_features)
    x = network.add_input("x", trt.float16, input_shape)
    layer = network.add_plugin_v2([x], plugin)
    layer.precision = trt.float16
    layer.set_output_type(0, trt.float16)
    y = layer.get_output(0)
    try:
        y.dtype = trt.float16
    except AttributeError:
        pass
    y.name = "y"
    network.mark_output(y)
    try:
        network.get_output(0).dtype = trt.float16
    except AttributeError:
        pass

    serialized = builder.build_serialized_network(network, config)
    if serialized is None:
        raise RuntimeError("TensorRT failed to build AWQLinearPlugin validation engine")
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_bytes(bytes(serialized))

    runtime = trt.Runtime(logger)
    engine = runtime.deserialize_cuda_engine(output.read_bytes())
    if engine is None:
        raise RuntimeError("Failed to deserialize validation engine")
    context = engine.create_execution_context()
    names = [engine.get_tensor_name(i) for i in range(engine.num_io_tensors)]
    inputs = [name for name in names if engine.get_tensor_mode(name) == trt.TensorIOMode.INPUT]
    outputs = [name for name in names if engine.get_tensor_mode(name) == trt.TensorIOMode.OUTPUT]
    if len(inputs) != 1 or len(outputs) != 1:
        raise RuntimeError(f"Unexpected engine IO tensors: inputs={inputs} outputs={outputs}")
    input_name = inputs[0]
    output_name = outputs[0]
    output_dtype = engine.get_tensor_dtype(output_name)
    if output_dtype != trt.float16:
        raise RuntimeError(f"Expected FP16 plugin output, got {output_dtype}")

    torch.manual_seed(123)
    x_t = torch.randn(input_shape, device="cuda", dtype=torch.float16)
    y_t = torch.empty(output_shape, device="cuda", dtype=torch.float16)
    torch.cuda.synchronize()

    qweight_t = torch.from_numpy(qweight).cuda()
    qzeros_t = torch.from_numpy(qzeros).cuda()
    scales_t = torch.from_numpy(scales).cuda()
    direct_t = torch.empty(output_shape, device="cuda", dtype=torch.float16)
    direct_status = plugin_lib.qwen_awq_linear_w4a16_fp16(
        ctypes.c_void_p(x_t.data_ptr()),
        ctypes.c_void_p(qweight_t.data_ptr()),
        ctypes.c_void_p(qzeros_t.data_ptr()),
        ctypes.c_void_p(scales_t.data_ptr()),
        ctypes.c_void_p(direct_t.data_ptr()),
        args.rows,
        in_features,
        out_features,
        args.group_size,
        ctypes.c_void_p(torch.cuda.current_stream().cuda_stream),
    )
    torch.cuda.synchronize()
    if direct_status != 0:
        raise RuntimeError(f"Direct qwen_awq_linear_w4a16_fp16 returned CUDA error code {direct_status}")

    if not context.set_tensor_address(input_name, x_t.data_ptr()):
        raise RuntimeError(f"Failed to bind input tensor {input_name}")
    if not context.set_tensor_address(output_name, y_t.data_ptr()):
        raise RuntimeError(f"Failed to bind output tensor {output_name}")
    ok = context.execute_async_v3(torch.cuda.current_stream().cuda_stream)
    torch.cuda.synchronize()
    if not ok:
        raise RuntimeError("TensorRT execute_async_v3 returned false")

    dequant = AWQDequantFP16WeightLoader(awq_dir)
    weight, _ = dequant.linear(args.prefix)
    ref = x_t.float().cpu().numpy() @ weight.T.astype(np.float32)
    actual = y_t.float().cpu().numpy()
    direct = direct_t.float().cpu().numpy()
    diff = np.abs(ref - actual)
    direct_diff = np.abs(ref - direct)
    max_flat = int(diff.reshape(-1).argmax())
    result = {
        "ok": bool(np.isfinite(actual).all() and diff.mean() < 0.25),
        "prefix": args.prefix,
        "rows": args.rows,
        "in_features": in_features,
        "out_features": out_features,
        "group_size": args.group_size,
        "plan_path": str(output),
        "plan_size_mb": output.stat().st_size / (1024 * 1024),
        "input_name": input_name,
        "output_name": output_name,
        "output_dtype": str(output_dtype),
        "input_data_ptr": int(x_t.data_ptr()),
        "output_data_ptr": int(y_t.data_ptr()),
        "mean_abs_error": float(diff.mean()),
        "max_abs_error": float(diff.max()),
        "direct_mean_abs_error": float(direct_diff.mean()),
        "direct_max_abs_error": float(direct_diff.max()),
        "max_abs_error_index": max_flat,
        "reference_first8": [float(x) for x in ref.reshape(-1)[:8]],
        "direct_first8": [float(x) for x in direct.reshape(-1)[:8]],
        "actual_first8": [float(x) for x in actual.reshape(-1)[:8]],
        "diff_first8": [float(x) for x in diff.reshape(-1)[:8]],
        "reference_at_max": float(ref.reshape(-1)[max_flat]),
        "actual_at_max": float(actual.reshape(-1)[max_flat]),
        "finite": bool(np.isfinite(actual).all()),
    }
    print(json.dumps(result, ensure_ascii=False, indent=2))
    write_json(report, result)
    return 0 if result["ok"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
