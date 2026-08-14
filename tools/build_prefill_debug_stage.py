#!/usr/bin/env python3
from __future__ import annotations

import argparse
import sys
from pathlib import Path


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Build a Qwen prefill debug-stage TensorRT plan.")
    p.add_argument("--root", default=".")
    p.add_argument("--output", required=True)
    p.add_argument("--debug-stage", required=True)
    p.add_argument("--seq-len", type=int, default=256)
    p.add_argument("--num-layers", type=int, default=1)
    p.add_argument("--weight-source", choices=["awq_plugin", "awq_dequant", "fp16"], default="awq_plugin")
    return p.parse_args()


def main() -> int:
    args = parse_args()
    root = Path(args.root).resolve()
    sys.path.insert(0, str(root / "engine"))

    import tensorrt as trt
    from build_utils import load_json, write_json
    from network_builder import build_network
    from plugin_loader import load_plugin_library

    model_config = load_json(root / "configs/model_config.json")
    build_config = load_json(root / "configs/build_config.json")
    model_dir = root / model_config["awq_model_dir"]
    output = root / args.output
    output.parent.mkdir(parents=True, exist_ok=True)
    plugin_library = root / "build/plugins/libqwen_trt_plugins.so"
    if plugin_library.exists():
        load_plugin_library(plugin_library)

    logger = trt.Logger(trt.Logger.INFO)
    builder = trt.Builder(logger)
    network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.EXPLICIT_BATCH))
    config = builder.create_builder_config()
    meta = build_network(
        trt,
        builder,
        network,
        config,
        mode="prefill",
        model_config=model_config,
        model_dir=model_dir,
        seq_len=args.seq_len,
        num_layers=args.num_layers,
        output_hidden=False,
        debug_stage=args.debug_stage,
        weight_source=args.weight_source,
        lm_head_fp32=False,
    )

    print(
        f"[debug-build] stage={args.debug_stage} seq_len={args.seq_len} "
        f"layers={meta['num_layers']} weight_source={args.weight_source}"
    )
    serialized = builder.build_serialized_network(network, config)
    if serialized is None:
        raise RuntimeError("TensorRT failed to build debug prefill engine")
    output.write_bytes(bytes(serialized))
    meta.update({"plan_path": str(output), "model_dir": str(model_dir)})
    write_json(output.with_suffix(output.suffix + ".json"), meta)
    print(f"[debug-build] wrote {output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
