#!/usr/bin/env python3
from __future__ import annotations

import argparse
import sys
from pathlib import Path

from build_utils import load_json, write_json
from network_builder import build_network


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Build PC FP16 TensorRT engine for Qwen graph design validation.")
    p.add_argument("--model-config", default="configs/model_config.json")
    p.add_argument("--output", default="plans/fp16_pc_engine.plan")
    p.add_argument("--seq-len", type=int, default=32, choices=[32, 64, 96, 128])
    p.add_argument("--num-layers", type=int, default=0, help="0 means all layers; use small values to debug OOM.")
    p.add_argument("--output-hidden", action="store_true", help="Debug mode: output hidden state instead of logits.")
    p.add_argument("--debug-stage", default="", help="Output an internal stage of the last built layer.")
    p.add_argument("--verbose", action="store_true")
    return p.parse_args()


def main() -> int:
    args = parse_args()
    import tensorrt as trt

    root = Path(__file__).resolve().parents[1]
    model_config_path = Path(args.model_config)
    if not model_config_path.is_absolute():
        model_config_path = root / model_config_path
    model_config = load_json(model_config_path)
    model_dir = root / model_config["hf_model_dir"]

    output = Path(args.output)
    if not output.is_absolute():
        output = root / output
    output.parent.mkdir(parents=True, exist_ok=True)

    logger_level = trt.Logger.VERBOSE if args.verbose else trt.Logger.INFO
    logger = trt.Logger(logger_level)
    builder = trt.Builder(logger)
    network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.EXPLICIT_BATCH))
    config = builder.create_builder_config()

    meta = build_network(
        trt,
        builder,
        network,
        config,
        mode="fp16",
        model_config=model_config,
        model_dir=model_dir,
        seq_len=args.seq_len,
        num_layers=None if args.num_layers == 0 else args.num_layers,
        output_hidden=args.output_hidden,
        debug_stage=args.debug_stage or None,
    )

    print(f"[fp16-pc] building TensorRT engine seq_len={args.seq_len} num_layers={meta['num_layers']}")
    serialized = builder.build_serialized_network(network, config)
    if serialized is None:
        raise RuntimeError("TensorRT failed to build FP16 PC engine")
    output.write_bytes(bytes(serialized))
    meta.update({"plan_path": str(output), "model_dir": str(model_dir)})
    write_json(output.with_suffix(output.suffix + ".json"), meta)
    print(f"[fp16-pc] wrote {output}")
    print(f"[fp16-pc] metadata {output.with_suffix(output.suffix + '.json')}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
