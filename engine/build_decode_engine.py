#!/usr/bin/env python3
from __future__ import annotations

from pathlib import Path

from build_utils import common_parser, load_json, write_json
from network_builder import build_network
from plugin_loader import load_plugin_library


def main() -> int:
    parser = common_parser("Build the Qwen decode TensorRT engine.")
    parser.add_argument("--num-layers", type=int, default=0, help="0 means all layers.")
    parser.add_argument("--output-hidden", action="store_true", help="Output hidden states instead of lm_head logits.")
    parser.add_argument("--weight-source", choices=["awq_plugin", "awq_dequant"], default="awq_plugin")
    parser.add_argument("--plugin-library", default="build/plugins/libqwen_trt_plugins.so")
    parser.add_argument("--past-len", type=int, default=255, help="Fixed KV-cache past length for the decode engine.")
    parser.add_argument("--verbose", action="store_true")
    args = parser.parse_args()

    import tensorrt as trt

    root = Path(__file__).resolve().parents[1]
    model_config_path = Path(args.model_config)
    if not model_config_path.is_absolute():
        model_config_path = root / model_config_path
    model_config = load_json(model_config_path)
    model_dir = root / model_config["awq_model_dir"]

    output = Path(args.output)
    if not output.is_absolute():
        output = root / output
    output.parent.mkdir(parents=True, exist_ok=True)
    plugin_library = Path(args.plugin_library)
    if not plugin_library.is_absolute():
        plugin_library = root / plugin_library
    if args.weight_source == "awq_plugin":
        load_plugin_library(plugin_library)

    logger = trt.Logger(trt.Logger.VERBOSE if args.verbose else trt.Logger.INFO)
    builder = trt.Builder(logger)
    network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.EXPLICIT_BATCH))
    config = builder.create_builder_config()
    meta = build_network(
        trt,
        builder,
        network,
        config,
        mode="decode",
        model_config=model_config,
        model_dir=model_dir,
        seq_len=1,
        num_layers=None if args.num_layers == 0 else args.num_layers,
        output_hidden=args.output_hidden,
        weight_source=args.weight_source,
        lm_head_fp32=False,
        decode_past_len=args.past_len,
    )

    print(f"[engine] building AWQ decode fallback plan seq_len=1 layers={meta['num_layers']} weight_source={args.weight_source}")
    serialized = builder.build_serialized_network(network, config)
    if serialized is None:
        raise RuntimeError("TensorRT failed to build AWQ decode engine")
    output.write_bytes(bytes(serialized))
    meta.update({"plan_path": str(output), "model_dir": str(model_dir)})
    write_json(output.with_suffix(output.suffix + ".json"), meta)
    print(f"[engine] wrote decode plan: {output}")
    print(f"[engine] metadata: {output.with_suffix(output.suffix + '.json')}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
