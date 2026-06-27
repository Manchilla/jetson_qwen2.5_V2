from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np


def load_json(path: str | Path) -> dict[str, Any]:
    with Path(path).open("r", encoding="utf-8") as f:
        return json.load(f)


def write_json(path: str | Path, obj: Any) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open("w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)
        f.write("\n")


def build_smoke_logits_engine(output: str | Path, model_config: dict[str, Any], mode: str) -> dict[str, Any]:
    """Build a tiny TensorRT plan that validates builder availability.

    This is intentionally not the final Qwen engine. It creates the same
    external input names used by the runtime contract and emits a zero logits
    tensor, allowing Jetson build scripts to validate TensorRT installation and
    serialization before the full decoder graph is lowered.
    """

    import tensorrt as trt

    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)

    logger = trt.Logger(trt.Logger.INFO)
    builder = trt.Builder(logger)
    network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.EXPLICIT_BATCH))
    config = builder.create_builder_config()
    if hasattr(config, "set_memory_pool_limit"):
        config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, 512 << 20)
    else:
        config.max_workspace_size = 512 << 20

    vocab_size = int(model_config["vocab_size"])
    if mode == "prefill":
        input_ids = network.add_input("input_ids", trt.int32, (1, -1))
        position_ids = network.add_input("position_ids", trt.int32, (1, -1))
        profile = builder.create_optimization_profile()
        profile.set_shape("input_ids", (1, 1), (1, 256), (1, int(model_config["max_seq_len"])))
        profile.set_shape("position_ids", (1, 1), (1, 256), (1, int(model_config["max_seq_len"])))
        config.add_optimization_profile(profile)
    else:
        input_ids = network.add_input("input_ids", trt.int32, (1, 1))
        position_ids = network.add_input("position_ids", trt.int32, (1, 1))

    # Keep inputs alive in the network definition even though the smoke output
    # is constant. A future patch replaces this constant with real Qwen logits.
    _ = input_ids
    _ = position_ids
    logits = np.zeros((1, vocab_size), dtype=np.float16)
    const = network.add_constant(logits.shape, trt.Weights(logits))
    const.get_output(0).name = "logits_last" if mode == "prefill" else "logits"
    network.mark_output(const.get_output(0))

    serialized = builder.build_serialized_network(network, config)
    if serialized is None:
        raise RuntimeError("TensorRT failed to build smoke engine")
    output.write_bytes(bytes(serialized))

    meta = {
        "mode": mode,
        "engine_kind": "smoke_constant_logits",
        "is_final_qwen_engine": False,
        "inputs": ["input_ids", "position_ids"],
        "outputs": [const.get_output(0).name],
        "vocab_size": vocab_size,
    }
    write_json(output.with_suffix(output.suffix + ".json"), meta)
    return meta


def common_parser(description: str) -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=description)
    p.add_argument("--model-config", default="configs/model_config.json")
    p.add_argument("--build-config", default="configs/build_config.json")
    p.add_argument("--output", required=True)
    return p
