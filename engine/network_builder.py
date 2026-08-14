from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from awq_weight_loader import AWQDequantFP16WeightLoader, AWQPluginWeightLoader
from qwen_layer_builder import QwenDims, QwenLayerBuilder
from weight_loader import FP16WeightLoader


def build_network(
    trt: Any,
    builder: Any,
    network: Any,
    config: Any,
    *,
    mode: str,                   #构建模式是 fp16、prefill 、decode
    model_config: dict[str, Any],
    model_dir: str | Path,
    seq_len: int,
    num_layers: int | None = None,
    output_hidden: bool = False,
    debug_stage: str | None = None,
    weight_source: str = "fp16",
    lm_head_fp32: bool = True,
    decode_past_len: int = 0,
) -> dict[str, Any]:
    """Build Qwen TensorRT network for fp16/prefill/decode modes.

    Stage 6 uses `mode="fp16"` on PC/RTX2060. The same entry point is kept for
    later AWQ prefill/decode engines so profile setup and layer ordering do not
    fork into unrelated implementations.
    """

    if mode not in {"fp16", "prefill", "decode"}:
        raise ValueError(f"Unsupported mode: {mode}")
    if weight_source not in {"fp16", "awq_dequant", "awq_plugin"}:
        raise ValueError(f"Unsupported weight_source: {weight_source}")

    #1.-------------------------------给参数赋值---------------------------------------------
    batch_size = int(model_config.get("batch_size", 1))
    hidden_size = int(model_config["hidden_size"])
    max_seq_len = int(model_config.get("max_seq_len", 1024))
    if seq_len < 1 or seq_len > max_seq_len:
        raise ValueError(f"seq_len must be in [1, {max_seq_len}], got {seq_len}")

    all_layers = int(model_config["num_hidden_layers"])
    build_layers = all_layers if num_layers is None else int(num_layers)
    if build_layers < 1 or build_layers > all_layers:
        raise ValueError(f"num_layers must be in [1, {all_layers}], got {build_layers}")

    dims = QwenDims(
        batch_size=batch_size,
        seq_len=seq_len,
        max_seq_len=max_seq_len,
        hidden_size=hidden_size,
        intermediate_size=int(model_config["intermediate_size"]),
        num_attention_heads=int(model_config["num_attention_heads"]),
        num_key_value_heads=int(model_config["num_key_value_heads"]),
        head_dim=int(model_config["head_dim"]),
        vocab_size=int(model_config["vocab_size"]),
        rope_theta=float(model_config["rope_theta"]),
    )

    #2.--------------------------选择权重加载器-------------------------------------------------
    if weight_source == "awq_dequant":                 
        weights = AWQDequantFP16WeightLoader(model_dir)
    elif weight_source == "awq_plugin":
        weights = AWQPluginWeightLoader(model_dir)
    else:
        weights = FP16WeightLoader(model_dir)

    #3.-----------------------------创建层构建器--------------------------------------------------------
    layers = QwenLayerBuilder(trt, network, weights, dims, decode_past_len=decode_past_len)  

    '''变量：input_ids（ITensor 指针）
       形状：[B, L] 二维
       数据类型：int32
       存储内容：每一个元素是 token 在词表里的行索引 0 ≤ id < V
       示例：B=2, L=3 → [[10, 25, 0], [123, 6, 99]]'''
    input_ids = network.add_input("input_ids", trt.int32, (batch_size, seq_len))
    if input_ids is None:
        raise RuntimeError("Failed to add input_ids")
    last_token_index = None
    if mode == "prefill" and debug_stage is None and not output_hidden:
        last_token_index = network.add_input("last_token_index", trt.int32, (1,))
        if last_token_index is None:
            raise RuntimeError("Failed to add last_token_index")
    
    #读取 Embedding 权重矩阵，标准 LLM 权重排布为 [vocab_size, hidden_size]
    embed = layers.constant(weights.embedding(), "embed_tokens")
    #输出gathered的形状为 [B, L, H]，其中H=hidden_size
    gathered = network.add_gather(embed, input_ids, 0).get_output(0)

    #维度重整，但这里形状没有变化，只是规范命名输出节点为embedding_out，方便后续网络层读取
    x = layers.shuffle(gathered, (batch_size, seq_len, hidden_size), "embedding_out")
    cache_inputs: list[tuple[Any, Any]] = []
    input_names = ["input_ids"]
    if last_token_index is not None:
        input_names.append("last_token_index")
    past_len_input = None
    if mode == "decode":
        if seq_len != 1:
            raise ValueError("decode mode currently requires seq_len=1")
        if decode_past_len < 0 or decode_past_len >= max_seq_len:
            raise ValueError(f"decode_past_len must be in [0, {max_seq_len - 1}], got {decode_past_len}")
        past_len_input = network.add_input("past_len", trt.int32, (1,))
        if past_len_input is None:
            raise RuntimeError("Failed to add runtime past_len input")
        input_names.append("past_len")
    if mode in {"prefill", "decode"}:
        for layer_idx in range(build_layers):
            k_name = f"layer{layer_idx}_k_cache"
            v_name = f"layer{layer_idx}_v_cache"
            k_cache = network.add_input(k_name, trt.float16, (dims.num_key_value_heads, max_seq_len, dims.head_dim))
            v_cache = network.add_input(v_name, trt.float16, (dims.num_key_value_heads, max_seq_len, dims.head_dim))
            if k_cache is None or v_cache is None:
                raise RuntimeError(f"Failed to add KV cache inputs for layer {layer_idx}")
            cache_inputs.append((k_cache, v_cache))
            input_names.extend([k_name, v_name])

    if debug_stage == "embedding":
        x.name = "debug_embedding"
        network.mark_output(x)
        outputs = ["debug_embedding"]
        build_layers = 0
    else:
        for layer_idx in range(build_layers):
            stage = debug_stage if layer_idx == build_layers - 1 else None
            if mode == "decode":
                k_cache, v_cache = cache_inputs[layer_idx]
                x = layers.decoder_layer(
                    x,
                    layer_idx,
                    "decode",
                    debug_stage=stage,
                    k_cache=k_cache,
                    v_cache=v_cache,
                    past_len=past_len_input,
                )
            elif mode == "prefill":
                k_cache, v_cache = cache_inputs[layer_idx]
                x = layers.decoder_layer(x, layer_idx, mode, debug_stage=stage, k_cache=k_cache, v_cache=v_cache)
            else:
                x = layers.decoder_layer(x, layer_idx, mode, debug_stage=stage)

    if debug_stage is not None and debug_stage != "embedding":
        x.name = f"debug_{debug_stage}"
        network.mark_output(x)
        outputs = [f"debug_{debug_stage}"]
    elif debug_stage == "embedding":
        pass
    elif output_hidden:
        x.name = "hidden_last_layer"
        network.mark_output(x)
        outputs = ["hidden_last_layer"]    #最终输出是hidden
    else:
        logits = layers.final_logits(x, lm_head_fp32=lm_head_fp32, last_token_index=last_token_index)
        logits.name = "logits_last"
        network.mark_output(logits)
        outputs = ["logits_last"]           #最终输出是logits

    #TensorRT builder config 使用哪些 flag 和 workspace limit
    if hasattr(config, "set_flag"):
        config.set_flag(trt.BuilderFlag.FP16)
        if hasattr(trt.BuilderFlag, "OBEY_PRECISION_CONSTRAINTS"):
            config.set_flag(trt.BuilderFlag.OBEY_PRECISION_CONSTRAINTS)
    if hasattr(config, "set_memory_pool_limit"):
        config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, 1024 << 20)
    else:
        config.max_workspace_size = 1024 << 20

    return {
        "mode": mode,
        "engine_kind": "qwen_fp16_pc" if mode == "fp16" else f"qwen_{mode}_{weight_source}",
        "is_final_qwen_engine": build_layers == all_layers,
        "weight_source": weight_source,
        "weight_quantization": {
            "awq_dequant": "awq_int4_source_dequantized_to_fp16_constants",
            "awq_plugin": "awq_int4_w4a16_plugin",
            "fp16": "fp16",
        }[weight_source],
        "activation_dtype": "fp16",
        "lm_head_dtype": "fp32" if lm_head_fp32 else "fp16",
        "decode_strategy": "runtime_past_len_rope_kv_cache_update_plugin_plus_decode_attention_plugin" if mode == "decode" else "",
        "prefill_cache_strategy": "rope_kv_cache_update_plugin_writes_prompt_kv_cache" if mode == "prefill" else "",
        "decode_past_len": decode_past_len if mode == "decode" else None,
        "uses_runtime_past_len": mode == "decode",
        "uses_kv_cache_bindings": mode in {"prefill", "decode"},
        "seq_len": seq_len,
        "context_tokens": decode_past_len + 1 if mode == "decode" else seq_len,
        "batch_size": batch_size,
        "num_layers": build_layers,
        "total_layers": all_layers,
        "inputs": input_names,
        "outputs": outputs,
        "output_hidden": output_hidden,
        "fp16": True,
        "debug_stage": debug_stage,
    }
