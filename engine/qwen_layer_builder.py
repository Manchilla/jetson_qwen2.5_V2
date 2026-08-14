from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import numpy as np


@dataclass
class QwenDims:
    batch_size: int
    seq_len: int
    max_seq_len: int
    hidden_size: int
    intermediate_size: int
    num_attention_heads: int
    num_key_value_heads: int
    head_dim: int
    vocab_size: int
    rope_theta: float


class QwenLayerBuilder:
    """Build Qwen decoder layers with TensorRT primitive ops.

    The implementation is correctness-first for stage 6. It uses FP16 weights,
    fixed batch/sequence shapes, full causal attention for `fp16` and `prefill`,
    and a separate branch point for the later decode KV-cache attention path.
    """

    def __init__(self, trt: Any, network: Any, weights: Any, dims: QwenDims, *, decode_past_len: int = 0):
        self.trt = trt
        self.network = network
        self.weights = weights
        self.dims = dims
        self.decode_past_len = decode_past_len
        self._const_id = 0
        self._rope_cache: dict[tuple[int, int], Any] = {}
        self._causal_mask = None

    def _name(self, prefix: str) -> str:
        self._const_id += 1
        return f"{prefix}_{self._const_id}"

    def constant(self, array: np.ndarray, name: str = "const") -> Any:
        arr = np.ascontiguousarray(array)
        layer = self.network.add_constant(arr.shape, self.trt.Weights(arr))
        layer.name = self._name(name)
        return layer.get_output(0)

    def scalar(self, value: float, shape: tuple[int, ...] = (1, 1, 1), dtype: np.dtype = np.float16) -> Any:
        return self.constant(np.full(shape, value, dtype=dtype), "scalar")

    def shuffle(self, tensor: Any, shape: tuple[int, ...], name: str) -> Any:
        layer = self.network.add_shuffle(tensor)
        layer.reshape_dims = shape
        layer.name = self._name(name)
        return layer.get_output(0)

    def permute(self, tensor: Any, order: tuple[int, ...], name: str) -> Any:
        layer = self.network.add_shuffle(tensor)
        layer.first_transpose = self.trt.Permutation(order)
        layer.name = self._name(name)
        return layer.get_output(0)

    def elementwise(self, a: Any, b: Any, op: Any, name: str) -> Any:
        layer = self.network.add_elementwise(a, b, op)
        layer.name = self._name(name)
        return layer.get_output(0)

    def unary(self, tensor: Any, op: Any, name: str) -> Any:
        layer = self.network.add_unary(tensor, op)
        layer.name = self._name(name)
        return layer.get_output(0)

    #类型转换q = self.cast(q, self.trt.float32, "attn_q_fp32")
    def cast(self, tensor: Any, dtype: Any, name: str) -> Any:
        layer = self.network.add_identity(tensor)
        layer.set_output_type(0, dtype)
        layer.name = self._name(name)
        return layer.get_output(0)

    def activation(self, tensor: Any, op: Any, name: str) -> Any:
        layer = self.network.add_activation(tensor, op)
        layer.name = self._name(name)
        return layer.get_output(0)

    def rmsnorm(self, x: Any, weight_key: str, eps: float = 1e-6) -> Any:
        hidden_axis = 1 << 2
        # TensorRT warns that FP16 Reduce in RMSNorm can overflow on transformer
        # residual streams. Keep model weights and matmuls FP16, but perform the
        # RMS reduction path in FP32 for a stable FP16 baseline.
        x_fp32 = self.cast(x, self.trt.float32, "rms_x_fp32")
        square_layer = self.network.add_elementwise(x_fp32, x_fp32, self.trt.ElementWiseOperation.PROD)
        square_layer.precision = self.trt.float32
        square_layer.set_output_type(0, self.trt.float32)
        square_layer.name = self._name("rms_square_fp32")
        x2 = square_layer.get_output(0)

        reduce_layer = self.network.add_reduce(x2, self.trt.ReduceOperation.AVG, hidden_axis, True)
        reduce_layer.precision = self.trt.float32
        reduce_layer.set_output_type(0, self.trt.float32)
        reduce_layer.name = self._name("rms_mean_fp32")
        mean = reduce_layer.get_output(0)

        eps_layer = self.network.add_elementwise(
            mean,
            self.scalar(eps, (1, 1, 1), np.float32),
            self.trt.ElementWiseOperation.SUM,
        )
        eps_layer.precision = self.trt.float32
        eps_layer.set_output_type(0, self.trt.float32)
        eps_layer.name = self._name("rms_eps_fp32")
        mean_eps = eps_layer.get_output(0)

        sqrt_layer = self.network.add_unary(mean_eps, self.trt.UnaryOperation.SQRT)
        sqrt_layer.precision = self.trt.float32
        sqrt_layer.set_output_type(0, self.trt.float32)
        sqrt_layer.name = self._name("rms_sqrt_fp32")
        rms = sqrt_layer.get_output(0)

        recip_layer = self.network.add_unary(rms, self.trt.UnaryOperation.RECIP)
        recip_layer.precision = self.trt.float32
        recip_layer.set_output_type(0, self.trt.float32)
        recip_layer.name = self._name("rms_recip_fp32")
        inv = recip_layer.get_output(0)

        norm_layer = self.network.add_elementwise(x_fp32, inv, self.trt.ElementWiseOperation.PROD)
        norm_layer.precision = self.trt.float32
        norm_layer.set_output_type(0, self.trt.float32)
        norm_layer.name = self._name("rms_normed_fp32")
        normed = norm_layer.get_output(0)
        weight = self.weights.rms_weight(weight_key).astype(np.float32).reshape(1, 1, self.dims.hidden_size)
        out_layer = self.network.add_elementwise(
            normed,
            self.constant(weight, "rms_weight"),
            self.trt.ElementWiseOperation.PROD,
        )
        out_layer.precision = self.trt.float32
        out_layer.set_output_type(0, self.trt.float32)
        out_layer.name = self._name("rms_out_fp32")
        out = out_layer.get_output(0)
        return self.cast(out, self.trt.float16, "rms_out_fp16")

    def linear(self, x: Any, prefix: str, name: str) -> Any:
        if getattr(self.weights, "use_awq_linear_plugin", False):
            return self.awq_linear_plugin(x, prefix, name)

        weight, bias = self.weights.linear(prefix)
        # HF stores Linear weights as [out_features, in_features]. TensorRT
        # matmul consumes [in_features, out_features] for the right operand.

        #转置：把[out_features, in_features] 变成[in_features, out_features]，再reshape成[1, in_features, out_features]，方便trt matmul使用
        w = self.constant(weight.T.copy().reshape(1, weight.shape[1], weight.shape[0]), f"{name}_weight_t")

        """y = x @ w,此时
            x: [B, S, in_features]
            w: [1, in_features, out_features]
        输出：
            y: [B, S, out_features]
        """
        layer = self.network.add_matrix_multiply(x, self.trt.MatrixOperation.NONE, w, self.trt.MatrixOperation.NONE)
        layer.name = self._name(f"{name}_matmul")
        y = layer.get_output(0)
        if bias is not None:
            y = self.elementwise(
                y,
                self.constant(bias.reshape(1, 1, -1), f"{name}_bias"),
                self.trt.ElementWiseOperation.SUM,
                f"{name}_bias_add",
            )
        # Match the HF FP16 baseline: decoder projections emit FP16 activations.
        return self.cast(y, self.trt.float16, f"{name}_out_fp16")

    def awq_linear_plugin(self, x: Any, prefix: str, name: str) -> Any:
        creator = self.trt.get_plugin_registry().get_plugin_creator("AWQLinearPlugin", "1", "")
        if creator is None:
            raise RuntimeError("AWQLinearPlugin creator is not registered; load build/plugins/libqwen_trt_plugins.so first")

        fields = self.weights.linear_plugin_fields(prefix)
        plugin_fields = [
            self.trt.PluginField("qweight", fields["qweight"], self.trt.PluginFieldType.INT32),
            self.trt.PluginField("qzeros", fields["qzeros"], self.trt.PluginFieldType.INT32),
            self.trt.PluginField("scales", fields["scales_bits"], self.trt.PluginFieldType.INT16),
            self.trt.PluginField(
                "in_features",
                np.array([fields["in_features"]], dtype=np.int32),
                self.trt.PluginFieldType.INT32,
            ),
            self.trt.PluginField(
                "out_features",
                np.array([fields["out_features"]], dtype=np.int32),
                self.trt.PluginFieldType.INT32,
            ),
            self.trt.PluginField(
                "group_size",
                np.array([fields["group_size"]], dtype=np.int32),
                self.trt.PluginFieldType.INT32,
            ),
        ]
        #创建插件实例
        plugin = creator.create_plugin(f"{name}_awq_linear", self.trt.PluginFieldCollection(plugin_fields))
        if plugin is None:
            raise RuntimeError(f"Failed to create AWQLinearPlugin for {prefix}")

        # 创建插件层，并设置精度为 FP16
        layer = self.network.add_plugin_v2([x], plugin)
        layer.name = self._name(f"{name}_awq_linear")
        layer.precision = self.trt.float16
        layer.set_output_type(0, self.trt.float16)
        y = layer.get_output(0)
        try:
            y.dtype = self.trt.float16
        except AttributeError:
            pass
        bias_key = f"{prefix}.bias"
        if self.weights.has(bias_key):
            y = self.elementwise(
                y,
                self.constant(self.weights.tensor(bias_key, np.float16).reshape(1, 1, -1), f"{name}_bias"),
                self.trt.ElementWiseOperation.SUM,
                f"{name}_bias_add",
            )
        return self.cast(y, self.trt.float16, f"{name}_awq_out_fp16")

    def silu(self, x: Any) -> Any:
        sig = self.activation(x, self.trt.ActivationType.SIGMOID, "silu_sigmoid")
        return self.elementwise(x, sig, self.trt.ElementWiseOperation.PROD, "silu")

    def split_heads(self, x: Any, heads: int, name: str) -> Any:
        x = self.shuffle(x, (self.dims.batch_size, self.dims.seq_len, heads, self.dims.head_dim), f"{name}_view")
        return self.permute(x, (0, 2, 1, 3), f"{name}_bhqd")

    def merge_heads(self, x: Any, name: str) -> Any:
        x = self.permute(x, (0, 2, 1, 3), f"{name}_bqhd")
        return self.shuffle(x, (self.dims.batch_size, self.dims.seq_len, self.dims.hidden_size), f"{name}_merge")

    def rope_matrix(self, seq_len: int, head_dim: int) -> np.ndarray:
        key = (seq_len, head_dim)
        if key in self._rope_cache:
            return self._rope_cache[key]
        mats = np.zeros((1, 1, seq_len, head_dim, head_dim), dtype=np.float32)
        half = head_dim // 2
        for pos in range(seq_len):
            for i in range(half):
                inv_freq = self.dims.rope_theta ** (-(2 * i / head_dim))
                angle = pos * inv_freq
                c = math.cos(angle)
                s = math.sin(angle)
                # Qwen2 applies RoPE with rotate_half(x): the first half of the
                # head dimension pairs with the second half, not adjacent dims.
                mats[0, 0, pos, i, i] = c
                mats[0, 0, pos, i, i + half] = s
                mats[0, 0, pos, i + half, i] = -s
                mats[0, 0, pos, i + half, i + half] = c
        self._rope_cache[key] = mats
        return mats

    def apply_rope(self, x: Any, name: str) -> Any:
        # x: [B, heads, S, D]. Promote to [B, heads, S, 1, D] and right-multiply
        # by a per-position rotary matrix [1, 1, S, D, D].
        x5 = self.shuffle(x, (self.dims.batch_size, -1, self.dims.seq_len, 1, self.dims.head_dim), f"{name}_rope_view")
        x5 = self.cast(x5, self.trt.float32, f"{name}_rope_in_fp32")
        rope = self.constant(self.rope_matrix(self.dims.seq_len, self.dims.head_dim), f"{name}_rope_matrix")
        mm = self.network.add_matrix_multiply(x5, self.trt.MatrixOperation.NONE, rope, self.trt.MatrixOperation.NONE)
        mm.name = self._name(f"{name}_rope_matmul")
        out = self.shuffle(mm.get_output(0), (self.dims.batch_size, -1, self.dims.seq_len, self.dims.head_dim), f"{name}_rope_out")
        return self.cast(out, self.trt.float16, f"{name}_rope_out_fp16")

    """
        当多头注意力的查询头数 > KV 头数(GQA/MQA 场景），把少量 Key/Value 头重复复制多份，
        让 KV 头总数和查询头数对齐，才能和 Q 做多头注意力计算；
        full_attention中的调用:k = self.repeat_kv(k, "attn_k")
        第 0 个 KV head 复制 6 次
        第 1 个 KV head 复制 6 次

        最终 head 排布是：

        输出 head 0  = 原始 KV head 0
        输出 head 1  = 原始 KV head 0
        输出 head 2  = 原始 KV head 0
        输出 head 3  = 原始 KV head 0
        输出 head 4  = 原始 KV head 0
        输出 head 5  = 原始 KV head 0

        输出 head 6  = 原始 KV head 1
        输出 head 7  = 原始 KV head 1
        输出 head 8  = 原始 KV head 1
        输出 head 9  = 原始 KV head 1
        输出 head 10 = 原始 KV head 1
        输出 head 11 = 原始 KV head 1

    """
    def repeat_kv(self, x: Any, name: str) -> Any:
        if self.dims.num_attention_heads == self.dims.num_key_value_heads:
            return x   #[B, 2, S, 128]
        "计算需要复制的份数：q头/kv头 = 6"
        group = self.dims.num_attention_heads // self.dims.num_key_value_heads
        slices = []
        for kv_head in range(self.dims.num_key_value_heads):
            #从输入张量切出单个 KV 头的子张量，shape [B,1,S,D]；
            sl = self.network.add_slice(
                x,
                (0, kv_head, 0, 0),        #start切片起始坐标：batch从0，head取kv_head，seq/特征从0
                (self.dims.batch_size, 1, self.dims.seq_len, self.dims.head_dim), #shape切片尺寸：batch不变，head只取1个，完整seq、完整单头维度
                (1, 1, 1, 1),
            )
            sl.name = self._name(f"{name}_kv{kv_head}_slice")
            for _ in range(group):  #把第 0/1 个 KV head 放进 slices 6 次
                slices.append(sl.get_output(0))  #此时的slices是[6个kv_head0, 6个kv_head1]，每个 tensor 的 shape 都是：[1, 1, 3, 128]
        #沿第一维拼接：从12个[1, 1, 3, 128]变成[1, 12, 3, 128]，即[B, heads, S, D]
        cat = self.network.add_concatenation(slices) 
        cat.axis = 1
        cat.name = self._name(f"{name}_repeat_kv")
        return cat.get_output(0)

    def causal_mask(self) -> Any:
        if self._causal_mask is not None:
            return self._causal_mask
        mask = np.triu(np.ones((1, 1, self.dims.seq_len, self.dims.seq_len), dtype=np.float32), k=1) * np.float32(-10000.0)
        self._causal_mask = self.constant(mask, "causal_mask")
        return self._causal_mask

    #仅在attention中被调用
    def full_attention(self, q: Any, k: Any, v: Any, debug_stage: str | None = None) -> Any:
        k = self.repeat_kv(k, "attn_k")
        v = self.repeat_kv(v, "attn_v")
        #降低后面QK^T点积的误差，使用 FP32 可以降低数值误差
        q = self.cast(q, self.trt.float32, "attn_q_fp32")
        k = self.cast(k, self.trt.float32, "attn_k_fp32")

        #预缩放，避免 QK^T 中间结果过大
        dot_pre_scale = 1.0 / 16.0
        #等价于q = q * 0.0625
        q = self.elementwise(
            q,
            self.constant(np.full((1, 1, 1, 1), dot_pre_scale, dtype=np.float32), "attn_q_prescale"),
            self.trt.ElementWiseOperation.PROD,
            "attn_q_prescaled",
        )
        k = self.elementwise(
            k,
            self.constant(np.full((1, 1, 1, 1), dot_pre_scale, dtype=np.float32), "attn_k_prescale"),
            self.trt.ElementWiseOperation.PROD,
            "attn_k_prescaled",
        )
        """输入 shape：
        q: [1, 12, 3, 128]
        k: [1, 12, 3, 128]
        输出 shape：
        scores: [1, 12, 3, 3]"""
        scores_layer = self.network.add_einsum([q, k], "bhqd,bhkd->bhqk")  # QK^T
        scores_layer.precision = self.trt.float32
        scores_layer.set_output_type(0, self.trt.float32)
        scores_layer.name = self._name("attn_scores")
        scores = scores_layer.get_output(0)
        scale = np.full((1, 1, 1, 1), (16.0 * 16.0) / math.sqrt(self.dims.head_dim), dtype=np.float32)
        #最终等价于scores = QK^T / sqrt(128)
        scores = self.elementwise(scores, self.constant(scale, "attn_scale"), self.trt.ElementWiseOperation.PROD, "attn_scaled")
        if debug_stage == "attention_scores":
            return scores
        
        """加 causal mask，当前位置只能看自己和过去的 token，不能看未来 token。
            当 seq_len = 3 时，mask 大概是：
            token0 只能看 token0
            token1 可以看 token0、token1
            token2 可以看 token0、token1、token2
        [
            [0,    -inf, -inf],
            [0,     0,   -inf],
            [0,     0,    0  ]
        ]
        """
        scores = self.elementwise(scores, self.causal_mask(), self.trt.ElementWiseOperation.SUM, "attn_masked")
        #当前scroes的 shape 是 [1, 12, 3, 3]，即[B, heads, Q, K]
        """
            shape 不变。

            只是数值变成概率。

            例如某个 head 里，softmax 后大概是：

            [
            [1.0, 0.0, 0.0],
            [0.4, 0.6, 0.0],
            [0.2, 0.3, 0.5]
            ]
        """
        probs_layer = self.network.add_softmax(scores)
        probs_layer.axes = 1 << 3
        probs_layer.name = self._name("attn_softmax")
        probs = probs_layer.get_output(0)
        #此阶段的debug用来检查mask是否正确、softmax是否正确
        if debug_stage == "attention_probs":
            return probs
        # HF eager attention computes softmax in FP32, then casts probabilities
        # back to query dtype before the value matmul.
        probs_fp16 = self.cast(probs, self.trt.float16, "attn_probs_fp16")
        #输出context: [1, 12, 3, 128], FP16
        ctx_layer = self.network.add_einsum([probs_fp16, v], "bhqk,bhkd->bhqd")
        ctx_layer.set_output_type(0, self.trt.float16)
        ctx_layer.name = self._name("attn_context")
        if debug_stage == "attention_context_fp32":
            return ctx_layer.get_output(0)
        
        #把多头合并为hidden_size维度，输出形状：[1, 3, 1536]，FP16
        return self.merge_heads(ctx_layer.get_output(0), "attn")

    def kv_cache_attention(
        self,
        q: Any,
        k: Any,
        v: Any,
        k_cache: Any,
        v_cache: Any,
        name: str,
        past_len: Any | None = None,
    ) -> Any:
        q_rope, _ = self.rope_kv_cache_update_plugin(q, k, v, k_cache, v_cache, name, past_len=past_len)
        creator = self.trt.get_plugin_registry().get_plugin_creator("DecodeAttentionPlugin", "1", "")
        if creator is None:
            raise RuntimeError("DecodeAttentionPlugin creator is not registered; load build/plugins/libqwen_trt_plugins.so first")
        fields = [
            self.trt.PluginField("q_heads", np.array([self.dims.num_attention_heads], dtype=np.int32), self.trt.PluginFieldType.INT32),
            self.trt.PluginField("kv_heads", np.array([self.dims.num_key_value_heads], dtype=np.int32), self.trt.PluginFieldType.INT32),
            self.trt.PluginField("head_dim", np.array([self.dims.head_dim], dtype=np.int32), self.trt.PluginFieldType.INT32),
            self.trt.PluginField("max_seq_len", np.array([self.dims.max_seq_len], dtype=np.int32), self.trt.PluginFieldType.INT32),
            self.trt.PluginField("past_len", np.array([self.decode_past_len], dtype=np.int32), self.trt.PluginFieldType.INT32),
        ]
        plugin = creator.create_plugin(f"{name}_decode_attention", self.trt.PluginFieldCollection(fields))
        if plugin is None:
            raise RuntimeError("Failed to create DecodeAttentionPlugin")
        inputs = [q_rope, k_cache, v_cache]
        if past_len is not None:
            inputs.append(past_len)
        layer = self.network.add_plugin_v2(inputs, plugin)
        layer.name = self._name(f"{name}_decode_attention")
        layer.set_output_type(0, self.trt.float16)
        return self.merge_heads(layer.get_output(0), "attn")

    def rope_kv_cache_update_plugin(
        self,
        q: Any,
        k: Any,
        v: Any,
        k_cache: Any,
        v_cache: Any,
        name: str,
        past_len: Any | None = None,
    ) -> tuple[Any, Any]:
        creator = self.trt.get_plugin_registry().get_plugin_creator("RoPEKVCacheUpdatePlugin", "1", "")
        if creator is None:
            raise RuntimeError("RoPEKVCacheUpdatePlugin creator is not registered; load build/plugins/libqwen_trt_plugins.so first")
        fields = [
            self.trt.PluginField("q_heads", np.array([self.dims.num_attention_heads], dtype=np.int32), self.trt.PluginFieldType.INT32),
            self.trt.PluginField("kv_heads", np.array([self.dims.num_key_value_heads], dtype=np.int32), self.trt.PluginFieldType.INT32),
            self.trt.PluginField("head_dim", np.array([self.dims.head_dim], dtype=np.int32), self.trt.PluginFieldType.INT32),
            self.trt.PluginField("max_seq_len", np.array([self.dims.max_seq_len], dtype=np.int32), self.trt.PluginFieldType.INT32),
            self.trt.PluginField("past_len", np.array([self.decode_past_len], dtype=np.int32), self.trt.PluginFieldType.INT32),
            self.trt.PluginField("rope_theta", np.array([self.dims.rope_theta], dtype=np.float32), self.trt.PluginFieldType.FLOAT32),
        ]
        plugin = creator.create_plugin(f"{name}_rope_kv_cache_update", self.trt.PluginFieldCollection(fields))
        if plugin is None:
            raise RuntimeError("Failed to create RoPEKVCacheUpdatePlugin")
        inputs = [q, k, v, k_cache, v_cache]
        if past_len is not None:
            inputs.append(past_len)
        layer = self.network.add_plugin_v2(inputs, plugin)
        layer.name = self._name(f"{name}_rope_kv_cache_update")
        layer.set_output_type(0, self.trt.float16)
        layer.set_output_type(1, self.trt.float16)
        return layer.get_output(0), layer.get_output(1)

    def attention(
        self,
        q: Any,
        k: Any,
        v: Any,
        mode: str,
        k_cache: Any | None = None,
        v_cache: Any | None = None,
        debug_stage: str | None = None,
        past_len: Any | None = None,
    ) -> Any:
        if mode in {"fp16", "prefill"}:
            return self.full_attention(q, k, v, debug_stage=debug_stage)
        if mode == "decode":
            if k_cache is None or v_cache is None:
                raise ValueError("decode mode requires K_cache and V_cache")
            return self.kv_cache_attention(q, k, v, k_cache, v_cache, "attn", past_len=past_len)
        raise ValueError(f"Unknown mode: {mode}")

    def decoder_layer(
        self,
        x: Any,
        layer_idx: int,
        mode: str,
        debug_stage: str | None = None,
        k_cache: Any | None = None,
        v_cache: Any | None = None,
        past_len: Any | None = None,
    ) -> Any:
        prefix = f"model.layers.{layer_idx}"
        residual = x
        norm = self.rmsnorm(x, f"{prefix}.input_layernorm.weight")
        if debug_stage == "input_norm":
            return norm
        q = self.linear(norm, f"{prefix}.self_attn.q_proj", f"layer{layer_idx}_q")
        k = self.linear(norm, f"{prefix}.self_attn.k_proj", f"layer{layer_idx}_k")
        v = self.linear(norm, f"{prefix}.self_attn.v_proj", f"layer{layer_idx}_v")
        if debug_stage == "q_proj":
            return q
        q = self.split_heads(q, self.dims.num_attention_heads, f"layer{layer_idx}_q")
        k = self.split_heads(k, self.dims.num_key_value_heads, f"layer{layer_idx}_k")
        v = self.split_heads(v, self.dims.num_key_value_heads, f"layer{layer_idx}_v")
        if mode == "decode":
            if k_cache is None or v_cache is None:
                raise ValueError("decode mode requires K/V cache tensors")
            attn = self.kv_cache_attention(q, k, v, k_cache, v_cache, f"layer{layer_idx}", past_len=past_len)
        elif mode == "prefill" and k_cache is not None and v_cache is not None:
            q, k = self.rope_kv_cache_update_plugin(q, k, v, k_cache, v_cache, f"layer{layer_idx}")
            attn_debug = debug_stage if debug_stage in {"attention_scores", "attention_probs", "attention_context_fp32"} else None
            attn = self.attention(q, k, v, mode, debug_stage=attn_debug)
        else:
            q = self.apply_rope(q, f"layer{layer_idx}_q")
            k = self.apply_rope(k, f"layer{layer_idx}_k")
            attn_debug = debug_stage if debug_stage in {"attention_scores", "attention_probs", "attention_context_fp32"} else None
            attn = self.attention(q, k, v, mode, debug_stage=attn_debug)
        if debug_stage == "q_rope":
            return q
        if debug_stage == "k_rope":
            return k
        if debug_stage == "v_heads":
            return v
        if debug_stage in {"attention", "attention_scores", "attention_probs", "attention_context_fp32"}:
            return attn
        attn = self.linear(attn, f"{prefix}.self_attn.o_proj", f"layer{layer_idx}_o")
        if debug_stage == "attention_out":
            return attn
        x = self.elementwise(residual, attn, self.trt.ElementWiseOperation.SUM, f"layer{layer_idx}_attn_residual")
        x = self.cast(x, self.trt.float16, f"layer{layer_idx}_attn_residual_fp16")
        if debug_stage == "attention_residual":
            return x

        residual = x
        norm = self.rmsnorm(x, f"{prefix}.post_attention_layernorm.weight")
        if debug_stage == "post_attention_norm":
            return norm
        gate = self.linear(norm, f"{prefix}.mlp.gate_proj", f"layer{layer_idx}_gate")
        up = self.linear(norm, f"{prefix}.mlp.up_proj", f"layer{layer_idx}_up")
        if debug_stage == "mlp_gate":
            return gate
        gate_act = self.silu(gate)
        hidden = self.elementwise(gate_act, up, self.trt.ElementWiseOperation.PROD, f"layer{layer_idx}_mlp_mul")
        hidden = self.cast(hidden, self.trt.float16, f"layer{layer_idx}_mlp_mul_fp16")
        if debug_stage == "mlp_hidden_fp32":
            return hidden
        down = self.linear(hidden, f"{prefix}.mlp.down_proj", f"layer{layer_idx}_down")
        if debug_stage == "mlp_down":
            return down
        x = self.elementwise(residual, down, self.trt.ElementWiseOperation.SUM, f"layer{layer_idx}_mlp_residual")
        return self.cast(x, self.trt.float16, f"layer{layer_idx}_mlp_residual_fp16")

    def final_logits(self, x: Any, *, lm_head_fp32: bool = True, last_token_index: Any | None = None) -> Any:
        x = self.rmsnorm(x, "model.norm.weight")
        if last_token_index is None:
            last = self.network.add_slice(
                x,
                (0, self.dims.seq_len - 1, 0),
                (self.dims.batch_size, 1, self.dims.hidden_size),
                (1, 1, 1),
            ).get_output(0)
        else:
            last = self.network.add_gather(x, last_token_index, 1).get_output(0)
        last = self.shuffle(last, (self.dims.batch_size, self.dims.hidden_size), "last_hidden")
        last = self.cast(last, self.trt.float32 if lm_head_fp32 else self.trt.float16, "last_hidden")
        embed_dtype = np.float32 if lm_head_fp32 else np.float16
        embed = self.weights.embedding().astype(embed_dtype)
        logits_w = self.constant(embed.T.copy(), "lm_head_tied_weight_t")
        logits = self.network.add_matrix_multiply(last, self.trt.MatrixOperation.NONE, logits_w, self.trt.MatrixOperation.NONE)
        logits.name = self._name("lm_head")
        return logits.get_output(0)
