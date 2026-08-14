from __future__ import annotations

from pathlib import Path
from typing import Iterable

import numpy as np
import torch
from safetensors import safe_open


class AWQWeightLoader:
    """Lazy loader for AutoAWQ qweight/scales/qzeros tensors.

    TensorRT AWQ plugins consume packed INT4 qweight plus group-wise scales and
    qzeros. This loader preserves those tensors in their saved layout so plugin
    builders can pass them without accidental dequantization.
    """

    def __init__(self, model_dir: str | Path):
        self.model_dir = Path(model_dir)
        self._index: dict[str, Path] = {}
        self._build_index()

    def _build_index(self) -> None:
        files = sorted(self.model_dir.glob("*.safetensors"))
        if not files:
            raise FileNotFoundError(f"No AWQ safetensors files found in {self.model_dir}")
        for file_path in files:
            with safe_open(file_path, framework="pt", device="cpu") as f:
                for key in f.keys():
                    self._index[key] = file_path

    def has(self, key: str) -> bool:
        return key in self._index

    def keys(self) -> Iterable[str]:
        return self._index.keys()

    def tensor(self, key: str) -> np.ndarray:
        if key not in self._index:
            raise KeyError(f"Missing AWQ tensor: {key}")
        with safe_open(self._index[key], framework="pt", device="cpu") as f:
            return f.get_tensor(key).detach().cpu().numpy()

    def linear_pack(self, prefix: str) -> dict[str, np.ndarray]:
        return {
            "qweight": self.tensor(f"{prefix}.qweight"),
            "qzeros": self.tensor(f"{prefix}.qzeros"),
            "scales": self.tensor(f"{prefix}.scales"),
        }


class AWQDequantFP16WeightLoader(AWQWeightLoader):
    """Expose AutoAWQ INT4 linears as FP16 matrices for TensorRT fallback builds.

    This keeps the stage 7/8 engine path tied to the AWQ INT4 artifact while the
    full TensorRT IPluginV2DynamicExt W4A16 plugin is still being wired. The
    dequantization follows AutoAWQ GEMM packing: each int32 stores eight 4-bit
    output-channel values and qzeros stores the zero-points directly.
    """

    def tensor(self, key: str, dtype: np.dtype = np.float16) -> np.ndarray:  # type: ignore[override]
        if key not in self._index:
            raise KeyError(f"Missing AWQ tensor: {key}")
        with safe_open(self._index[key], framework="pt", device="cpu") as f:
            tensor = f.get_tensor(key)
        if dtype == np.float16:
            return tensor.detach().to(torch.float16).cpu().numpy()
        if dtype == np.float32:
            return tensor.detach().to(torch.float32).cpu().numpy()
        return tensor.detach().cpu().numpy().astype(dtype)

    def linear(self, prefix: str) -> tuple[np.ndarray, np.ndarray | None]:
        bias_key = f"{prefix}.bias"
        bias = self.tensor(bias_key, np.float16) if self.has(bias_key) else None
        weight_key = f"{prefix}.weight"
        if self.has(weight_key):
            return self.tensor(weight_key, np.float16), bias
        pack = {
            "qweight": AWQWeightLoader.tensor(self, f"{prefix}.qweight"),
            "qzeros": AWQWeightLoader.tensor(self, f"{prefix}.qzeros"),
            "scales": AWQWeightLoader.tensor(self, f"{prefix}.scales"),
        }
        return self._dequant_linear(pack["qweight"], pack["qzeros"], pack["scales"]), bias

    def rms_weight(self, key: str) -> np.ndarray:
        return self.tensor(key, np.float16)

    def embedding(self) -> np.ndarray:
        return self.tensor("model.embed_tokens.weight", np.float16)

    @staticmethod
    def _unpack_nibble(values: np.ndarray, nibble: int) -> np.ndarray:
        return ((values.astype(np.uint32) >> np.uint32(4 * nibble)) & np.uint32(0xF)).astype(np.float32)

    def _dequant_linear(self, qweight: np.ndarray, qzeros: np.ndarray, scales: np.ndarray) -> np.ndarray:
        bits = 4
        group_size = int(qweight.shape[0]) // int(scales.shape[0])
        shifts = np.arange(0, 32, bits, dtype=np.uint32)
        qweight_u = np.ascontiguousarray(qweight.astype(np.int32, copy=False)).view(np.uint32)
        qzeros_u = np.ascontiguousarray(qzeros.astype(np.int32, copy=False)).view(np.uint32)

        iweight = ((qweight_u[:, :, None] >> shifts[None, None, :]) & np.uint32(0xF)).reshape(qweight_u.shape[0], -1)
        izeros = ((qzeros_u[:, :, None] >> shifts[None, None, :]) & np.uint32(0xF)).reshape(qzeros_u.shape[0], -1)

        reverse = np.arange(iweight.shape[1], dtype=np.int32).reshape(-1, 8)[:, [0, 4, 1, 5, 2, 6, 3, 7]].reshape(-1)
        iweight = iweight[:, reverse].astype(np.int16)
        izeros = izeros[:, reverse].astype(np.int16)

        dequant = (
            (iweight - np.repeat(izeros, group_size, axis=0)).astype(np.float32)
            * np.repeat(scales.astype(np.float32), group_size, axis=0)
        ).astype(np.float16)

        # QwenLayerBuilder expects Hugging Face Linear layout [out, in].
        return np.ascontiguousarray(dequant.T)


class AWQPluginWeightLoader(AWQDequantFP16WeightLoader):
    """Expose AWQ linears as TensorRT plugin field payloads.

    Non-linear tensors such as embeddings and RMSNorm weights still use the
    FP16 fallback accessors from AWQDequantFP16WeightLoader.
    """

    use_awq_linear_plugin = True

    def linear_plugin_fields(self, prefix: str) -> dict[str, np.ndarray | int]:
        # Bypass AWQDequantFP16WeightLoader.tensor(): plugin fields must keep
        # qweight/qzeros as the original packed int32 values from safetensors.
        pack = {
            "qweight": AWQWeightLoader.tensor(self, f"{prefix}.qweight"),
            "qzeros": AWQWeightLoader.tensor(self, f"{prefix}.qzeros"),
            "scales": AWQWeightLoader.tensor(self, f"{prefix}.scales"),
        }
        qweight = np.ascontiguousarray(pack["qweight"].reshape(-1).astype(np.int32, copy=False))
        qzeros = np.ascontiguousarray(pack["qzeros"].reshape(-1).astype(np.int32, copy=False))
        scales = np.ascontiguousarray(pack["scales"].reshape(-1).astype(np.float16, copy=False))
        group_size = int(pack["qweight"].shape[0]) // int(pack["scales"].shape[0])
        return {
            "qweight": qweight,
            "qzeros": qzeros,
            "scales_bits": np.ascontiguousarray(scales.view(np.int16)),
            "in_features": int(pack["qweight"].shape[0]),
            "out_features": int(pack["qweight"].shape[1] * 8),
            "group_size": group_size,
        }
