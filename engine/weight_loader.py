from __future__ import annotations

from pathlib import Path
from typing import Iterable

import numpy as np
import torch
from safetensors import safe_open


class FP16WeightLoader:
    """Lazy HF safetensors loader for TensorRT FP16 baseline builds.

    Qwen2.5-1.5B is large enough that eagerly materializing every tensor in
    Python would waste memory. The loader indexes safetensors files once, then
    converts only the requested tensor to FP16 numpy when the TensorRT layer is
    created.
    """

    def __init__(self, model_dir: str | Path):
        self.model_dir = Path(model_dir)
        self._index: dict[str, Path] = {}
        self._build_index()

    def _build_index(self) -> None:
        files = sorted(self.model_dir.glob("*.safetensors"))
        if not files:
            raise FileNotFoundError(f"No safetensors files found in {self.model_dir}")
        for file_path in files:
            with safe_open(file_path, framework="pt", device="cpu") as f:
                for key in f.keys():
                    self._index[key] = file_path

    def has(self, key: str) -> bool:
        return key in self._index

    def keys(self) -> Iterable[str]:
        return self._index.keys()

    def tensor(self, key: str, dtype: np.dtype = np.float16) -> np.ndarray:
        if key not in self._index:
            raise KeyError(f"Missing tensor: {key}")
        with safe_open(self._index[key], framework="pt", device="cpu") as f:
            tensor = f.get_tensor(key)
        if dtype == np.float16:
            return tensor.detach().to(torch.float16).cpu().numpy()
        if dtype == np.float32:
            return tensor.detach().to(torch.float32).cpu().numpy()
        return tensor.detach().cpu().numpy().astype(dtype)

    def linear(self, prefix: str) -> tuple[np.ndarray, np.ndarray | None]:
        weight = self.tensor(f"{prefix}.weight", np.float16)
        bias_key = f"{prefix}.bias"
        bias = self.tensor(bias_key, np.float16) if self.has(bias_key) else None
        return weight, bias

    def rms_weight(self, key: str) -> np.ndarray:
        return self.tensor(key, np.float16)

    def embedding(self) -> np.ndarray:
        return self.tensor("model.embed_tokens.weight", np.float16)
