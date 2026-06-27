from __future__ import annotations

import ctypes
from pathlib import Path


def load_plugin_library(path: str | Path) -> ctypes.CDLL:
    """Load the project plugin library before TensorRT deserializes engines."""

    resolved = Path(path).resolve()
    if not resolved.exists():
        raise FileNotFoundError(f"Plugin library not found: {resolved}")
    lib = ctypes.CDLL(str(resolved))
    if hasattr(lib, "qwen_trt_plugin_registry_describe"):
        lib.qwen_trt_plugin_registry_describe()
    return lib
