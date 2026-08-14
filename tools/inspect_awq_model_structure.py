#!/usr/bin/env python3
from __future__ import annotations

from awq import AutoAWQForCausalLM


def main() -> int:
    model = AutoAWQForCausalLM.from_quantized(
        "models/awq_qwen2.5_1.5b",
        trust_remote_code=True,
        safetensors=True,
        fuse_layers=False,
        device_map="auto",
    )
    print(type(model))
    for name, module in list(model.named_modules())[:120]:
        print(name, type(module))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
