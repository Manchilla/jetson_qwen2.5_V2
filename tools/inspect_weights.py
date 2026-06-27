#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from safetensors import safe_open

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common.project import dump_json, resolve_path


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Inspect safetensors weight keys, shapes, and dtypes.")
    p.add_argument("--model-dir", required=True)
    p.add_argument("--output", default="")
    p.add_argument("--filter", default="")
    return p.parse_args()


def main() -> int:
    args = parse_args()
    model_dir = resolve_path(args.model_dir)
    files = sorted(model_dir.glob("*.safetensors"))
    if not files:
        raise FileNotFoundError(f"No .safetensors files found in {model_dir}")

    rows = []
    for file_path in files:
        with safe_open(file_path, framework="pt", device="cpu") as f:
            for key in f.keys():
                if args.filter and args.filter not in key:
                    continue
                tensor = f.get_tensor(key)
                rows.append(
                    {
                        "file": file_path.name,
                        "key": key,
                        "shape": list(tensor.shape),
                        "dtype": str(tensor.dtype),
                    }
                )

    for row in rows[:300]:
        print(f"{row['dtype']:>12} {str(row['shape']):>24} {row['key']}")
    if len(rows) > 300:
        print(f"... {len(rows) - 300} more tensors")

    summary = {"model_dir": str(model_dir), "tensor_count": len(rows), "tensors": rows}
    output = args.output or str(model_dir / "weights_manifest.json")
    dump_json(output, summary)
    print(f"[inspect] wrote {output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
