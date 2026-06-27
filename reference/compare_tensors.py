#!/usr/bin/env python3
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common.project import dump_json, resolve_path


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Compare two .npy tensors with absolute and relative error metrics.")
    p.add_argument("--expected", required=True)
    p.add_argument("--actual", required=True)
    p.add_argument("--atol", type=float, default=1e-2)
    p.add_argument("--rtol", type=float, default=1e-2)
    p.add_argument("--output", default="")
    return p.parse_args()


def main() -> int:
    args = parse_args()
    expected = np.load(resolve_path(args.expected))
    actual = np.load(resolve_path(args.actual))
    if expected.shape != actual.shape:
        result = {"ok": False, "reason": "shape_mismatch", "expected_shape": list(expected.shape), "actual_shape": list(actual.shape)}
    else:
        diff = np.abs(expected.astype(np.float32) - actual.astype(np.float32))
        denom = np.maximum(np.abs(expected.astype(np.float32)), 1e-8)
        rel = diff / denom
        result = {
            "ok": bool(np.allclose(expected, actual, atol=args.atol, rtol=args.rtol)),
            "shape": list(expected.shape),
            "max_abs": float(diff.max()) if diff.size else 0.0,
            "mean_abs": float(diff.mean()) if diff.size else 0.0,
            "max_rel": float(rel.max()) if rel.size else 0.0,
            "mean_rel": float(rel.mean()) if rel.size else 0.0,
            "atol": args.atol,
            "rtol": args.rtol,
        }

    print(result)
    if args.output:
        dump_json(args.output, result)
    return 0 if result["ok"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
