#!/usr/bin/env python3
from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common.project import dump_json, load_json, resolve_path


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Export compact correctness fixtures for Jetson plugin/runtime tests.")
    p.add_argument("--reference-dir", default="reference/outputs/hf_reference")
    p.add_argument("--output-dir", default="reference/outputs/test_inputs")
    p.add_argument("--limit", type=int, default=8)
    return p.parse_args()


def main() -> int:
    args = parse_args()
    ref_dir = resolve_path(args.reference_dir)
    out_dir = resolve_path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    manifest = load_json(ref_dir / "manifest.json")
    exported = []

    for case in manifest["cases"][: args.limit]:
        src = ref_dir / case["case_dir"]
        dst = out_dir / case["case_dir"]
        dst.mkdir(parents=True, exist_ok=True)
        for name in ["input_ids.npy", "position_ids.npy", "last_logits_fp32.npy", "topk_logits.json", "prompt.txt", "generated.txt"]:
            if (src / name).exists():
                shutil.copy2(src / name, dst / name)
        exported.append(case)

    dump_json(out_dir / "manifest.json", {"source_reference_dir": str(ref_dir), "cases": exported})
    print(f"[export] exported {len(exported)} cases to {out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
