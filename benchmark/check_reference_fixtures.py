#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Check exported PC reference fixtures on Jetson.")
    p.add_argument("--fixtures", default="tests/fixtures/reference")
    p.add_argument("--output", default="docs/fp16_baseline_report.md")
    return p.parse_args()


def main() -> int:
    args = parse_args()
    fixtures = Path(args.fixtures)
    manifest_path = fixtures / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))

    rows = []
    ok = True
    for case in manifest["cases"]:
        case_dir = fixtures / case["case_dir"]
        input_ids = np.load(case_dir / "input_ids.npy")
        position_ids = np.load(case_dir / "position_ids.npy")
        logits = np.load(case_dir / "last_logits_fp32.npy")
        topk = json.loads((case_dir / "topk_logits.json").read_text(encoding="utf-8"))

        case_ok = (
            input_ids.shape == position_ids.shape
            and logits.ndim == 2
            and logits.shape[0] == 1
            and len(topk["indices"]) > 0
        )
        ok = ok and case_ok
        rows.append(
            {
                "id": case["id"],
                "prompt_tokens": int(input_ids.shape[1]),
                "vocab_size": int(logits.shape[1]),
                "top1": int(topk["indices"][0]),
                "ok": case_ok,
            }
        )

    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as f:
        f.write("# FP16 Baseline Fixture Check\n\n")
        f.write("This report validates that PC/WSL HF reference fixtures are present on Jetson.\n")
        f.write("It does not replace the final TensorRT FP16 decoder baseline comparison.\n\n")
        f.write(f"- cases: {len(rows)}\n")
        f.write(f"- ok: {str(ok).lower()}\n\n")
        f.write("| id | prompt_tokens | vocab_size | top1 | ok |\n")
        f.write("| --- | ---: | ---: | ---: | --- |\n")
        for row in rows:
            f.write(
                f"| {row['id']} | {row['prompt_tokens']} | {row['vocab_size']} | {row['top1']} | {str(row['ok']).lower()} |\n"
            )
    print(f"[fixtures] cases={len(rows)} ok={ok} output={out}")
    return 0 if ok else 2


if __name__ == "__main__":
    raise SystemExit(main())
