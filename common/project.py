from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any, Iterable


def repo_root() -> Path:
    """Return the repository root from any script location.

    The project is intentionally script-friendly: every tool can be launched
    from the repo root or from another working directory without losing access
    to configs, model files, or output folders.
    """

    return Path(__file__).resolve().parents[1]


def resolve_path(path: str | os.PathLike[str], base: Path | None = None) -> Path:
    """Resolve project-relative paths against the repository root."""

    p = Path(path)
    if p.is_absolute():
        return p
    return (base or repo_root()) / p


def load_json(path: str | os.PathLike[str]) -> dict[str, Any]:
    with resolve_path(path).open("r", encoding="utf-8") as f:
        return json.load(f)


def dump_json(path: str | os.PathLike[str], obj: Any) -> None:
    p = resolve_path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open("w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)
        f.write("\n")


def iter_jsonl(path: str | os.PathLike[str]) -> Iterable[dict[str, Any]]:
    with resolve_path(path).open("r", encoding="utf-8") as f:
        for line_no, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            try:
                yield json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSONL at {path}:{line_no}: {exc}") from exc


def write_jsonl(path: str | os.PathLike[str], rows: Iterable[dict[str, Any]]) -> None:
    p = resolve_path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def prompt_to_text(tokenizer: Any, messages: list[dict[str, str]], add_generation_prompt: bool = True) -> str:
    """Convert chat messages to the exact text consumed by Qwen tokenizer.

    Correctness checks must anchor on tokenizer parity. This helper centralizes
    chat-template usage so reference generation, AWQ calibration, and exported
    Jetson tests all see identical prompt serialization.
    """

    if hasattr(tokenizer, "apply_chat_template"):
        return tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=add_generation_prompt,
        )
    return "\n".join(f"{m['role']}: {m['content']}" for m in messages)


def ensure_dir(path: str | os.PathLike[str]) -> Path:
    p = resolve_path(path)
    p.mkdir(parents=True, exist_ok=True)
    return p
