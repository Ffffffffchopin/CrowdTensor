"""Deterministic JSONL text slices for model-agnostic causal-LM adapters."""
from __future__ import annotations

import json
from pathlib import Path


def read_text_slice(path: str | Path, start: int, end: int) -> list[str]:
    records: list[str] = []
    with Path(path).open(encoding="utf-8") as handle:
        for index, line in enumerate(handle):
            if index < start:
                continue
            if index >= end:
                break
            item = json.loads(line)
            if isinstance(item, str):
                records.append(item)
            elif "text" in item:
                records.append(str(item["text"]))
            elif "prompt" in item and "completion" in item:
                records.append(f"{item['prompt']}{item['completion']}")
            else:
                raise ValueError("text_record_requires_text_or_prompt_completion")
    if not records:
        raise ValueError("empty_text_slice")
    return records
