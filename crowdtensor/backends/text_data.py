"""Deterministic JSONL text slices for model-agnostic causal-LM adapters."""
from __future__ import annotations

import json
import hashlib
from pathlib import Path


def read_text_slice(path: str | Path, start: int, end: int) -> list[str]:
    return [record["text"] for record in read_text_records(path, start, end)]


def read_text_records(path: str | Path, start: int, end: int) -> list[dict[str, str | None]]:
    """Read a deterministic slice while retaining optional SFT prompt metadata."""
    records: list[str] = []
    structured: list[dict[str, str | None]] = []
    with Path(path).open(encoding="utf-8") as handle:
        for index, line in enumerate(handle):
            if index < start:
                continue
            if index >= end:
                break
            item = json.loads(line)
            if isinstance(item, str):
                structured.append({"text": item, "prompt": None})
            elif "text" in item:
                structured.append({"text": str(item["text"]), "prompt": None})
            elif "prompt" in item and "completion" in item:
                prompt = str(item["prompt"])
                structured.append({"text": f"{prompt}{item['completion']}", "prompt": prompt})
            else:
                raise ValueError("text_record_requires_text_or_prompt_completion")
    if not structured:
        raise ValueError("empty_text_slice")
    return structured


def sha256_file(path: str | Path, *, chunk_size: int = 1024 * 1024) -> str:
    """Return a streaming digest for a dataset file."""
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        while chunk := handle.read(chunk_size):
            digest.update(chunk)
    return digest.hexdigest()


def validate_dataset_digest(path: str | Path, expected: str | None) -> str:
    """Validate an optional pinned dataset digest and return the actual digest."""
    actual = sha256_file(path)
    if expected and actual.lower() != expected.lower():
        raise ValueError(f"dataset_sha256_mismatch:{actual}")
    return actual
