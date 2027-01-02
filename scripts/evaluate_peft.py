#!/usr/bin/env python3
"""Independent held-out evaluator for a CrowdTensor PEFT export.

This deliberately lives outside the controller. It loads a standard PEFT
directory with upstream Transformers/PEFT and reports NLL, perplexity, and an
optional exact-match score for JSONL records containing ``text`` or
``prompt``/``completion``.
"""
from __future__ import annotations

import argparse
import json
import math
import re
from pathlib import Path


def _texts(path: Path):
    for line in path.open(encoding="utf-8"):
        item = json.loads(line)
        if isinstance(item, str):
            yield item, None, item
        elif "text" in item:
            yield str(item["text"]), item.get("answer"), str(item["text"])
        elif "prompt" in item and "completion" in item:
            yield f"{item['prompt']}{item['completion']}", item.get("answer", item["completion"]), item["prompt"]
        elif "question" in item and "answer" in item:
            prompt = f"Question: {item['question']}\nAnswer:"
            yield prompt, item["answer"], prompt
        else:
            raise ValueError("record_requires_text_or_prompt_completion")


def _answer(text: str) -> str | None:
    """Extract a numeric GSM8K answer from common response formats."""
    if not text:
        return None
    patterns = (
        r"####\s*\$?([-+]?\d[\d,]*(?:\.\d+)?)",
        r"\\boxed\s*\{\s*\$?([-+]?\d[\d,]*(?:\.\d+)?)\s*\}",
        r"(?:answer|equals|=)\s*:?\s*\$?([-+]?\d[\d,]*(?:\.\d+)?)\s*\.?\s*$",
    )
    value = None
    for pattern in patterns:
        match = re.search(pattern, text, flags=re.IGNORECASE | re.DOTALL)
        if match:
            value = match.group(1)
            break
    if value is None:
        matches = re.findall(r"\$?([-+]?\d[\d,]*(?:\.\d+)?)", text)
        value = matches[-1] if matches else None
    if value is None:
        return None
    number = float(value.replace(",", ""))
    return str(int(number)) if number.is_integer() else format(number, ".12g")


def _same_answer(predicted: str | None, expected: str | None) -> bool:
    return predicted is not None and expected is not None and predicted == _answer(expected)


def evaluate(base_model: str, adapter: str, data: Path, max_length: int = 512,
             batch_size: int = 32, max_new_tokens: int = 256) -> dict:
    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(base_model)
    tokenizer.padding_side = "left"
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token or tokenizer.unk_token
    model = PeftModel.from_pretrained(AutoModelForCausalLM.from_pretrained(base_model), adapter)
    model.eval()
    total_nll = 0.0
    total_tokens = 0
    exact = 0
    answered = 0
    with torch.no_grad():
        rows = list(_texts(data))
        for start in range(0, len(rows), max(1, batch_size)):
            batch = rows[start:start + max(1, batch_size)]
            texts = [row[0] for row in batch]
            encoded = tokenizer(texts, return_tensors="pt", padding=True,
                                truncation=True, max_length=max_length)
            labels = encoded["input_ids"].clone()
            labels[encoded["attention_mask"] == 0] = -100
            output = model(**encoded, labels=labels)
            count = int(encoded["attention_mask"].sum().item())
            total_nll += float(output.loss) * count
            total_tokens += count
            expected = [str(row[1]).strip() if row[1] is not None else None for row in batch]
            if any(value is not None for value in expected):
                prompt_encoded = tokenizer([row[2] for row in batch], return_tensors="pt", padding=True,
                                           truncation=True, max_length=max_length)
                generated = model.generate(**prompt_encoded, max_new_tokens=max_new_tokens,
                                           do_sample=False, pad_token_id=tokenizer.pad_token_id)
                prompt_width = prompt_encoded["input_ids"].shape[1]
                for index, answer in enumerate(expected):
                    if answer is None:
                        continue
                    answered += 1
                    decoded = tokenizer.decode(generated[index, prompt_width:], skip_special_tokens=True)
                    exact += int(_same_answer(_answer(decoded), answer))
    nll = total_nll / max(total_tokens, 1)
    return {"tokens": total_tokens, "nll": nll, "ppl": math.exp(min(nll, 20)),
            "exact_matches": exact, "exact_total": answered,
            "exact_match_rate": exact / answered if answered else None}


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-model", required=True)
    parser.add_argument("--adapter", required=True)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--max-length", type=int, default=512)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--max-new-tokens", type=int, default=256)
    args = parser.parse_args()
    print(json.dumps(evaluate(args.base_model, args.adapter, args.data, args.max_length,
                              args.batch_size, args.max_new_tokens), sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
