from __future__ import annotations

import importlib.util
from pathlib import Path


def _module():
    path = Path(__file__).parents[1] / "scripts" / "evaluate_peft.py"
    spec = importlib.util.spec_from_file_location("evaluate_peft", path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def test_gsm8k_answer_parser_formats():
    parse = _module()._answer
    assert parse("work\n#### 42") == "42"
    assert parse(r"therefore $\\boxed{1,200}$") == "1200"
    assert parse("The answer is $42.0.") == "42"
    assert parse("answer = -3.0") == "-3"
    assert parse("no numeric answer") is None


def test_gsm8k_answer_parser_uses_last_number_as_fallback():
    assert _module()._answer("steps 2, 4, and finally 16") == "16"
