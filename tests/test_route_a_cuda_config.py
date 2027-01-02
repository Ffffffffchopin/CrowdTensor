"""Route A preflight/configuration tests; these do not allocate a GPU."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest
import torch

from crowdtensor.backends.hf_peft import HfPeftTrainingAdapter
from crowdtensor.backends.text_data import sha256_file, validate_dataset_digest
from crowdtensor.core.contracts import ComputeIsland


def test_dataset_digest_is_streaming_and_pinned(tmp_path: Path):
    path = tmp_path / "data.jsonl"
    path.write_bytes(b'{"text":"one"}\n{"text":"two"}\n')
    expected = hashlib.sha256(path.read_bytes()).hexdigest()
    assert sha256_file(path) == expected
    assert validate_dataset_digest(path, expected) == expected
    with pytest.raises(ValueError, match="dataset_sha256_mismatch"):
        validate_dataset_digest(path, "0" * 64)


def test_device_and_dtype_policy_is_explicit_without_cuda():
    adapter = HfPeftTrainingAdapter()
    assert adapter.resolve_device({}, ComputeIsland("cpu", "cpu", {})).type == "cpu"
    assert adapter.resolve_dtype({"dtype": "fp32"}, torch.device("cpu")) is torch.float32
    assert adapter.resolve_dtype({"dtype": "fp16"}, torch.device("cpu")) is torch.float16
    assert adapter.resolve_dtype({"dtype": "bf16"}, torch.device("cpu")) is torch.bfloat16
    if not torch.cuda.is_available():
        with pytest.raises(ValueError, match="cuda_runtime_unavailable"):
            adapter.resolve_device({"device": "cuda"}, ComputeIsland("gpu", "cuda", {}))


def test_route_a_metadata_is_serializable_and_has_required_knobs(tmp_path: Path):
    data = tmp_path / "gsm8k-slice.jsonl"
    data.write_text('{"text":"question answer"}\n', encoding="utf-8")
    metadata = {
        "device": "auto", "dtype": "fp16", "gradient_checkpointing": True,
        "max_seq_len": 512, "batch_size": 1, "grad_accum_steps": 2,
        "inner_lr": 2e-4, "seed": 20261229,
        "dataset_path": str(data), "dataset_sha256": sha256_file(data),
        "trainable_mode": "lora", "lora": {"r": 8, "target_modules": ["q_proj", "v_proj"]},
        "inner_steps": 16, "outer_lr": 0.5, "outer_momentum": 0.5,
    }
    assert json.loads(json.dumps(metadata))["inner_steps"] == 16
    assert validate_dataset_digest(data, metadata["dataset_sha256"])
