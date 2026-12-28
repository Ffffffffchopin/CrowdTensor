"""Gate 4: local Transformers + PEFT LoRA through host/join and export."""
from __future__ import annotations

import json
import os
import pathlib
import re
import subprocess
import sys
import time

import torch
from peft import PeftModel
from tokenizers import Tokenizer, models, pre_tokenizers
from transformers import AutoModelForCausalLM, GPT2Config, GPT2LMHeadModel, PreTrainedTokenizerFast

from crowdtensor.aggregation import CTPackReader, CTPackWriter
from crowdtensor.backends.hf_peft import HfPeftTrainingAdapter, export_peft_adapter
from crowdtensor.core.contracts import ComputeIsland, ModelSpec


ROOT = pathlib.Path(__file__).parents[1]
PYTHON = sys.executable


def _env():
    env = os.environ.copy()
    env.update({"PYTHONPATH": str(ROOT), "CUDA_VISIBLE_DEVICES": "", "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1", "TOKENIZERS_PARALLELISM": "false"})
    return env


def _make_fixture(root: pathlib.Path) -> tuple[pathlib.Path, pathlib.Path, pathlib.Path]:
    model_dir = root / "model"
    model_dir.mkdir()
    config = GPT2Config(vocab_size=32, n_embd=16, n_layer=1, n_head=2,
                        n_positions=32, n_ctx=32, bos_token_id=1, eos_token_id=2,
                        pad_token_id=3)
    torch.manual_seed(20261228)
    GPT2LMHeadModel(config).save_pretrained(model_dir)
    tokenizer = Tokenizer(models.WordLevel({"<unk>": 0, "<bos>": 1, "<eos>": 2,
                                             "<pad>": 3, "hello": 4, "world": 5,
                                             "tiny": 6, "model": 7}, unk_token="<unk>"))
    tokenizer.pre_tokenizer = pre_tokenizers.Whitespace()
    fast = PreTrainedTokenizerFast(tokenizer_object=tokenizer, bos_token="<bos>",
                                   eos_token="<eos>", unk_token="<unk>", pad_token="<pad>")
    fast.save_pretrained(model_dir)
    data = root / "train.jsonl"
    rows = ([{"text": "hello world tiny model"}, {"prompt": "hello ", "completion": "world"},
             {"text": "tiny model hello world"}, {"text": "world hello model tiny"}] * 8)
    data.write_text("\n".join(json.dumps(row) for row in rows) + "\n")
    config_path = root / "task.json"
    config_path.write_text(json.dumps({
        "backend": "hf_peft",
        "model": {"id": str(model_dir), "revision": ""},
        "tokenizer_path": str(model_dir),
        "dataset_path": str(data),
        "dataset": {"samples_per_work": 2},
        "inner_steps": 1,
        "trainable_mode": "lora",
        "lora": {"r": 2, "lora_alpha": 4, "target_modules": ["c_attn"], "lora_dropout": 0.0},
        "learning_rate": 0.2,
        "max_length": 16,
        "algorithm": "diloco_nesterov",
        "outer_lr": 0.5,
        "outer_momentum": 0.5,
    }))
    return model_dir, data, config_path


def _start_host(work: pathlib.Path, config: pathlib.Path, port: int):
    process = subprocess.Popen([PYTHON, "-m", "crowdtensor.cli", "host", "--config", str(config),
                                "--port", str(port), "--work-dir", str(work), "--max-rounds", "4",
                                "--expected-workers", "2"], cwd=ROOT, env=_env(),
                               stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    deadline = time.time() + 20
    while time.time() < deadline:
        line = process.stdout.readline() if process.stdout else ""
        match = re.search(r"^crowdtensor join (\S+)", line.strip())
        if match:
            return process, match.group(1)
        if process.poll() is not None:
            break
        time.sleep(0.01)
    process.kill()
    raise AssertionError("HF host did not publish invite")


def _run_worker(token: str, work: pathlib.Path, units: int):
    work.mkdir()
    return subprocess.run([PYTHON, "-m", "crowdtensor.cli", "join", token, "--work-dir", str(work),
                           "--max-units", str(units)], cwd=ROOT, env=_env(),
                          capture_output=True, text=True, timeout=120)


def _run_workers(token: str, root: pathlib.Path, units: int):
    processes = []
    for name in ("worker-a", "worker-b"):
        work = root / name
        work.mkdir()
        processes.append(subprocess.Popen([PYTHON, "-m", "crowdtensor.cli", "join", token,
                                           "--work-dir", str(work), "--max-units", str(units)],
                                          cwd=ROOT, env=_env(), stdout=subprocess.PIPE,
                                          stderr=subprocess.PIPE, text=True))
    results = []
    for process in processes:
        stdout, stderr = process.communicate(timeout=180)
        results.append((process.returncode, stdout, stderr))
    return results


def _loss(model_dir: pathlib.Path, adapter_dir: pathlib.Path, tokenizer_dir: pathlib.Path) -> float:
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(tokenizer_dir)
    model = AutoModelForCausalLM.from_pretrained(model_dir)
    model = PeftModel.from_pretrained(model, adapter_dir)
    encoded = tokenizer(["hello world tiny model", "tiny model hello world"], return_tensors="pt", padding=True)
    with torch.no_grad():
        return float(model(**encoded, labels=encoded["input_ids"]).loss)


def _checkpoint_loss(model_dir: pathlib.Path, checkpoint: pathlib.Path, tokenizer_dir: pathlib.Path,
                     task_data: dict) -> float:
    adapter = HfPeftTrainingAdapter()
    run = adapter.prepare(ModelSpec(str(model_dir), "", metadata=task_data),
                          ComputeIsland("eval", "cpu", {}))
    adapter.sync_checkpoint(run, checkpoint)
    encoded = run.tokenizer(["hello world tiny model", "tiny model hello world"],
                            return_tensors="pt", padding=True)
    with torch.no_grad():
        return float(run.model(**encoded, labels=encoded["input_ids"]).loss)


def _base_loss(model_dir: pathlib.Path) -> float:
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(model_dir)
    model = AutoModelForCausalLM.from_pretrained(model_dir)
    encoded = tokenizer(["hello world tiny model", "tiny model hello world"], return_tensors="pt", padding=True)
    with torch.no_grad():
        return float(model(**encoded, labels=encoded["input_ids"]).loss)


def test_gate4_hf_peft_zero_config_and_export(tmp_path: pathlib.Path):
    model_dir, _, task = _make_fixture(tmp_path)
    host_dir = tmp_path / "run"
    host, token = _start_host(host_dir, task, 18782)
    results = _run_workers(token, tmp_path, 4)
    assert all(code == 0 for code, _, _ in results), results
    assert host.wait(timeout=60) == 0
    artifacts = host_dir / "artifacts"
    assert (artifacts / "checkpoint_4.ctpack").exists()

    final_reader = CTPackReader(artifacts / "checkpoint_4.ctpack")
    initial_reader = CTPackReader(host_dir / "base.ctpack")
    assert set(final_reader.list_keys())
    assert set(final_reader.list_keys()) == set(initial_reader.list_keys())
    assert len(final_reader.list_keys()) == 2
    assert sum(final_reader.items[key]["shape"][0] * (final_reader.items[key]["shape"][1] if len(final_reader.items[key]["shape"]) > 1 else 1) for key in final_reader.list_keys()) < 512

    model = AutoModelForCausalLM.from_pretrained(model_dir)
    base_params = sum(parameter.numel() for parameter in model.parameters())
    trainable_params = sum(int(torch.tensor(final_reader.read_tensor(key).shape).prod()) for key in final_reader.list_keys())
    assert trainable_params < base_params

    adapter = HfPeftTrainingAdapter()
    task_data = json.loads(task.read_text())
    spec = ModelSpec(str(model_dir), "", metadata=task_data)
    run = adapter.prepare(spec, ComputeIsland("check", "cpu", {}))
    adapter.sync_checkpoint(run, artifacts / "checkpoint_4.ctpack")
    export_dir = tmp_path / "exported"
    export_peft_adapter(spec, artifacts / "checkpoint_4.ctpack", export_dir)
    assert (export_dir / "adapter_config.json").exists()
    assert any(export_dir.glob("adapter_model.*"))

    cli_export = tmp_path / "cli-export"
    cli_result = subprocess.run([PYTHON, "-m", "crowdtensor.cli", "export", "--config", str(task),
                                 "--checkpoint", str(artifacts / "checkpoint_4.ctpack"),
                                 "--output", str(cli_export)], cwd=ROOT, env=_env(),
                                capture_output=True, text=True, timeout=120)
    assert cli_result.returncode == 0, cli_result.stdout + cli_result.stderr
    assert (cli_export / "adapter_config.json").exists()

    round_losses = [_base_loss(model_dir)]
    for index in range(1, 5):
        round_losses.append(_checkpoint_loss(model_dir, artifacts / f"checkpoint_{index}.ctpack",
                                             model_dir, task_data))

    restored = AutoModelForCausalLM.from_pretrained(model_dir)
    restored = PeftModel.from_pretrained(restored, export_dir)
    encoded = run.tokenizer(["hello world tiny model"], return_tensors="pt")
    with torch.no_grad():
        expected = run.model(**encoded).logits
        actual = restored(**encoded).logits
    max_error = float((expected - actual).abs().max())
    assert max_error < 1e-5

    # Compare the first uploaded INT8 delta against an equivalent raw-fp32
    # container reconstructed from its decoded tensors.
    delta_path = next((path / "artifact.bin" for path in artifacts.iterdir()
                       if path.is_dir() and (path / "artifact.bin").exists()
                       and path.name != "base"))
    delta_reader = CTPackReader(delta_path)
    raw_delta = tmp_path / "decoded-raw.ctpack"
    raw_writer = CTPackWriter(raw_delta)
    for key in delta_reader.list_keys():
        raw_writer.add(key, delta_reader.read_tensor(key), "raw_fp32")
    raw_writer.close()
    print({"base_params": base_params, "trainable_lora_params": trainable_params,
           "round_losses": round_losses, "base_loss": round_losses[0],
           "final_loss": _loss(model_dir, export_dir, model_dir),
           "delta_int8_bytes": delta_path.stat().st_size,
           "delta_raw_bytes": raw_delta.stat().st_size,
           "logits_max_abs_error": max_error})
    assert delta_path.stat().st_size < raw_delta.stat().st_size
    assert min(round_losses[1:]) < round_losses[0]
