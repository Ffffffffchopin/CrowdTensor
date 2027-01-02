#!/usr/bin/env python3
"""Bounded real Qwen2.5-0.5B Route A gate for a remote GPU runtime.

The controller and aggregation path are CrowdTensor code. The model execution
is delegated to Transformers and PEFT. The script intentionally keeps all
large model files on the remote runtime and writes only a compact JSON report
and LoRA exports to the output directory.
"""
from __future__ import annotations

import hashlib
import json
import multiprocessing as mp
import os
import re
import shutil
import sys
import time
import traceback
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

MODEL_ID = "Qwen/Qwen2.5-0.5B-Instruct"
MODEL_REVISION = "7ae557604adf67be50417f59c2c2f167def9a775"
DATASET_REVISION = "740312add88f781978c0658806c59bc2815b9866"
SEED = 20261229
TRAIN_ROWS = 768
HELDOUT_ROWS = 128
ROUNDS = 6
INNER_STEPS = 16
ROWS_PER_WORK = 64
GRAD_ACCUM = 4
MAX_SEQ_LEN = 512
EVAL_MAX_NEW_TOKENS = 256
# Qwen's 151k vocabulary makes a 32-row, 512-token logits tensor too large
# even on a 16 GiB T4.  This is an evaluation micro-batch, independent of the
# training batch; keeping it at one bounds the peak activation allocation.
# Four examples keep the vocabulary logits and KV cache bounded on a 16 GiB
# accelerator while avoiding the one-example generation slowdown.
EVAL_BATCH_SIZE = 4
LORA = {"r": 8, "lora_alpha": 16, "lora_dropout": 0.05,
        "target_modules": ["q_proj", "k_proj", "v_proj", "o_proj"]}


def repair_remote_peft_environment() -> None:
    """Keep PEFT on its standard LoRA path on incompatible remote images."""
    try:
        from importlib.metadata import PackageNotFoundError, version
        from packaging.version import Version
        installed = version("torchao")
    except (ImportError, PackageNotFoundError):
        return
    if Version(installed) >= Version("0.16.0"):
        return
    # Disable only the incompatible optional dispatcher in this process.
    # Never uninstall packages from a user's environment.
    try:
        import peft.import_utils as peft_import_utils
        import peft.tuners.lora.torchao as peft_torchao
        import peft.tuners.lora.model as peft_lora_model
        peft_import_utils.is_torchao_available = lambda: False
        peft_torchao.is_torchao_available = lambda: False
        # Recent PEFT constructs this dispatcher list inside the replacement
        # method. Patch the bound dispatcher itself so stale image imports
        # cannot probe the incompatible optional package.
        def disabled_torchao_dispatcher(*args, **kwargs):
            return None
        peft_lora_model.dispatch_torchao = disabled_torchao_dispatcher
    except Exception:
        pass


def digest(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        while chunk := stream.read(1024 * 1024):
            h.update(chunk)
    return h.hexdigest()


def metadata(dataset: Path, *, codec: str = "int8_blockwise") -> dict:
    return {
        "device": "cuda", "dtype": "fp16", "seed": SEED,
        "dataset_path": str(dataset), "dataset_sha256": digest(dataset),
        "tokenizer_path": MODEL_ID, "trainable_mode": "lora",
        "lora": dict(LORA), "gradient_checkpointing": False,
        "max_seq_len": MAX_SEQ_LEN, "max_length": MAX_SEQ_LEN,
        "batch_size": 1, "grad_accum_steps": GRAD_ACCUM,
        "inner_lr": 2e-4, "max_grad_norm": 1.0,
        "codec": codec,
    }


def write_jsonl(dataset: Path, heldout: Path) -> dict:
    dataset.parent.mkdir(parents=True, exist_ok=True)
    try:
        from datasets import load_dataset
        rows = load_dataset("openai/gsm8k", "main", split="train", revision=DATASET_REVISION)
        test = load_dataset("openai/gsm8k", "main", split="test", revision=DATASET_REVISION)
        train_rows = list(rows.select(range(TRAIN_ROWS)))
        test_rows = list(test.select(range(HELDOUT_ROWS)))
    except ImportError:
        import requests
        def fetch(split, length):
            # The public rows endpoint caps one response at 100 records.
            records = []
            for offset in range(0, length, 100):
                count = min(100, length - offset)
                response = requests.get(
                    "https://datasets-server.huggingface.co/rows",
                    params={"dataset": "openai/gsm8k", "config": "main",
                            "split": split, "offset": offset, "length": count,
                            "revision": DATASET_REVISION}, timeout=120)
                response.raise_for_status()
                records.extend(item["row"] for item in response.json()["rows"])
            return records
        train_rows = fetch("train", TRAIN_ROWS)
        test_rows = fetch("test", HELDOUT_ROWS)

    # Materialize the exact Qwen instruction template once, then use the same
    # prompt bytes for SFT and held-out generation.  This avoids comparing a
    # chat-formatted model with a plain completion prompt.
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, revision=MODEL_REVISION)
    tokenizer.padding_side = "left"

    def record(row):
        prompt = tokenizer.apply_chat_template(
            [{"role": "user", "content": (
                "Solve this GSM8K math problem step by step. End your response "
                "with `#### <final_number>`.\n\n" + row["question"])}],
            tokenize=False, add_generation_prompt=True)
        return {"prompt": prompt,
                "completion": f"{row['answer']}{tokenizer.eos_token or ''}"}

    with dataset.open("w", encoding="utf-8") as stream:
        for row in train_rows:
            stream.write(json.dumps(record(row), ensure_ascii=False) + "\n")
    with heldout.open("w", encoding="utf-8") as stream:
        for row in test_rows:
            stream.write(json.dumps(record(row), ensure_ascii=False) + "\n")
    return {"train_rows": TRAIN_ROWS, "heldout_rows": HELDOUT_ROWS,
            "train_sha256": digest(dataset), "heldout_sha256": digest(heldout)}


def spec(dataset: Path) -> ModelSpec:
    from crowdtensor.core.contracts import ModelSpec
    return ModelSpec(MODEL_ID, MODEL_REVISION, "causal_lm", metadata(dataset))


def worker_loop(gpu_id: int, commands, results, dataset: str, initial_path: str):
    os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu_id)
    try:
        repair_remote_peft_environment()
        from crowdtensor.backends.hf_peft import HfPeftTrainingAdapter
        from crowdtensor.core.contracts import ComputeIsland, DataSlice, WorkUnit
        adapter = HfPeftTrainingAdapter()
        run = adapter.prepare(spec(Path(dataset)), ComputeIsland(
            f"remote-gpu-{gpu_id}", "cuda", {"device": "cuda"}))
        if gpu_id == 0:
            adapter.write_checkpoint(run, Path(initial_path), codec="raw_fp32")
        results.put({"event": "ready", "gpu": gpu_id,
                     "trainable": run.model.get_nb_trainable_parameters()[0]
                     if hasattr(run.model, "get_nb_trainable_parameters")
                     else sum(p.numel() for p in run.model.parameters() if p.requires_grad)})
        while True:
            command = commands.get()
            if command[0] == "stop":
                return
            if command[0] != "run":
                raise ValueError("unknown_worker_command")
            _, checkpoint, start, end, output, round_index, codec, logical_worker, reset_inner_optimizer = command
            adapter.sync_checkpoint(run, Path(checkpoint), reset_inner_optimizer=reset_inner_optimizer)
            base_bytes = Path(checkpoint).stat().st_size
            work = WorkUnit(
                f"route-a-r{round_index}-worker{logical_worker}", "route-a", "elastic_delta",
                _checkpoint_ref(Path(checkpoint), round_index), round_index,
            DataSlice("gsm8k-main", DATASET_REVISION,
                          "train", start, end, str(start), SEED),
                INNER_STEPS, 0, __import__("datetime").datetime.now(
                    __import__("datetime").timezone.utc) + __import__("datetime").timedelta(minutes=20))
            started = time.perf_counter()
            delta = adapter.run_local_steps(run, work, Path(output).parent, codec=codec)
            elapsed = time.perf_counter() - started
            actual = Path(output).parent / f"{work.work_id}.ctpack"
            if actual != Path(output):
                actual.replace(output)
            results.put({"event": "done", "gpu": gpu_id, "round": round_index,
                         "elapsed": elapsed, "base_bytes": base_bytes,
                         "delta_bytes": Path(output).stat().st_size,
                         "loss_start": delta.loss_start, "loss_end": delta.loss_end,
                         "tokens": delta.tokens_processed,
                         "samples": delta.samples_processed})
    except Exception as exc:
        results.put({"event": "error", "gpu": gpu_id, "error": repr(exc),
                     "traceback": traceback.format_exc()})


def _checkpoint_ref(path: Path, step: int):
    from crowdtensor.core.contracts import ArtifactRef, CheckpointRef
    data = path.read_bytes()
    return CheckpointRef(f"checkpoint-{step}", step,
                         ArtifactRef("base", str(path), len(data), hashlib.sha256(data).hexdigest(),
                                    "raw_fp32", 0, 1))


def wait_events(results, expected: int, timeout: float):
    deadline = time.time() + timeout
    events = []
    while len(events) < expected and time.time() < deadline:
        remaining = max(0.1, deadline - time.time())
        try:
            event = results.get(timeout=min(5.0, remaining))
        except Exception:
            continue
        if event.get("event") == "error":
            raise RuntimeError(event.get("error", "worker_error") + "\n" + event.get("traceback", ""))
        events.append(event)
    if len(events) != expected:
        raise TimeoutError(f"worker_events_timeout:{len(events)}/{expected}")
    return events


def run_distributed(root: Path, dataset: Path, *, codec: str, initial: Path) -> dict:
    import torch
    from crowdtensor.aggregation.streaming_aggregator import StreamingDeltaAggregator
    from crowdtensor.core.contracts import DeltaSyncConfig
    path_root = root / codec
    path_root.mkdir(parents=True, exist_ok=True)
    base = path_root / "checkpoint_0.ctpack"
    shutil.copy2(initial, base)
    state = None
    context = mp.get_context("spawn")
    results = context.Queue()
    visible_gpu_count = max(1, int(torch.cuda.device_count()))
    # A 6 GB card cannot hold two independent 0.5B LoRA workers reliably.
    # Keep two logical contributors and serialize them on one device when only
    # one GPU is available; the data slices and aggregation remain unchanged.
    parallel_workers = visible_gpu_count >= 2
    process_count = 2 if parallel_workers else 1
    commands = [context.Queue() for _ in range(process_count)]
    gpu_ids = [0, 1] if parallel_workers else [0]
    workers = [context.Process(target=worker_loop,
                               args=(gpu_ids[index], commands[index], results, str(dataset), str(initial)),
                               daemon=True) for index in range(process_count)]
    for process in workers:
        process.start()
    ready = wait_events(results, len(workers), 900)
    round_records = []
    try:
        for round_index in range(ROUNDS):
            round_dir = path_root / f"round_{round_index + 1}"
            round_dir.mkdir()
            delta_paths = []
            for worker_index in range(2):
                output = round_dir / f"worker_{worker_index}.ctpack"
                delta_paths.append(output)
                start = round_index * 128 + worker_index * ROWS_PER_WORK
                if parallel_workers:
                    commands[worker_index].put(("run", str(base), start, start + ROWS_PER_WORK,
                                                str(output), round_index, codec, worker_index, False))
            events = []
            for expected_worker in range(2):
                if parallel_workers:
                    events.extend(wait_events(results, 1, 1200))
                else:
                    commands[0].put(("run", str(base),
                                     round_index * 128 + expected_worker * ROWS_PER_WORK,
                                     round_index * 128 + (expected_worker + 1) * ROWS_PER_WORK,
                                     str(delta_paths[expected_worker]), round_index, codec,
                                     expected_worker, True))
                    events.extend(wait_events(results, 1, 1200))
            state_path = path_root / f"outer_state_{round_index}.ctpack" if state else None
            next_base = path_root / f"checkpoint_{round_index + 1}.ctpack"
            next_state = path_root / f"outer_state_{round_index + 1}.ctpack"
            config = DeltaSyncConfig(algorithm="diloco_nesterov", outer_lr=0.7,
                                     outer_momentum=0.7, max_staleness=0,
                                     staleness_decay=1.0, min_tokens=1)
            checkpoint = StreamingDeltaAggregator(config).execute(
                base, state_path, delta_paths, next_base, next_state,
                weights=[float(event["tokens"]) for event in events])
            state = next_state
            base = next_base
            round_records.append({"round": round_index + 1, "events": events,
                                  "checkpoint_bytes": next_base.stat().st_size,
                                  "delta_bytes": sum(path.stat().st_size for path in delta_paths),
                                  "checkpoint_id": checkpoint.checkpoint_id})
    finally:
        for command in commands:
            command.put(("stop",))
        for process in workers:
            process.join(timeout=30)
            if process.is_alive():
                process.terminate()
    return {"codec": codec, "checkpoint": str(base),
            "checkpoint_paths": [str(path_root / "checkpoint_0.ctpack")] + [
                str(path_root / f"checkpoint_{record['round']}.ctpack")
                for record in round_records],
            "rounds": round_records,
            "visible_gpu_count": visible_gpu_count,
            "worker_gpu_ids": [0, 1] if parallel_workers else [0, 0],
            "execution_mode": "parallel" if parallel_workers else "serialized_single_gpu",
            "ready": ready, "total_delta_bytes": sum(r["delta_bytes"] for r in round_records)}


def _tokenizer_and_model(device="cuda", dtype=None):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, revision=MODEL_REVISION)
    # Generation on decoder-only models must left-pad batched prompts.  Keep
    # this explicit because some upstream tokenizer revisions default to right
    # padding even when a pad token is assigned below.
    tokenizer.padding_side = "left"
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token or tokenizer.unk_token
    dtype = dtype or torch.float16
    model = AutoModelForCausalLM.from_pretrained(MODEL_ID, revision=MODEL_REVISION,
                                                 torch_dtype=dtype).to(device)
    model.eval()
    return model, tokenizer


def _evaluate_model(model, tokenizer, heldout: Path, *, max_new_tokens=EVAL_MAX_NEW_TOKENS,
                    batch_size=EVAL_BATCH_SIZE, generate=True):
    import torch
    from crowdtensor.backends.hf_peft import completion_labels
    model.eval()
    rows = [json.loads(line) for line in heldout.read_text(encoding="utf-8").splitlines()]
    total_nll = 0.0; total_tokens = 0; exact = 0; examples = []
    def parse_answer(text):
        patterns = (r"####\s*\$?([-+]?\d[\d,]*(?:\.\d+)?)",
                    r"\\boxed\s*\{\s*\$?([-+]?\d[\d,]*(?:\.\d+)?)\s*\}",
                    r"(?:answer|equals|=)\s*:?\s*\$?([-+]?\d[\d,]*(?:\.\d+)?)\s*\.?\s*$")
        value = None
        for pattern in patterns:
            match = re.search(pattern, text or "", flags=re.IGNORECASE | re.DOTALL)
            if match:
                value = match.group(1)
                break
        if value is None:
            matches = re.findall(r"\$?([-+]?\d[\d,]*(?:\.\d+)?)", text or "")
            value = matches[-1] if matches else None
        if value is None:
            return None
        number = float(value.replace(",", ""))
        return str(int(number)) if number.is_integer() else format(number, ".12g")

    for offset in range(0, len(rows), batch_size):
        batch = rows[offset:offset + batch_size]
        prompts = [row["prompt"] for row in batch]
        texts = [row["prompt"] + row["completion"] for row in batch]
        encoded = tokenizer(texts, return_tensors="pt", padding=True, truncation=True,
                            max_length=MAX_SEQ_LEN).to(model.device)
        lengths = [len(tokenizer(prompt, add_special_tokens=False)["input_ids"])
                   for prompt in prompts]
        labels = completion_labels(encoded["input_ids"], encoded["attention_mask"], lengths)
        if not (labels[:, 1:] != -100).any(dim=1).all():
            raise ValueError("no_supervised_tokens_after_truncation")
        with torch.no_grad():
            output = model(**encoded, labels=labels)
        count = int((labels[:, 1:] != -100).sum().item())
        total_nll += float(output.loss) * count; total_tokens += count
        if generate:
            prompt_encoded = tokenizer(prompts, return_tensors="pt", padding=True,
                                       truncation=True, max_length=MAX_SEQ_LEN).to(model.device)
            with torch.no_grad():
                generated = model.generate(**prompt_encoded, max_new_tokens=max_new_tokens,
                                           do_sample=False, pad_token_id=tokenizer.pad_token_id)
            prompt_width = prompt_encoded["input_ids"].shape[1]
            for index, row in enumerate(batch):
                text = tokenizer.decode(generated[index, prompt_width:], skip_special_tokens=True)
                predicted = parse_answer(text)
                expected = parse_answer(row["completion"])
                if predicted is not None and predicted == expected:
                    exact += 1
                if len(examples) < 3:
                    examples.append({"generated": text, "predicted": predicted, "expected": expected,
                                     "prompt": row["prompt"]})
    nll = total_nll / max(1, total_tokens)
    return {"nll": nll, "ppl": float(np.exp(min(nll, 20))),
            "exact_matches": exact, "exact_total": len(rows),
            "exact_match_rate": exact / len(rows), "tokens": total_tokens,
            "examples": examples, "max_new_tokens": max_new_tokens if generate else None,
            "batch_size": batch_size}


def evaluate_nll_curve(checkpoints: list[Path | None], dataset: Path, heldout: Path) -> list[dict]:
    """Evaluate Round 0..N NLL while reusing one loaded model per path."""
    import torch
    from crowdtensor.backends.hf_peft import HfPeftTrainingAdapter
    from crowdtensor.core.contracts import ComputeIsland

    if checkpoints[0] is None:
        model, tokenizer = _tokenizer_and_model()
        result = [_evaluate_model(model, tokenizer, heldout, generate=False)]
        for index, checkpoint in enumerate(checkpoints[1:], 1):
            del model
            torch.cuda.empty_cache()
            adapter = HfPeftTrainingAdapter()
            run = adapter.prepare(spec(dataset), ComputeIsland("curve", "cuda", {"device": "cuda"}))
            adapter.sync_checkpoint(run, checkpoint)
            result.append(_evaluate_model(run.model, run.tokenizer, heldout, generate=False))
            model, tokenizer = run.model, run.tokenizer
        del model
        torch.cuda.empty_cache()
        return [{"round": i, "nll": x["nll"], "ppl": x["ppl"]} for i, x in enumerate(result)]

    adapter = HfPeftTrainingAdapter()
    run = adapter.prepare(spec(dataset), ComputeIsland("curve", "cuda", {"device": "cuda"}))
    result = []
    for index, checkpoint in enumerate(checkpoints):
        adapter.sync_checkpoint(run, checkpoint)
        current = _evaluate_model(run.model, run.tokenizer, heldout, generate=False)
        result.append({"round": index, "nll": current["nll"], "ppl": current["ppl"]})
    del run
    torch.cuda.empty_cache()
    return result


def hardware_report() -> dict:
    import importlib.metadata
    import torch
    devices = []
    for index in range(torch.cuda.device_count()):
        props = torch.cuda.get_device_properties(index)
        devices.append({"index": index, "name": props.name,
                        "total_memory_bytes": int(props.total_memory)})
    try:
        bnb_version = importlib.metadata.version("bitsandbytes")
        bnb = {"available": True, "version": bnb_version}
    except importlib.metadata.PackageNotFoundError:
        bnb = {"available": False, "version": None}
    return {"gpu_devices": devices, "parallel_gpu_count": len(devices),
            "bitsandbytes": bnb, "torch_version": torch.__version__}


def audit_weights(checkpoint: Path, adapter_dir: Path, model=None) -> dict:
    """Check every saved LoRA key, not just the intersection of two key sets."""
    from safetensors.torch import load_file
    from crowdtensor.aggregation import CTPackReader

    reader = CTPackReader(checkpoint)
    names = reader.list_keys()
    exported = load_file(adapter_dir / "adapter_model.safetensors", device="cpu")
    key_map = {key.replace(".default.", "."): key for key in names}
    if (not names or len(key_map) != len(names) or set(key_map) != set(exported)
            or len(reader.index["tensors"]) != len(names)):
        raise ValueError("export_tensor_keys_mismatch")

    def compare(tensors):
        error, bitwise, dtypes = 0.0, True, set()
        if set(tensors) != set(names):
            raise ValueError("reload_tensor_keys_mismatch")
        for name in names:
            source = reader.read_tensor(name)
            candidate = tensors[name].detach().cpu().contiguous()
            dtypes.add(str(candidate.dtype))
            value = candidate.float().numpy()
            if (value.shape != source.shape or not np.isfinite(source).all()
                    or not np.isfinite(value).all()):
                raise ValueError("invalid_tensor_shape_or_value")
            error = max(error, float(np.max(np.abs(source - value))))
            bitwise &= (str(candidate.dtype) == "torch.float32"
                        and source.tobytes() == value.tobytes())
        return error, bitwise, sorted(dtypes)

    diff, equal, dtypes = compare({key_map[k]: t for k, t in exported.items()})
    record = {"weight_max_abs_diff": diff, "export_bitwise_equal": equal,
              "tensor_count": len(names), "export_dtypes": dtypes}
    if model is not None:
        parameters = {k: t for k, t in model.named_parameters() if ".lora_" in k}
        diff, equal, dtypes = compare(parameters)
        record.update(reload_weight_max_abs_diff=diff, reload_bitwise_equal=equal,
                      reload_dtypes=dtypes)
    return record


def independent_reload(report_checkpoint: Path, adapter_dir: Path, dataset: Path, heldout: Path) -> dict:
    """Audit disk and runtime weights separately from inference numerics."""
    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM
    from crowdtensor.backends.hf_peft import HfPeftTrainingAdapter
    from crowdtensor.core.contracts import ComputeIsland

    adapter = HfPeftTrainingAdapter()
    run = adapter.prepare(spec(dataset), ComputeIsland("reload", "cuda", {"device": "cuda"}))
    adapter.sync_checkpoint(run, report_checkpoint)
    run.model.eval()
    tokenizer = run.tokenizer
    row = json.loads(heldout.read_text(encoding="utf-8").splitlines()[0])
    encoded = tokenizer(row["prompt"], return_tensors="pt").to(run.device)
    reference = audit_weights(report_checkpoint, adapter_dir, run.model)
    base_dtype = run.model.get_input_embeddings().weight.dtype
    with torch.inference_mode():
        expected = run.model(**encoded).logits.float().cpu()
    del run
    torch.cuda.empty_cache()

    base = AutoModelForCausalLM.from_pretrained(
        MODEL_ID, revision=MODEL_REVISION, torch_dtype=base_dtype).to("cuda")
    # PEFT's default autocast promotes adapter weights to FP32; disabling
    # it can silently round FP32 adapter values upon installation on FP16.
    reloaded = PeftModel.from_pretrained(base, adapter_dir).eval()
    audit = audit_weights(report_checkpoint, adapter_dir, reloaded)
    if not (reference["reload_bitwise_equal"] and audit["export_bitwise_equal"]
            and audit["reload_bitwise_equal"]):
        raise ValueError(f"adapter_weight_mismatch: {audit}")
    with torch.inference_mode():
        actual = reloaded(**encoded).logits.float().cpu()
    max_error = float((expected - actual).abs().max())
    if not np.isfinite(max_error):
        raise ValueError("nonfinite_reload_logits")
    metrics = _evaluate_model(reloaded, tokenizer, heldout, generate=True)
    return {**audit, "logits_max_abs_error": max_error, "base_dtype": str(base_dtype),
            "checkpoint_weight_max_abs_diff": reference["reload_weight_max_abs_diff"],
            "nll": metrics["nll"], "ppl": metrics["ppl"],
            "exact_matches": metrics["exact_matches"], "exact_total": metrics["exact_total"],
            "exact_match_rate": metrics["exact_match_rate"],
            "generated_examples": metrics["examples"]}


def evaluate_checkpoint(checkpoint: Path | None, dataset: Path, heldout: Path, output: Path | None = None):
    import torch
    from crowdtensor.core.contracts import ComputeIsland
    if checkpoint is None:
        model, tokenizer = _tokenizer_and_model()
        result = _evaluate_model(model, tokenizer, heldout)
        del model
        torch.cuda.empty_cache()
        return result
    from crowdtensor.backends.hf_peft import HfPeftTrainingAdapter, export_peft_adapter
    adapter = HfPeftTrainingAdapter()
    run = adapter.prepare(spec(dataset), ComputeIsland("eval", "cuda", {"device": "cuda"}))
    adapter.sync_checkpoint(run, checkpoint)
    result = _evaluate_model(run.model, run.tokenizer, heldout)
    if output is not None:
        output = Path(output)
        output.mkdir(parents=True, exist_ok=True)
        # Reuse the already loaded controller model.  Calling the generic
        # exporter here would briefly load a second 0.5B model on the T4.
        run.model.save_pretrained(output)
        run.tokenizer.save_pretrained(output)
    del run
    torch.cuda.empty_cache()
    return result


def centralized(root: Path, dataset: Path, initial: Path) -> dict:
    import torch
    from crowdtensor.aggregation.streaming_aggregator import StreamingDeltaAggregator
    from crowdtensor.backends.hf_peft import HfPeftTrainingAdapter
    from crowdtensor.core.contracts import ComputeIsland, DataSlice, DeltaSyncConfig, WorkUnit
    adapter = HfPeftTrainingAdapter()
    run = adapter.prepare(spec(dataset), ComputeIsland("centralized", "cuda", {"device": "cuda"}))
    adapter.sync_checkpoint(run, initial)
    output_root = root / "centralized"
    output_root.mkdir(parents=True, exist_ok=True)
    checkpoints = [initial]
    events = []
    import datetime
    for round_index in range(ROUNDS):
        round_started = time.perf_counter()
        # Two sequential Work Units are the centralized reference for the same
        # 128 rows consumed by the two distributed contributors.  Keeping one
        # optimizer/model session makes this exactly 32 inner steps per round.
        for worker_index in range(2):
            start = round_index * 128 + worker_index * ROWS_PER_WORK
            work = WorkUnit(
                f"centralized-r{round_index}-w{worker_index}", "route-a", "elastic_delta",
                _checkpoint_ref(checkpoints[-1], round_index), round_index,
                DataSlice("gsm8k-main", DATASET_REVISION, "train", start,
                          start + ROWS_PER_WORK, str(start), SEED), INNER_STEPS, 0,
                datetime.datetime.now(datetime.timezone.utc) + datetime.timedelta(hours=1))
            delta = adapter.run_local_steps(run, work, output_root, codec="raw_fp32")
            events.append({"round": round_index + 1, "worker": worker_index,
                           "loss_start": delta.loss_start, "loss_end": delta.loss_end,
                           "samples": delta.samples_processed})
        next_path = output_root / f"checkpoint_{round_index + 1}.ctpack"
        adapter.write_checkpoint(run, next_path, codec="raw_fp32")
        checkpoints.append(next_path)
        events[-2:][0]["round_seconds"] = time.perf_counter() - round_started
    del run
    torch.cuda.empty_cache()
    return {"checkpoint": str(checkpoints[-1]),
            "checkpoint_paths": [str(path) for path in checkpoints],
            "rounds": events}


def dry_run_tiny_cpu(output: Path) -> dict:
    """Validate the complete evidence schema without model/network/GPU use."""
    output.mkdir(parents=True, exist_ok=True)
    required = {
        "dry_run": True, "completed": False, "schema_fixture_only": True,
        "hardware": {"gpu_devices": [], "parallel_gpu_count": 0,
                     "bitsandbytes": {"available": False, "version": None}},
        "round_curves": {
            "centralized": [{"round": i, "nll": 1.0 / (i + 1), "ppl": 2.0}
                            for i in range(ROUNDS + 1)],
            "diloco_raw_fp32": [{"round": i, "nll": 1.0 / (i + 1), "ppl": 2.0}
                                for i in range(ROUNDS + 1)],
            "diloco_int8_blockwise": [{"round": i, "nll": 1.0 / (i + 1), "ppl": 2.0}
                                       for i in range(ROUNDS + 1)],
        },
        "final_metrics": {
            "base": {"nll": 1.0, "ppl": 2.0, "exact_matches": 0,
                     "exact_total": HELDOUT_ROWS, "wall_clock_seconds": 0.01,
                     "max_new_tokens": EVAL_MAX_NEW_TOKENS},
            "centralized": {"nll": 0.5, "ppl": 1.6, "exact_matches": 0,
                            "exact_total": HELDOUT_ROWS, "wall_clock_seconds": 0.01,
                            "max_new_tokens": EVAL_MAX_NEW_TOKENS},
            "diloco_raw_fp32": {"nll": 0.5, "ppl": 1.6, "exact_matches": 0,
                                "exact_total": HELDOUT_ROWS, "wall_clock_seconds": 0.01,
                                "max_new_tokens": EVAL_MAX_NEW_TOKENS},
            "diloco_int8_blockwise": {"nll": 0.5, "ppl": 1.6, "exact_matches": 0,
                                       "exact_total": HELDOUT_ROWS, "wall_clock_seconds": 0.01,
                                       "max_new_tokens": EVAL_MAX_NEW_TOKENS},
        },
        "compression": {"raw_fp32_delta_bytes": 400, "int8_blockwise_delta_bytes": 100,
                        "per_work_unit_bytes": {"raw_fp32": 200, "int8_blockwise": 50},
                        "measured_compression_ratio": 4.0},
        "independent_reload": {"logits_max_abs_error": 0.0, "nll": 0.5,
                               "ppl": 1.6, "exact_matches": 0,
                               "exact_total": HELDOUT_ROWS},
        "sample_generations": [{"expected": "1", "base_generated": "#### 1",
                                "base_predicted": "1", "int8_generated": "#### 1",
                                "int8_predicted": "1"}],
        "exported_adapter": {"files": [{"name": "adapter_model.safetensors",
                                          "bytes": 100}], "total_bytes": 100},
        "max_new_tokens": EVAL_MAX_NEW_TOKENS,
    }
    path = output / "route_a_complete_evidence.json"
    path.write_text(json.dumps(required, indent=2, sort_keys=True), encoding="utf-8")
    assert required["max_new_tokens"] == EVAL_MAX_NEW_TOKENS
    for key in ("hardware", "round_curves", "final_metrics", "compression",
                "independent_reload", "sample_generations", "exported_adapter"):
        assert required[key]
    print(json.dumps({"dry_run": True, "output": str(path),
                      "max_new_tokens": EVAL_MAX_NEW_TOKENS,
                      "fields": sorted(required)}, sort_keys=True), flush=True)
    return required


def main(argv=None):
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--dry-run-tiny-cpu", action="store_true")
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args(argv)
    if args.dry_run_tiny_cpu:
        return dry_run_tiny_cpu(args.output or Path("/tmp/route-a-dry-run"))
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    repair_remote_peft_environment()
    root = args.output or Path(os.environ.get("CROWDTENSOR_ROUTE_A_OUT", "artifacts/route-a-0.5b"))
    root.mkdir(parents=True, exist_ok=True)
    dataset = root / "gsm8k_train_768.jsonl"
    heldout = root / "gsm8k_heldout_128.jsonl"
    data_info = write_jsonl(dataset, heldout)
    initial = root / "checkpoint_0.ctpack"
    # The worker that writes the initial checkpoint also validates the actual
    # model and LoRA graph before any round is counted.
    warm = mp.get_context("spawn")
    q = warm.Queue(); r = warm.Queue()
    process = warm.Process(target=worker_loop, args=(0, q, r, str(dataset), str(initial)))
    process.start(); ready = wait_events(r, 1, 900); q.put(("stop",)); process.join(timeout=30)
    if not initial.exists():
        raise RuntimeError("initial_checkpoint_missing")
    started_at = time.perf_counter(); phase_times = {}
    phase_started = time.perf_counter(); print("ROUTE_A_PHASE base_eval", flush=True)
    base_eval = evaluate_checkpoint(None, dataset, heldout)
    phase_times["base_eval_seconds"] = time.perf_counter() - phase_started
    phase_started = time.perf_counter(); print("ROUTE_A_PHASE centralized_train", flush=True)
    centralized_result = centralized(root, dataset, initial)
    centralized_path = Path(centralized_result["checkpoint"])
    phase_times["centralized_train_seconds"] = time.perf_counter() - phase_started
    phase_started = time.perf_counter(); print("ROUTE_A_PHASE centralized_eval", flush=True)
    central_eval = evaluate_checkpoint(centralized_path, dataset, heldout, root / "exports" / "centralized")
    phase_times["centralized_eval_seconds"] = time.perf_counter() - phase_started
    phase_started = time.perf_counter(); print("ROUTE_A_PHASE raw_fp32_train", flush=True)
    fp32 = run_distributed(root, dataset, codec="raw_fp32", initial=initial)
    fp32_path = Path(fp32["checkpoint"])
    phase_times["raw_fp32_train_seconds"] = time.perf_counter() - phase_started
    phase_started = time.perf_counter(); print("ROUTE_A_PHASE raw_fp32_eval", flush=True)
    fp32_eval = evaluate_checkpoint(fp32_path, dataset, heldout, root / "exports" / "raw_fp32")
    phase_times["raw_fp32_eval_seconds"] = time.perf_counter() - phase_started
    phase_started = time.perf_counter(); print("ROUTE_A_PHASE int8_train", flush=True)
    int8 = run_distributed(root, dataset, codec="int8_blockwise", initial=initial)
    int8_path = Path(int8["checkpoint"])
    phase_times["int8_train_seconds"] = time.perf_counter() - phase_started
    phase_started = time.perf_counter(); print("ROUTE_A_PHASE int8_eval", flush=True)
    int8_eval = evaluate_checkpoint(int8_path, dataset, heldout, root / "exports" / "int8_blockwise")
    phase_times["int8_eval_seconds"] = time.perf_counter() - phase_started
    phase_started = time.perf_counter(); print("ROUTE_A_PHASE curves", flush=True)
    central_curve = evaluate_nll_curve([Path(p) for p in centralized_result["checkpoint_paths"]], dataset, heldout)
    raw_curve = evaluate_nll_curve([Path(p) for p in fp32["checkpoint_paths"]], dataset, heldout)
    int8_curve = evaluate_nll_curve([Path(p) for p in int8["checkpoint_paths"]], dataset, heldout)
    curve_seconds = time.perf_counter() - phase_started
    phase_started = time.perf_counter(); print("ROUTE_A_PHASE independent_reload", flush=True)
    int8_adapter_dir = root / "exports" / "int8_blockwise"
    reload_result = independent_reload(int8_path, int8_adapter_dir, dataset, heldout)
    reload_seconds = time.perf_counter() - phase_started
    hardware = hardware_report()
    adapter_files = []
    if int8_adapter_dir.exists():
        for file in sorted(int8_adapter_dir.rglob("*")):
            if file.is_file():
                adapter_files.append({"name": str(file.relative_to(int8_adapter_dir)),
                                      "bytes": file.stat().st_size})
    final_metrics = {
        "base": {**base_eval, "wall_clock_seconds": phase_times["base_eval_seconds"]},
        "centralized": {**central_eval, "wall_clock_seconds": (
            phase_times["centralized_train_seconds"] + phase_times["centralized_eval_seconds"])},
        "diloco_raw_fp32": {**fp32_eval, "wall_clock_seconds": (
            phase_times["raw_fp32_train_seconds"] + phase_times["raw_fp32_eval_seconds"])},
        "diloco_int8_blockwise": {**int8_eval, "wall_clock_seconds": (
            phase_times["int8_train_seconds"] + phase_times["int8_eval_seconds"])},
    }
    report = {
        "schema": "crowdtensor_route_a_qwen05b_v1", "completed": True,
        "model": {"id": MODEL_ID, "revision": MODEL_REVISION,
                   "license": "Apache-2.0"},
        "data": {**data_info, "revision": DATASET_REVISION}, "seed": SEED,
        "protocol": {"rounds": ROUNDS, "inner_steps": INNER_STEPS,
                      "rows_per_work": ROWS_PER_WORK, "contributors": 2,
                      "lora": LORA, "outer_lr": 0.7, "outer_momentum": 0.7,
                      "sequence_length": MAX_SEQ_LEN, "gradient_accumulation": GRAD_ACCUM},
        "hardware": hardware,
        "max_new_tokens": EVAL_MAX_NEW_TOKENS,
        "final_metrics": final_metrics,
        "base": base_eval, "centralized": {**centralized_result, "eval": central_eval},
        "diloco_raw_fp32": {**fp32, "eval": fp32_eval},
        "diloco_int8_blockwise": {**int8, "eval": int8_eval},
        "initial_ready": ready,
        "finished_at_unix": time.time(),
        "round_curves": {"centralized": central_curve, "diloco_raw_fp32": raw_curve,
                         "diloco_int8_blockwise": int8_curve},
        "independent_reload": reload_result,
        "exported_adapter": {"files": adapter_files,
                              "total_bytes": sum(item["bytes"] for item in adapter_files)},
        "sample_generations": [{"expected": item["expected"],
                                "base_generated": base_eval["examples"][index]["generated"],
                                "base_predicted": base_eval["examples"][index]["predicted"],
                                "int8_generated": int8_eval["examples"][index]["generated"],
                                "int8_predicted": int8_eval["examples"][index]["predicted"]}
                               for index, item in enumerate(int8_eval["examples"][:3])],
        "compression": {"raw_fp32_delta_bytes": fp32["total_delta_bytes"],
                        "int8_blockwise_delta_bytes": int8["total_delta_bytes"],
                        "per_work_unit_bytes": {
                            "raw_fp32": [event["delta_bytes"] for round_item in fp32["rounds"]
                                         for event in round_item["events"]],
                            "int8_blockwise": [event["delta_bytes"] for round_item in int8["rounds"]
                                               for event in round_item["events"]]},
                        "measured_compression_ratio": fp32["total_delta_bytes"] / int8["total_delta_bytes"]},
        "phase_times_seconds": {**phase_times, "curve_seconds": curve_seconds,
                                "independent_reload_seconds": reload_seconds,
                                "total_seconds": time.perf_counter() - started_at},
    }
    (root / "route_a_report.json").write_text(json.dumps(report, indent=2, sort_keys=True), encoding="utf-8")
    compact = {
        "schema": report["schema"],
        "completed": report["completed"],
        "base": report["base"],
        "centralized": report["centralized"]["eval"],
        "raw_fp32": report["diloco_raw_fp32"]["eval"],
        "int8_blockwise": report["diloco_int8_blockwise"]["eval"],
        "raw_delta_bytes": report["diloco_raw_fp32"]["total_delta_bytes"],
        "int8_delta_bytes": report["diloco_int8_blockwise"]["total_delta_bytes"],
        "raw_ready": report["diloco_raw_fp32"]["ready"],
        "int8_ready": report["diloco_int8_blockwise"]["ready"],
        "hardware": report["hardware"],
        "round_curves": report["round_curves"],
        "independent_reload": report["independent_reload"],
        "exported_adapter": report["exported_adapter"],
        "phase_times_seconds": report["phase_times_seconds"],
    }
    print(json.dumps(compact, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
