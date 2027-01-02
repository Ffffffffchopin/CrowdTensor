#!/usr/bin/env python3
"""Measure three greedy decode paths on one pair of models.

One injected RTT per claim-with-work / compact-result exchange, not per idle
poll. The lockstep baseline is deliberately different from ordinary one-way
SSE streaming. CPU preflight exercises the same protocol with shorter inputs.
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import importlib
import importlib.metadata
import json
import multiprocessing
import os
import queue
import secrets
import socket
import subprocess
import sys
import tempfile
import threading
import time
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import httpx
import torch
import uvicorn

from crowdtensor.backends.hf_infer import HfCausalInferenceAdapter, HfInferenceRun
from crowdtensor.core.contracts import ComputeIsland, InferenceRequest, ModelSpec
from crowdtensor.runtime.inference_worker import run_inference_worker
from crowdtensor.transport.http_server import HttpTransportServer

DRAFT = ("Qwen/Qwen2.5-0.5B-Instruct", "7ae557604adf67be50417f59c2c2f167def9a775")
TARGET = ("Qwen/Qwen2.5-7B-Instruct", "a09a35458c702b33eeacc393d103063234e8bc28")
FALLBACK = ("Qwen/Qwen2.5-3B-Instruct", "aa8e72537993ba99e69dfaafa59ed015b17504d1")
K = 4
PROMPTS = {
    "gsm8k": "Janet's ducks lay 16 eggs each day. She eats 3 for breakfast and bakes "
             "muffins with 4. She sells all remaining eggs at $2 each. Explain step by "
             "step how much money she makes daily and check the result.",
    "python": "Implement a Python least recently used cache with get and put in O(1) "
              "time. Include code, type annotations, and a small example.",
    "technical": "Explain how a transformer KV cache works during prefill and decoding. "
                 "Give a numerical example of the memory cost.",
    "json": "Extract the order as JSON, including item name, quantity, unit price, "
            "item total and grand total. Ada ordered 4 pencils at $2.50 each, "
            "3 folders at $4 each and 2 notebooks at $7.50 each on 2025-05-14.",
    "logic": "Five talks A, B, C, D, E occupy consecutive slots. B is immediately after D, "
             "A is before D, E is after B, C is before A. Derive the order step by step "
             "and explain why it is unique.",
}
LOCAL, WAN, SPLIT = "target_only_0ms", "target_only_150ms_wan", "split_speculative_150ms_wan"


def progress(phase, **fields):
    print("CT_PROGRESS " + json.dumps({"phase": phase, **fields}), flush=True)


def sync(run):
    if run.device.type == "cuda":
        torch.cuda.synchronize(run.device)


def tiny(role):
    from tokenizers import Tokenizer, models, pre_tokenizers
    from transformers import GPT2Config, GPT2LMHeadModel, PreTrainedTokenizerFast
    vocab = {"<unk>": 0, "<eos>": 1, **{f"t{i}": i + 2 for i in range(30)}}
    tokenizer = Tokenizer(models.WordLevel(vocab, unk_token="<unk>"))
    tokenizer.pre_tokenizer = pre_tokenizers.Whitespace()
    fast = PreTrainedTokenizerFast(tokenizer_object=tokenizer, unk_token="<unk>", eos_token="<eos>")
    layers = 1 if role == "draft" else 2
    torch.manual_seed(20261229 + layers)
    model = GPT2LMHeadModel(GPT2Config(vocab_size=32, n_positions=192, n_embd=16,
                                       n_layer=layers, n_head=2, bos_token_id=0, eos_token_id=1)).eval()
    return HfInferenceRun(model, fast, torch.device("cpu"), f"tiny-gpt2-{layers}l")


def load_model(pair, device, quantization):
    model_id, revision = pair
    if pair == TARGET and quantization != "nf4":
        raise ValueError("7b_requires_nf4")
    progress("loading", model=model_id, quantization=quantization)
    spec = ModelSpec(model_id, revision, metadata={"device": device, "dtype": "fp16",
                                                 "quantization": quantization})
    run = HfCausalInferenceAdapter().prepare(spec, ComputeIsland("node", "cuda", {}))
    if quantization == "nf4" and not getattr(run.model, "is_loaded_in_4bit", False):
        raise RuntimeError("target_not_quantized")
    if any(p.device != run.device for p in run.model.parameters()):
        raise RuntimeError("unexpected_model_placement")
    return run


def prepare_nf4(site):
    try:
        importlib.metadata.version("bitsandbytes")
    except importlib.metadata.PackageNotFoundError:
        progress("install_nf4")
        subprocess.run([sys.executable, "-m", "pip", "install", "--only-binary=:all:",
                        "--no-cache-dir", "--no-deps", "--disable-pip-version-check",
                        "--target", str(site), "bitsandbytes>=0.48.0"],
                       stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=45, check=True)
        sys.path.insert(0, str(site))
        importlib.invalidate_caches()
    import bitsandbytes as bnb
    # Exercise the native kernel on GPU 1 before downloading the 7B weights.
    with torch.inference_mode():
        layer = bnb.nn.Linear4bit(128, 64, bias=False, compute_dtype=torch.float16,
                                  quant_type="nf4").to("cuda:1")
        x = torch.ones((1, 128), dtype=torch.float16, device="cuda:1")
        if not torch.isfinite(layer(x)).all():
            raise ValueError("nf4_kernel_invalid")
    return bnb.__version__


def target_model(cpu, site):
    if cpu:
        return tiny("target"), None, "none", None, None
    torch.cuda.set_device(1)
    torch.cuda.reset_peak_memory_stats(1)
    version = None
    try:
        version = prepare_nf4(site)
        run = load_model(TARGET, "cuda:1", "nf4")
        HfCausalInferenceAdapter().greedy_decoder(run).verify([1, 2], [3] * K)
        return run, TARGET[1], "nf4", version, None
    except Exception as exc:
        failure = type(exc).__name__
        progress("fallback", reason=failure)
    run = None
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(1)
    return load_model(FALLBACK, "cuda:1", "none"), FALLBACK[1], "none", version, failure


def describe(run, revision, quantization):
    vocab = json.dumps(run.tokenizer.get_vocab(), sort_keys=True, ensure_ascii=False).encode()
    return {"model": run.model_name, "revision": revision, "device": str(run.device),
            "quantization": quantization, "dtype": str(run.model.get_input_embeddings().weight.dtype),
            "vocabulary_sha256": hashlib.sha256(vocab).hexdigest(),
            "logit_width": run.model.get_output_embeddings().weight.shape[0]}


def memory(run):
    if run.device.type != "cuda":
        return {}
    props = torch.cuda.get_device_properties(run.device)
    return {"model": props.name, "total_memory_bytes": props.total_memory,
            "peak_allocated_bytes": torch.cuda.max_memory_allocated(run.device),
            "peak_reserved_bytes": torch.cuda.max_memory_reserved(run.device)}


def encode(run, name):
    request = InferenceRequest(name, run.model_name,
                               ({"role": "user", "content": PROMPTS[name]},))
    text = HfCausalInferenceAdapter()._prompt(run, request)
    return run.tokenizer(text)["input_ids"]


def local_baseline(target, length):
    adapter = HfCausalInferenceAdapter()
    adapter.greedy_decoder(target).propose([2, 3], 3)
    results = {}
    for name in PROMPTS:
        prefix = encode(target, name)
        sync(target)
        start = time.perf_counter()
        ids = adapter.greedy_decoder(target).propose(prefix, length)
        sync(target)
        results[name] = {"ids": ids, "seconds": time.perf_counter() - start, "prefix": prefix}
    return results


class MeteredClient(httpx.Client):
    """Measure actual HTTP bodies and inject half the RTT on each data leg."""

    def __init__(self, url, token, rtt):
        super().__init__(base_url=url, headers={"Authorization": f"Bearer {token}"},
                         timeout=30, trust_env=False)
        self.delay = rtt / 2000
        self.exchanges = []
        self.polls = 0

    def send(self, request, **kwargs):
        endpoint = request.url.path.split("/")[-1]
        if endpoint == "verify_draft":
            time.sleep(self.delay)
        response = super().send(request, **kwargs)
        if endpoint == "claim_infer":
            self.polls += 1
            task = response.json().get("task")
            if task:
                self.claim_bytes = len(response.content)
                self.metadata = task["metadata"]
                time.sleep(self.delay)
        elif endpoint == "verify_draft":
            response.raise_for_status()
            body = json.loads(request.content)
            self.exchanges.append({
                "sequence": self.metadata["sequence_id"],
                "proposed": len(self.metadata["draft_token_ids"]),
                "accepted": body["accepted_count"], "claim_bytes": self.claim_bytes,
                "result_bytes": len(request.content), "ack_bytes": len(response.content),
            })
        return response


def worker(url, token, cpu, site, rtt, length, messages, stop):
    try:
        target, revision, quant, bnb, failure = target_model(cpu, site)
        progress("local_cached_baseline")
        info = describe(target, revision, quant)
        info.update(bitsandbytes=bnb, fallback_reason=failure)
        local = local_baseline(target, length)
        with MeteredClient(url, token, rtt) as client:
            response = client.post("/v1/nodes/register", json={"island_id": "target",
                                   "runtime": target.device.type}).raise_for_status().json()
            messages.put(("ready", (info, local)))
            run_inference_worker(client, response["session_id"], response["task"],
                                 SimpleNamespace(max_units=2 * length * len(PROMPTS) + 1),
                                 prepared=target, stop=stop)
            messages.put(("done", (client.exchanges, client.polls, memory(target))))
    except Exception as exc:
        messages.put(("failed", type(exc).__name__))
        raise


@contextmanager
def host(root, token, draft, port):
    host = HttpTransportServer(root, token, lease_seconds=30)
    host.task_config = {"mode": "infer", "inference_backend": "hf_infer",
                        "speculative_k": K, "draft_model": {"id": draft.model_name},
                        "ignore_eos": True, "inference_timeout": 15}
    host._draft_adapter, host._draft_run = HfCausalInferenceAdapter(), draft
    with socket.socket() as sock:
        sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        sock.bind(("127.0.0.1", port))
        url = f"http://127.0.0.1:{sock.getsockname()[1]}"
        server = uvicorn.Server(uvicorn.Config(host.app, log_level="error", lifespan="off",
                                              loop="asyncio", ws="none"))
        thread = threading.Thread(target=server.run, kwargs={"sockets": [sock]}, daemon=True)
        thread.start()
        try:
            deadline = time.monotonic() + 10
            while not server.started:
                if not thread.is_alive() or time.monotonic() > deadline:
                    raise RuntimeError("host_failed_to_start")
                time.sleep(0.005)
            yield host, url
        finally:
            server.should_exit = True
            thread.join(timeout=5)


def stream(client, model, name, mode, length):
    body = {"model": model, "messages": [{"role": "user", "content": PROMPTS[name]}],
            "request_id": mode + ":" + name, "max_tokens": length, "temperature": 0, "stream": True}
    ids, chunks, finished, done = [], 0, False, False
    started = time.perf_counter()
    with client.stream("POST", "/v1/chat/completions", json=body) as response:
        response.raise_for_status()
        if not response.headers["content-type"].startswith("text/event-stream"):
            raise ValueError("not_sse")
        for line in response.iter_lines():
            if not line.startswith("data: "):
                continue
            if line == "data: [DONE]":
                done = True
                continue
            chunk = json.loads(line[6:])
            if done or chunk["object"] != "chat.completion.chunk" or chunk["id"] != body["request_id"]:
                raise ValueError("invalid_sse_chunk")
            ids.extend(chunk.get("token_ids", []))
            finished = chunk["choices"][0]["finish_reason"] is not None
            chunks += 1
    seconds = time.perf_counter() - started
    if not done or not finished or len(ids) != length:
        raise ValueError("missing_sse_tokens_or_done")
    progress("sse", mode=mode, prompt=name, seconds=round(seconds, 3))
    return {"ids": ids, "seconds": seconds, "chunks": chunks, "done": done}


def summarize(runs, exchanges, polls, draft, hardware, length, rtt):
    total = len(PROMPTS) * length
    per_prompt, samples, differences = [], [], []
    for name, prompt in PROMPTS.items():
        tokens = {mode: results[name]["ids"] for mode, results in runs.items()}
        for mode in (WAN, SPLIT):
            different = [i for i, (a, b) in enumerate(zip(tokens[LOCAL], tokens[mode], strict=True))
                         if a != b]
            if different:
                differences.append({"mode": mode, "prompt": name, "positions": different})
        split = [item for item in exchanges if item["sequence"] == SPLIT + ":" + name]
        proposed = sum(item["proposed"] for item in split)
        accepted = sum(item["accepted"] for item in split)
        if not proposed or not 0 <= accepted <= proposed:
            raise RuntimeError("invalid_acceptance_counts")
        per_prompt.append({"name": name, "prompt": prompt, "ids": tokens, "round_trips": len(split),
                           "proposed_tokens": proposed, "accepted_tokens": accepted,
                           "acceptance_rate": accepted / proposed,
                           "seconds": {mode: results[name]["seconds"] for mode, results in runs.items()}})
        if len(samples) < 2:
            samples.append({"prompt": prompt, **{
                mode: draft.tokenizer.decode(ids, skip_special_tokens=True)
                for mode, ids in tokens.items()}})
    proposed = sum(x["proposed_tokens"] for x in per_prompt)
    accepted = sum(x["accepted_tokens"] for x in per_prompt)
    split = [item for item in exchanges if item["sequence"].startswith(SPLIT + ":")]
    sizes = [item["result_bytes"] for item in split]
    trips = len(exchanges) - len(split)
    if trips != total or max(sizes) >= 2048:
        raise RuntimeError("unexpected_wire_measurements")
    throughput = {}
    for mode, results in runs.items():
        seconds = sum(x["seconds"] for x in results.values())
        throughput[mode] = {"seconds": seconds, "tokens": total, "tokens_per_second": total / seconds}
    for metrics in throughput.values():
        metrics["speedup_vs_target_only_wan"] = throughput[WAN]["seconds"] / metrics["seconds"]
    matching = {mode: total - sum(len(x["positions"]) for x in differences if x["mode"] == mode)
                for mode in (WAN, SPLIT)}
    matched = matching[SPLIT]
    sequence = [x for mode in (WAN, SPLIT) for x in runs[mode].values()]
    average = sum(sizes) / len(sizes)
    width = hardware["target"]["logit_width"]
    return {
        "schema": "crowdtensor_route_a_speculative_v2",
        "completed": True, "dry_run": draft.device.type == "cpu",
        "limits": {"artificial_rtt_ms": rtt, "max_tokens": length, "ignore_eos": True,
                   "prompt_count": len(PROMPTS), "use_cache": True, "temperature": 0},
        "hardware": hardware,
        "equivalence": {"matched_tokens": matched, "total_tokens": total,
                        "strict_match_rate": matched / total, "wan_vs_local": matching[WAN],
                        "all_equal": not differences, "differences": differences},
        "speculative_stats": {"k": K, "proposed_tokens": proposed, "accepted_tokens": accepted,
                              "acceptance_rate": accepted / proposed, "per_prompt": per_prompt},
        "wan_metrics": {"target_only_round_trips": trips, "speculative_round_trips": len(split),
                        "claim_polls_including_idle": polls,
                        "average_verify_response_bytes": average, "max_verify_response_bytes": max(sizes),
                        "verify_response_bytes": sizes, "fp32_k_plus_one_bytes": (K + 1) * width * 4,
                        "fp32_matrix_to_mean_result_ratio": (K + 1) * width * 4 / average,
                        "split_claim_bytes_total": sum(x["claim_bytes"] for x in split),
                        "split_result_bytes_total": sum(sizes),
                        "split_ack_bytes_total": sum(x["ack_bytes"] for x in split),
                        "scope": "One RTT per logical verify, not per HTTP poll. Result bytes exclude headers, prefix requests and ACKs."},
        "throughput": throughput,
        "openai_sse_check": {"done": all(x["done"] for x in sequence),
                             "requests": len(sequence), "chunks": sum(x["chunks"] for x in sequence)},
        "sample_outputs": samples,
    }


def receive(messages, worker_process, expected, timeout):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        try:
            event, data = messages.get(timeout=1)
        except queue.Empty:
            if not worker_process.is_alive():
                raise RuntimeError("target_worker_exited")
            continue
        if event != expected:
            raise RuntimeError(f"target_worker_failure:{data}")
        return data
    raise TimeoutError("target_worker_timeout")


def measure(cpu, root, port, full_cpu=False):
    torch.set_num_threads(1)
    if cpu:
        length, rtt = (64, 150) if full_cpu else (8, 1)
        draft = tiny("draft")
    else:
        if torch.cuda.device_count() != 2:
            raise RuntimeError("requires_two_gpus")
        torch.cuda.set_device(0)
        torch.cuda.reset_peak_memory_stats(0)
        length, rtt = 64, 150
        draft = load_model(DRAFT, "cuda:0", "none")
    separate_process = full_cpu or not cpu
    if separate_process:
        ctx = multiprocessing.get_context("spawn")
        messages, stop, launch = ctx.Queue(), ctx.Event(), ctx.Process
    else:
        messages, stop, launch = queue.Queue(), threading.Event(), threading.Thread
    draft_info = describe(draft, None if cpu else DRAFT[1], "none")
    HfCausalInferenceAdapter().greedy_decoder(draft).propose([2, 3], K)
    token = secrets.token_urlsafe(32)
    with host(root / "host", token, draft, port) as (server, url):
        process = launch(target=worker, args=(url, token, cpu, root / "bnb", rtt, length, messages, stop),
                         daemon=True)
        process.start()
        try:
            info, local = receive(messages, process, "ready", 900)
            if (info["vocabulary_sha256"] != draft_info["vocabulary_sha256"] or
                    any(encode(draft, name) != local[name]["prefix"] for name in PROMPTS)):
                raise ValueError("tokenizer_or_template_mismatch")
            runs = {LOCAL: local, WAN: {}, SPLIT: {}}
            with httpx.Client(base_url=url, timeout=35, trust_env=False) as client:
                for mode in (WAN, SPLIT):
                    server.task_config.update(speculative_k=K if mode == SPLIT else 0,
                                              split_lockstep=mode == WAN)
                    for name in PROMPTS:
                        runs[mode][name] = stream(client, info["model"], name, mode, length)
            stop.set()
            exchanges, polls, target_memory = receive(messages, process, "done", 10)
            if len(exchanges) != server.inference_metrics["wan_round_trips"]:
                raise RuntimeError("verify_count_mismatch")
        finally:
            stop.set()
            process.join(5)
            if separate_process:
                if process.is_alive():
                    process.terminate()
                    process.join(3)
                messages.close()
    hardware = {"draft": draft_info, "target": info, "torch_version": str(torch.__version__),
                "transformers": importlib.metadata.version("transformers"),
                "gpu_devices": [memory(draft), target_memory] if not cpu else [],
                "topology": ("loopback HTTP; separate processes" if separate_process
                             else "loopback HTTP; CPU threads")}
    return summarize(runs, exchanges, polls, draft, hardware, length, rtt)


def main():
    parser = argparse.ArgumentParser()
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--dry-run-tiny-cpu", action="store_true")
    mode.add_argument("--full-tiny-cpu", action="store_true",
                      help="Rehearse the complete two-process 320-token protocol on tiny CPU models.")
    parser.add_argument("--output", type=Path, default=Path("route_a_speculative_report.json"))
    parser.add_argument("--port", type=int, default=0)
    args = parser.parse_args()
    cpu = args.dry_run_tiny_cpu or args.full_tiny_cpu
    with tempfile.TemporaryDirectory(prefix="ct-bench-") as folder:
        report = measure(cpu, Path(folder), args.port, args.full_tiny_cpu)
    fields = ("hardware", "equivalence", "speculative_stats", "wan_metrics", "throughput",
              "openai_sse_check", "sample_outputs")
    if not all(report.get(field) for field in fields) or not report["openai_sse_check"]["done"]:
        raise ValueError("incomplete_report")
    report["runner_sha256"] = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.output.with_suffix(".tmp")
    temporary.write_text(json.dumps(report, allow_nan=False, indent=2), encoding="utf-8")
    os.replace(temporary, args.output)
    progress("complete", fields=list(fields), equal=report["equivalence"]["all_equal"])
    if cpu and not report["equivalence"]["all_equal"]:
        raise RuntimeError("cpu_greedy_mismatch")


if __name__ == "__main__":
    main()
