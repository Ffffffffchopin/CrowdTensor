"""Gate 5B: exact speculative decoding and compact WAN verification."""
from __future__ import annotations

import json
import asyncio
import math
import os
import pathlib
import random
import shutil
import subprocess
import sys
import threading
import time

from fastapi.testclient import TestClient

from crowdtensor.core.contracts import ComputeIsland, InferenceRequest, ModelSpec
from crowdtensor.core.inference import InferenceScheduler
from crowdtensor.inference.speculative import (encode_compact_response, greedy_verify,
                                               leviathan_verify, speculative_greedy_decode,
                                               vocab_compatible)
from crowdtensor.transport.http_server import HttpTransportServer


def test_greedy_speculative_is_token_exact_and_compact():
    draft = [4, 5, 6, 7]
    target = [4, 5, 9, 10]
    result = greedy_verify(draft, target, 11)
    assert result.token_ids == (4, 5, 9)
    assert result.accepted_count == 2
    assert result.rejected_at == 2
    accepted = greedy_verify([4, 5], [4, 5], 8)
    assert accepted.token_ids == (4, 5, 8)
    wire = encode_compact_response(accepted)
    assert len(wire) < 256
    assert b"prob" not in wire


def test_leviathan_rejection_sampling_matches_target_distribution():
    # q is deliberately different from p. Exact residual sampling must still
    # return p for a one-token speculative round.
    p = [[0.1, 0.2, 0.7], [0.25, 0.25, 0.5]]
    q = [[0.7, 0.2, 0.1]]
    counts = [0, 0, 0]
    for seed in range(30000):
        draft_rng = random.Random(seed)
        threshold = draft_rng.random()
        draft_token = 0 if threshold < q[0][0] else 1 if threshold < q[0][0] + q[0][1] else 2
        output = leviathan_verify([draft_token], q, p, seed=seed + 100000)
        counts[output.token_ids[0]] += 1
    observed = [value / 30000 for value in counts]
    assert sum(abs(left - right) for left, right in zip(observed, p[0])) < 0.03
    assert all(len(leviathan_verify([0], q, p, seed=seed).token_ids) in (1, 2) for seed in range(100))


def test_real_http_compact_verify_has_150ms_rtt_and_o_k_response(tmp_path: pathlib.Path):
    server = HttpTransportServer(tmp_path / "store", "secret", None, lease_seconds=5)
    server.task_config = {"mode": "infer", "inference_timeout": 2}
    client = TestClient(server.app)
    auth = {"Authorization": "Bearer secret"}
    session = client.post("/v1/nodes/register", json={"island_id":"target","runtime":"cpu"},
                          headers=auth).json()["session_id"]
    request_id = "verify-http"
    result_holder = {}
    def target_worker():
        # Simulate the real WAN RTT on the worker side, not by sleeping around
        # an offline algorithm.
        task = None
        deadline = time.time() + 2
        while task is None and time.time() < deadline:
            task = client.post(f"/v1/sessions/{session}/claim_infer", headers=auth).json().get("task")
            if task is None:
                time.sleep(0.01)
        assert task is not None
        time.sleep(0.15)
        client.post(f"/v1/sessions/{session}/verify_draft", json={
            "request_id": task["request_id"], "accepted_token_ids": [3, 4, 8, 9],
            "accepted_count": 4, "bonus_token_id": 10, "rejected_at": None}, headers=auth).raise_for_status()
    thread = threading.Thread(target=target_worker)
    def external_verify():
        result_holder["response"] = client.post("/v1/speculative/verify", json={
            "request_id":request_id, "model":"tiny", "prefix_ids":[1,2],
            "draft_token_ids":[3,4,8,9], "draft_vocab_size":32, "target_vocab_size":32,
            "temperature":0.0}, headers=auth)
    external = threading.Thread(target=external_verify)
    started = time.perf_counter(); thread.start(); external.start()
    external.join(timeout=2)
    thread.join(timeout=2)
    elapsed = time.perf_counter() - started
    assert not external.is_alive() and result_holder["response"].status_code == 200
    body = result_holder["response"].json()
    encoded = json.dumps(body, separators=(",", ":")).encode()
    assert elapsed >= 0.15
    assert len(encoded) < 2048
    assert len(encoded) < 2048
    assert "probabilities" not in body
    assert body["accepted_count"] == 4
    status = client.get("/v1/project/status", headers=auth).json()
    assert status["inference"]["wan_round_trips"] == 1
    print({"rtt_seconds": round(elapsed, 3), "accepted_tokens": body["accepted_count"],
           "response_bytes": len(encoded), "round_trips": 1})


def test_hf_compact_target_verification_and_vocab_guard(tmp_path: pathlib.Path):
    from crowdtensor.backends.hf_infer import HfCausalInferenceAdapter
    from test_gate4_hf_peft_diloco import _make_fixture

    model_dir, _, _ = _make_fixture(tmp_path)
    adapter = HfCausalInferenceAdapter()
    run = adapter.prepare(ModelSpec(str(model_dir), "", metadata={"tokenizer_path":str(model_dir)}),
                          ComputeIsland("target", "cpu", {}))
    result = adapter.verify_draft_compact(run, [1, 4], [5, 6, 7], temperature=0.0)
    assert result.accepted_count <= 3
    assert len(result.accepted_token_ids) <= 4
    assert result.bonus_token_id is None or isinstance(result.bonus_token_id, int)
    assert len(encode_compact_response(result)) < 256

    # Exact random mode refuses the unsafe scalar-only request instead of
    # returning a biased correction distribution.
    try:
        adapter.verify_draft_compact(run, [1, 4], [5], temperature=0.7)
    except ValueError as exc:
        assert "draft_distributions_required" in str(exc)
    else:
        raise AssertionError("random verification accepted incomplete draft distribution")


def test_heterogeneous_hf_draft_target_rejects_and_matches_target_argmax(tmp_path: pathlib.Path):
    """A real 1-layer draft and 2-layer target use only the compact response.

    The target-side argmax sequence is computed independently from the compact
    response, so this test covers both the rejection/correction path and the
    token-exact greedy contract rather than merely checking response shape.
    """
    import torch
    from transformers import GPT2Config, GPT2LMHeadModel
    from crowdtensor.backends.hf_infer import HfCausalInferenceAdapter
    from test_gate4_hf_peft_diloco import _make_fixture

    draft_root = tmp_path / "draft"
    draft_root.mkdir(parents=True)
    draft_dir, _, _ = _make_fixture(draft_root)
    target_dir = tmp_path / "target"
    target_dir.mkdir()
    config = GPT2Config(vocab_size=32, n_embd=16, n_layer=2, n_head=2,
                        n_positions=32, n_ctx=32, bos_token_id=1, eos_token_id=2,
                        pad_token_id=3)
    torch.manual_seed(20261229)
    GPT2LMHeadModel(config).save_pretrained(target_dir)
    for source in draft_dir.glob("tokenizer*"):
        shutil.copy2(source, target_dir / source.name)
    for source in draft_dir.glob("special_tokens_map.json"):
        shutil.copy2(source, target_dir / source.name)

    adapter = HfCausalInferenceAdapter()
    draft_run = adapter.prepare(ModelSpec(str(draft_dir), "", metadata={"tokenizer_path": str(draft_dir)}),
                                ComputeIsland("draft", "cpu", {}))
    target_run = adapter.prepare(ModelSpec(str(target_dir), "", metadata={"tokenizer_path": str(target_dir)}),
                                 ComputeIsland("target", "cpu", {}))
    prefix = [1, 4]
    proposal = adapter.propose_draft(draft_run, prefix, 4)
    draft_ids = list(proposal.token_ids)
    assert len(draft_ids) == 4 and draft_run.model.config.n_layer == 1
    assert target_run.model.config.n_layer == 2

    with torch.no_grad():
        sequence = torch.tensor([prefix + draft_ids], dtype=torch.long)
        rows = target_run.model(input_ids=sequence).logits[0][len(prefix)-1:len(prefix)+len(draft_ids)]
        first_target = int(torch.argmax(rows[0]).item())
    if draft_ids[0] == first_target:
        draft_ids[0] = (first_target + 1) % target_run.model.config.vocab_size

    response = adapter.verify_draft_compact(target_run, prefix, draft_ids, temperature=0.0)
    assert response.rejected_at is not None
    assert response.accepted_count < len(draft_ids)

    with torch.no_grad():
        sequence = torch.tensor([prefix + draft_ids], dtype=torch.long)
        rows = target_run.model(input_ids=sequence).logits[0][len(prefix)-1:len(prefix)+len(draft_ids)+1]
        target_ids = [int(torch.argmax(row).item()) for row in rows]
    expected = greedy_verify(draft_ids, target_ids[:-1], target_ids[-1]).compact()
    assert response == expected
    wire = encode_compact_response(response)
    assert len(wire) < 512 and b"probabilities" not in wire
    print({"draft_layers": 1, "target_layers": 2, "accepted_count": response.accepted_count,
           "rejected_at": response.rejected_at, "response_bytes": len(wire)})


def test_speculative_chat_sse_is_connected_to_host_worker(tmp_path: pathlib.Path):
    """Configured speculative chat uses the compact worker path and OpenAI SSE."""
    import httpx
    from test_gate4_hf_peft_diloco import _make_fixture
    from test_gate5a_inference_gateway import _free_port, _start_host, _env

    fixture_root = tmp_path / "fixture"
    fixture_root.mkdir(parents=True)
    model_dir, _, fixture = _make_fixture(fixture_root)
    config = json.loads(fixture.read_text())
    config.update({"mode": "infer", "inference_backend": "hf_infer", "speculative_k": 2,
                   "inference_timeout": 60, "model": {"id": str(model_dir), "revision": ""}})
    task = tmp_path / "speculative.json"
    task.write_text(json.dumps(config))
    host, token = _start_host(tmp_path / "host", task, _free_port())
    worker = subprocess.Popen([sys.executable, "-m", "crowdtensor.cli", "join", token,
                               "--work-dir", str(tmp_path / "worker"), "--max-units", "1"],
                              cwd=pathlib.Path(__file__).parents[1], env=_env(),
                              stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    try:
        from crowdtensor.runtime.invite import decode_invite
        invite = decode_invite(token)
        with httpx.Client(base_url=invite["url"], timeout=60) as client:
            response = client.post("/v1/chat/completions", json={
                "model": str(model_dir), "messages": [{"role": "user", "content": "hello"}],
                "max_tokens": 4, "temperature": 0.0, "stream": True})
            assert response.status_code == 200, response.text
            lines = [line for line in response.text.splitlines() if line.startswith("data:")]
            assert lines[-1] == "data: [DONE]"
            chunks = [json.loads(line[5:].strip()) for line in lines[:-1]]
            assert len(chunks) >= 2
            assert all(item["object"] == "chat.completion.chunk" for item in chunks)
            status = client.get("/v1/project/status", headers={"Authorization": f"Bearer {invite['token']}"})
            assert status.status_code == 200
            metrics = status.json()["inference"]
            assert metrics["wan_round_trips"] >= 1
            assert metrics["proposed_tokens"] >= metrics["accepted_tokens"] > 0
            print({"sse_chunks": len(chunks), "wan_round_trips": metrics["wan_round_trips"],
                   "proposed_tokens": metrics["proposed_tokens"],
                   "accepted_tokens": metrics["accepted_tokens"]})
        assert worker.wait(timeout=60) == 0
    finally:
        if worker.poll() is None:
            worker.kill(); worker.wait()
        if host.poll() is None:
            host.kill(); host.wait()


def test_split_edge_draft_remote_target_sse(tmp_path: pathlib.Path):
    """Host draft and an independent target Worker exchange compact HTTP verifies."""
    import httpx
    import torch
    from tokenizers import Tokenizer, models, pre_tokenizers
    from transformers import GPT2Config, GPT2LMHeadModel, PreTrainedTokenizerFast
    from crowdtensor.backends.hf_infer import HfCausalInferenceAdapter
    from test_gate4_hf_peft_diloco import _make_fixture
    from test_gate5a_inference_gateway import _free_port, _start_host, _env

    draft_root = tmp_path / "draft"
    draft_root.mkdir()
    draft_dir, _, fixture = _make_fixture(draft_root)
    target_dir = tmp_path / "target"
    target_dir.mkdir()
    config = GPT2Config(vocab_size=32, n_embd=16, n_layer=2, n_head=2,
                        n_positions=32, n_ctx=32, bos_token_id=1, eos_token_id=2,
                        pad_token_id=3)
    torch.manual_seed(20261230)
    GPT2LMHeadModel(config).save_pretrained(target_dir)
    vocab = {"<unk>": 0, "<bos>": 1, "<eos>": 2, "<pad>": 3, "hello": 4}
    vocab.update({f"tok{index}": index for index in range(5, 32)})
    tokenizer = Tokenizer(models.WordLevel(vocab, unk_token="<unk>"))
    tokenizer.pre_tokenizer = pre_tokenizers.Whitespace()
    PreTrainedTokenizerFast(tokenizer_object=tokenizer, bos_token="<bos>",
                            eos_token="<eos>", unk_token="<unk>", pad_token="<pad>").save_pretrained(target_dir)
    for source in target_dir.glob("tokenizer*"):
        shutil.copy2(source, draft_dir / source.name)
    for source in target_dir.glob("special_tokens_map.json"):
        shutil.copy2(source, draft_dir / source.name)

    task_config = json.loads(fixture.read_text())
    task_config.update({
        "mode": "infer", "inference_backend": "hf_infer", "speculative_k": 4,
        "target_latency_ms": 150, "inference_timeout": 60,
        "model": {"id": str(target_dir), "revision": ""},
        "draft_model": {"id": str(draft_dir), "revision": ""},
        "draft_tokenizer_path": str(draft_dir),
    })
    task = tmp_path / "split.json"
    task.write_text(json.dumps(task_config))
    host, token = _start_host(tmp_path / "host", task, _free_port())
    worker = subprocess.Popen([sys.executable, "-m", "crowdtensor.cli", "join", token,
                                   "--work-dir", str(tmp_path / "target-worker"), "--max-units", "4"],
                              cwd=pathlib.Path(__file__).parents[1], env=_env(),
                              stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    try:
        from crowdtensor.runtime.invite import decode_invite
        invite = decode_invite(token)
        request_body = {"model": str(target_dir), "messages": [{"role": "user", "content": "hello"}],
                        "max_tokens": 8, "temperature": 0.0, "stream": True}
        started = time.perf_counter()
        with httpx.Client(base_url=invite["url"], timeout=60) as client:
            response = client.post("/v1/chat/completions", json=request_body)
            elapsed = time.perf_counter() - started
            assert response.status_code == 200, response.text
            lines = [line for line in response.text.splitlines() if line.startswith("data:")]
            assert lines[-1] == "data: [DONE]"
            chunks = [json.loads(line[5:].strip()) for line in lines[:-1]]
            assert len(chunks) >= 2
            assert all(item["object"] == "chat.completion.chunk" for item in chunks)
            compact_text = "".join(item["choices"][0]["delta"].get("content", "") for item in chunks)
            status = client.get("/v1/project/status",
                                headers={"Authorization": f"Bearer {invite['token']}"}).json()
            metrics = status["inference"]
            assert metrics["wan_round_trips"] >= 1
            assert metrics["verify_response_bytes"] / metrics["wan_round_trips"] < 2048
            assert metrics["accepted_tokens"] < metrics["proposed_tokens"]

        target_adapter = HfCausalInferenceAdapter()
        target_run = target_adapter.prepare(ModelSpec(str(target_dir), "", metadata={"tokenizer_path": str(target_dir)}),
                                            ComputeIsland("baseline", "cpu", {}))
        baseline_request = InferenceRequest("baseline", str(target_dir),
            ({"role": "user", "content": "hello"},), 8, 0.0, True)
        async def collect_baseline():
            return [chunk async for chunk in target_adapter.stream_generate(target_run, baseline_request)]
        baseline_chunks = asyncio.run(collect_baseline())
        baseline_text = "".join(item.text or "" for item in baseline_chunks)
        assert compact_text == baseline_text
        worker_stdout, worker_stderr = worker.communicate(timeout=60)
        assert worker.returncode == 0, worker_stdout + worker_stderr
        print({"draft_layers": 1, "target_layers": 2, "accepted_rate":
               round(metrics["accepted_tokens"] / metrics["proposed_tokens"], 3),
               "wan_round_trips": metrics["wan_round_trips"],
               "verify_avg_bytes": round(metrics["verify_response_bytes"] / metrics["wan_round_trips"], 1),
               "elapsed_seconds": round(elapsed, 3), "baseline_tokens": len(baseline_chunks)})
    finally:
        if worker.poll() is None:
            worker.kill(); worker.wait()
        if host.poll() is None:
            host.kill(); host.wait()


def test_real_hf_target_worker_compact_verify_over_http(tmp_path: pathlib.Path):
    import subprocess
    from test_gate5a_inference_gateway import _free_port, _start_host, _env

    _, _, fixture = __import__("test_gate4_hf_peft_diloco", fromlist=["_make_fixture"])._make_fixture(tmp_path)
    config = json.loads(fixture.read_text())
    config.update({"mode":"infer", "inference_backend":"hf_infer", "inference_timeout":30})
    task = tmp_path / "target-task.json"
    task.write_text(json.dumps(config))
    host, token = _start_host(tmp_path / "host", task, _free_port())
    worker = subprocess.Popen([__import__('sys').executable, "-m", "crowdtensor.cli", "join", token,
                               "--work-dir", str(tmp_path / "worker"), "--max-units", "1"],
                              cwd=pathlib.Path(__file__).parents[1], env=_env(),
                              stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    try:
        from crowdtensor.runtime.invite import decode_invite
        invite = decode_invite(token)
        import httpx
        client = httpx.Client(base_url=invite["url"],
                              headers={"Authorization":f"Bearer {invite['token']}"}, timeout=30)
        request_body = {"request_id":"real-target-verify", "model":str(tmp_path / "model"),
                        "prefix_ids":[1,4], "draft_token_ids":[5,6,7],
                        "draft_vocab_size":32, "target_vocab_size":32, "temperature":0.0}
        response = None
        deadline = time.time() + 15
        while response is None and time.time() < deadline:
            try:
                candidate = client.post("/v1/speculative/verify", json=request_body)
                if candidate.status_code != 503:
                    response = candidate
            except httpx.ConnectError:
                time.sleep(0.05)
        assert response is not None
        assert response.status_code == 200, response.text
        body = response.json()
        assert body["request_id"] == "real-target-verify"
        assert len(body["accepted_token_ids"]) <= 4
        assert "probabilities" not in body
        assert worker.wait(timeout=60) == 0
        print({"real_target_worker": "hf_infer", "compact_fields": sorted(body),
               "accepted_count": body["accepted_count"]})
    finally:
        if worker.poll() is None:
            worker.kill(); worker.wait()
        if host.poll() is None:
            host.kill(); host.wait()


def test_target_only_fallback_when_speculative_worker_unavailable(tmp_path: pathlib.Path):
    server = HttpTransportServer(tmp_path / "store", "secret", None, lease_seconds=1)
    server.task_config = {"mode":"infer", "inference_timeout":0.05, "speculative_k":4,
                          "fallback_count":0}
    client = TestClient(server.app)
    response = client.post("/v1/speculative/verify", json={"model":"tiny", "draft_token_ids":[1],
        "draft_vocab_size":32,"target_vocab_size":31}, headers={"Authorization":"Bearer secret"})
    assert response.status_code == 200 and response.json() == {"fallback":True,"mode":"target_only","reason":"vocab_mismatch"}
    response = client.post("/v1/chat/completions", json={"model":"tiny", "messages":[
        {"role":"user", "content":"fallback"}], "stream":False, "max_tokens":1})
    # No Worker is available, so the API must return a controlled timeout rather
    # than a speculative protocol 500. A configured Target-only worker is what
    # supplies the normal successful fallback in production.
    assert response.status_code == 504
    assert response.json()["detail"] == "inference_timeout"


def test_150ms_baseline_vs_speculative_compact_round_trips():
    expected = tuple(range(16))
    def delayed_target(prefix, draft):
        time.sleep(0.15)
        start = len(prefix)
        accepted = tuple(expected[start:start + len(draft)])
        return type("Response", (), {"accepted_token_ids": accepted,
                                     "accepted_count": len(accepted),
                                     "bonus_token_id": None})()
    started = time.perf_counter()
    baseline = []
    prefix = []
    for token in expected:
        time.sleep(0.15)
        baseline.append(token)
        prefix.append(token)
    baseline_elapsed = time.perf_counter() - started
    started = time.perf_counter()
    result, stats = speculative_greedy_decode([], len(expected), 4,
                                              lambda prefix, k: expected[len(prefix):len(prefix) + k],
                                              delayed_target)
    speculative_elapsed = time.perf_counter() - started
    assert result == expected
    assert stats.wan_round_trips == 4
    assert stats.wan_round_trips <= 0.45 * len(expected)
    assert baseline_elapsed / speculative_elapsed >= 2.0
    assert vocab_compatible(32, 32, "tok", "tok")
    assert not vocab_compatible(32, 31)
    print({"baseline_round_trips":16, "baseline_seconds":round(baseline_elapsed,3),
           "speculative_round_trips":stats.wan_round_trips,
           "speculative_seconds":round(speculative_elapsed,3),
           "speedup":round(baseline_elapsed/speculative_elapsed,2),
           "tokens_per_round":4})
