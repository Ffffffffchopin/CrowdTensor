"""Gate 5B: exact speculative decoding and compact WAN verification."""
from __future__ import annotations

import json
import math
import os
import pathlib
import random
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
