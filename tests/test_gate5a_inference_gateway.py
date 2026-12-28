"""Gate 5A: OpenAI gateway, upstream proxy, HF generation and failover."""
from __future__ import annotations

import asyncio
import json
import os
import pathlib
import socket
import subprocess
import sys
import threading
import time
from datetime import timedelta
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import httpx
import torch
from fastapi.testclient import TestClient

from crowdtensor.backends.hf_infer import HfCausalInferenceAdapter
from crowdtensor.backends.openai_engine import OpenAIProxyInferenceAdapter
from crowdtensor.core.contracts import ComputeIsland, InferenceRequest, InferenceResult, ModelSpec, TokenChunk
from crowdtensor.core.inference import InferenceScheduler
from crowdtensor.transport.http_server import HttpTransportServer

from test_gate4_hf_peft_diloco import _env, _make_fixture


ROOT = pathlib.Path(__file__).parents[1]
PYTHON = sys.executable


def _free_port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def _start_host(work: pathlib.Path, task: pathlib.Path, port: int):
    process = subprocess.Popen(
        [PYTHON, "-m", "crowdtensor.cli", "host", "--config", str(task), "--port", str(port),
         "--work-dir", str(work), "--max-rounds", "0"],
        cwd=ROOT, env=_env(), stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
    )
    deadline = time.time() + 20
    while time.time() < deadline:
        line = process.stdout.readline() if process.stdout else ""
        if line.startswith("crowdtensor join "):
            token = line.strip().split(" ", 2)[2]
            return process, token
        if process.poll() is not None:
            break
    process.kill()
    raise AssertionError("inference host did not publish invite")


def _register(client: httpx.Client, token: str, name: str) -> str:
    response = client.post(
        "/v1/nodes/register", json={"island_id": name, "runtime": "cpu"},
        headers={"Authorization": f"Bearer {token}"},
    )
    response.raise_for_status()
    return response.json()["session_id"]


def test_hf_host_worker_openai_nonstream_and_sse(tmp_path: pathlib.Path):
    model_dir, _, fixture_task = _make_fixture(tmp_path)
    task = tmp_path / "infer.json"
    config = json.loads(fixture_task.read_text())
    config.update({"mode": "infer", "inference_backend": "hf_infer"})
    task.write_text(json.dumps(config))
    port = _free_port()
    host_dir = tmp_path / "host"
    host, token = _start_host(host_dir, task, port)
    worker = subprocess.Popen(
        [PYTHON, "-m", "crowdtensor.cli", "join", token, "--work-dir", str(tmp_path / "worker"),
         "--max-units", "2"], cwd=ROOT, env=_env(), stdout=subprocess.PIPE,
        stderr=subprocess.PIPE, text=True,
    )
    try:
        client = httpx.Client(base_url=f"http://127.0.0.1:{port}", timeout=60)
        deadline = time.time() + 20
        while time.time() < deadline:
            try:
                models = client.get("/v1/models")
                if models.status_code == 200:
                    break
            except httpx.HTTPError:
                pass
            time.sleep(0.05)
        payload = {"model": str(model_dir), "messages": [{"role": "user", "content": "hello"}],
                   "max_tokens": 3, "temperature": 0.0, "stream": False}
        response = client.post("/v1/chat/completions", json=payload)
        assert response.status_code == 200, response.text
        body = response.json()
        assert body["object"] == "chat.completion"
        assert body["choices"][0]["message"]["content"] is not None

        payload["stream"] = True
        stream = client.post("/v1/chat/completions", json=payload)
        assert stream.status_code == 200, stream.text
        lines = [line for line in stream.text.splitlines() if line.startswith("data:")]
        assert lines[-1] == "data: [DONE]"
        chunks = [json.loads(line[5:].strip()) for line in lines[:-1]]
        assert len(chunks) >= 2
        assert all(item["object"] == "chat.completion.chunk" for item in chunks)
        assert worker.wait(timeout=60) == 0
        print({"models": models.json(), "nonstream": body["choices"][0]["message"],
               "sse_chunks": len(chunks), "worker_exit": worker.returncode})
    finally:
        client.close()
        if worker.poll() is None:
            worker.kill()
            worker.wait()
        if host.poll() is None:
            host.kill()
            host.wait()


class _MockOpenAIHandler(BaseHTTPRequestHandler):
    def do_POST(self):
        length = int(self.headers.get("content-length", "0"))
        json.loads(self.rfile.read(length))
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Cache-Control", "no-cache")
        self.end_headers()
        for index, text in enumerate(("mock", " response")):
            body = {"id": "mock", "object": "chat.completion.chunk", "choices": [
                {"index": 0, "delta": {"content": text}, "finish_reason": None}]}
            self.wfile.write(("data: " + json.dumps(body) + "\n\n").encode())
            self.wfile.flush()
        self.wfile.write(b"data: [DONE]\n\n")
        self.wfile.flush()

    def log_message(self, *_args):
        return


def test_openai_proxy_real_sse_and_hf_draft_verify(tmp_path: pathlib.Path):
    server = ThreadingHTTPServer(("127.0.0.1", 0), _MockOpenAIHandler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        proxy = OpenAIProxyInferenceAdapter()
        run = proxy.prepare(ModelSpec("mock", "", metadata={
            "engine_url": f"http://127.0.0.1:{server.server_port}", "engine_model": "mock"}),
            ComputeIsland("proxy", "cpu", {}))
        request = InferenceRequest("proxy-request", "mock", ({"role": "user", "content": "hello"},), 2, 0.0, True)
        chunks = asyncio.run(_collect(proxy.stream_generate(run, request)))
        assert "".join(item.text or "" for item in chunks) == "mock response"

        model_dir, _, _ = _make_fixture(tmp_path)
        hf = HfCausalInferenceAdapter()
        hf_run = hf.prepare(ModelSpec(str(model_dir), "", metadata={"tokenizer_path": str(model_dir)}),
                            ComputeIsland("hf", "cpu", {}))
        proposal = hf.propose_draft(hf_run, [1, 4], 2)
        verification = hf.verify_draft(hf_run, [1, 4], list(proposal.token_ids))
        assert len(proposal.token_ids) == 2
        assert len(proposal.probabilities) == 2
        assert len(verification.probabilities) == 3
        assert all(abs(sum(row) - 1.0) < 1e-5 for row in verification.probabilities)
        assert 0 <= verification.accepted_tokens <= 2
        print({"proxy_chunks": len(chunks), "draft_tokens": len(proposal.token_ids),
               "verify_rows": len(verification.probabilities),
               "accepted_tokens": verification.accepted_tokens})
    finally:
        server.shutdown()
        thread.join(timeout=5)


async def _collect(stream):
    return [chunk async for chunk in stream]


def test_http_inference_failover_from_dead_worker(tmp_path: pathlib.Path):
    server = HttpTransportServer(tmp_path / "store", "secret", None, lease_seconds=1)
    server.task_config = {"mode": "infer", "model": {"id": "mock"}, "inference_timeout": 5}
    client = TestClient(server.app)
    headers = {"Authorization": "Bearer secret"}
    sessions = [client.post("/v1/nodes/register", json={"island_id": name, "runtime": "cpu"},
                            headers=headers).json()["session_id"] for name in ("dead-a", "healthy-b")]
    request_id = "failover-request"
    response_holder = {}

    def call_client():
        response_holder["response"] = client.post(
            "/v1/chat/completions", json={"request_id": request_id, "model": "mock", "messages":[
                {"role":"user", "content":"failover"}], "stream": False, "max_tokens": 2},
            headers=headers)

    request_thread = threading.Thread(target=call_client)
    request_thread.start()
    deadline = time.time() + 2
    while request_id not in server.inference.tasks and time.time() < deadline:
        time.sleep(0.01)
    claimed = client.post(f"/v1/sessions/{sessions[0]}/claim_infer", headers=headers).json()["task"]
    assert claimed["request_id"] == request_id
    time.sleep(1.1)
    reassigned = client.post(f"/v1/sessions/{sessions[1]}/claim_infer", headers=headers).json()["task"]
    assert reassigned["request_id"] == request_id
    client.post(f"/v1/sessions/{sessions[1]}/infer_chunk", json={"request_id":request_id,
        "index":0,"token_ids":[],"text":"recovered"}, headers=headers).raise_for_status()
    client.post(f"/v1/sessions/{sessions[1]}/infer_complete", json={"request_id":request_id},
                headers=headers).raise_for_status()
    request_thread.join(timeout=5)
    assert not request_thread.is_alive()
    assert response_holder["response"].status_code == 200, response_holder["response"].text
    assert response_holder["response"].json()["choices"][0]["message"]["content"] == "recovered"
    result = server.inference.get_result(request_id)
    assert result is not None and result.chunks[0].text == "recovered"
    assert reassigned["attempt"] == 1
    print({"dead_worker": "dead-a", "replacement": "healthy-b", "attempt": reassigned["attempt"]})
