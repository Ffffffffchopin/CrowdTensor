"""Keep the public examples synchronized with the actual v0.1 CLI."""
from __future__ import annotations

import os
import pathlib
import socket
import subprocess
import sys
import time

from crowdtensor.runtime.config import load_task

ROOT = pathlib.Path(__file__).parents[1]
PYTHON = sys.executable


def _env() -> dict[str, str]:
    env = os.environ.copy()
    env.update({"PYTHONPATH": str(ROOT), "CUDA_VISIBLE_DEVICES": "",
                "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1",
                "TOKENIZERS_PARALLELISM": "false"})
    return env


def _free_port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def test_all_public_examples_parse():
    paths = sorted((ROOT / "examples").glob("*.yaml"))
    assert {path.name for path in paths} == {
        "train_tiny_cpu.yaml", "train_hf_lora.yaml",
        "serve_openai_proxy.yaml", "serve_hf_speculative.yaml",
    }
    for path in paths:
        task = load_task(path)
        assert task["mode"] in {"train", "infer"}
        assert isinstance(task["model"], dict) and task["model"]["id"]
        if task["mode"] == "train":
            assert task["backend"] in {"torch_tiny", "hf_peft"}
        else:
            assert task["inference_backend"] in {"hf_infer", "openai_engine"}


def test_tiny_example_runs_one_real_cli_round(tmp_path: pathlib.Path):
    port = _free_port()
    host_dir = tmp_path / "host"
    host = subprocess.Popen(
        [PYTHON, "-m", "crowdtensor.cli", "host", "--config",
         str(ROOT / "examples/train_tiny_cpu.yaml"), "--work-dir", str(host_dir),
         "--port", str(port), "--max-rounds", "1", "--expected-workers", "1"],
        cwd=ROOT, env=_env(), stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
        text=True,
    )
    token = None
    deadline = time.time() + 20
    while time.time() < deadline:
        line = host.stdout.readline() if host.stdout else ""
        if line.startswith("crowdtensor join "):
            token = line.strip().split(" ", 2)[2]
            break
        if host.poll() is not None:
            break
    assert token, "host did not publish an invite"
    worker = subprocess.run(
        [PYTHON, "-m", "crowdtensor.cli", "join", token, "--work-dir",
         str(tmp_path / "worker"), "--max-units", "1"],
        cwd=ROOT, env=_env(), capture_output=True, text=True, timeout=60,
    )
    assert worker.returncode == 0, worker.stdout + worker.stderr
    assert host.wait(timeout=60) == 0
    assert (host_dir / "artifacts" / "checkpoint_1.ctpack").exists()
