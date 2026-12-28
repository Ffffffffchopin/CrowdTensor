"""Gate 1: real CLI host/join processes, restart, and CPU loss readback."""
from __future__ import annotations

import os
import pathlib
import re
import subprocess
import sys
import time
import json

import torch

from crowdtensor.aggregation import CTPackReader
from crowdtensor.backends.torch_tiny import TinyMLP


ROOT = pathlib.Path(__file__).parents[1]
PYTHON = sys.executable


def _env() -> dict[str, str]:
    env = os.environ.copy()
    env.update({"PYTHONPATH": str(ROOT), "CUDA_VISIBLE_DEVICES": "", "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1"})
    return env


def _host(work: pathlib.Path, port: int, max_rounds: int, *, resume: bool = False) -> tuple[subprocess.Popen[str], str]:
    cmd = [PYTHON, "-m", "crowdtensor.cli", "host", "--port", str(port), "--work-dir", str(work), "--max-rounds", str(max_rounds), "--expected-workers", "2"]
    if resume:
        cmd.append("--resume")
    proc = subprocess.Popen(cmd, cwd=ROOT, env=_env(), stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    deadline = time.time() + 10
    lines: list[str] = []
    while time.time() < deadline:
        line = proc.stdout.readline() if proc.stdout else ""
        if line:
            lines.append(line)
            match = re.search(r"^crowdtensor join (\S+)", line.strip())
            if match:
                return proc, match.group(1)
        elif proc.poll() is not None:
            break
        time.sleep(0.01)
    proc.kill()
    raise AssertionError("host did not publish invite: " + "".join(lines))


def _workers(token: str, work: pathlib.Path, units: int) -> None:
    procs = []
    for i in range(2):
        p = work / f"worker-{i}-{time.time_ns()}"
        p.mkdir()
        procs.append(subprocess.Popen([PYTHON, "-m", "crowdtensor.cli", "join", token, "--work-dir", str(p), "--max-units", str(units)], cwd=ROOT, env=_env(), stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True))
    for proc in procs:
        assert proc.wait(timeout=60) == 0, proc.stdout.read() if proc.stdout else ""


def _single_machine_baseline(rounds: int = 10) -> tuple[float, float]:
    torch.manual_seed(20261228)
    model = TinyMLP()
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.01)
    generator = torch.Generator().manual_seed(0)
    x = torch.randn(64, 8, generator=generator)
    y = (x[:, 0:1] ** 2 - x[:, 1:2] + 0.25 * x[:, 2:3]).float()
    with torch.no_grad():
        initial = float(torch.nn.functional.mse_loss(model(x), y))
    for _ in range(rounds):
        optimizer.zero_grad(set_to_none=True)
        loss = torch.nn.functional.mse_loss(model(x), y)
        loss.backward()
        optimizer.step()
    with torch.no_grad():
        return initial, float(torch.nn.functional.mse_loss(model(x), y))


def _loss(path: pathlib.Path) -> float:
    model = TinyMLP()
    reader = CTPackReader(path)
    model.load_state_dict({key: torch.from_numpy(reader.read_tensor(key)) for key in reader.list_keys()})
    generator = torch.Generator().manual_seed(0)
    x = torch.randn(256, 8, generator=generator)
    y = (x[:, 0:1] ** 2 - x[:, 1:2] + 0.25 * x[:, 2:3]).float()
    with torch.no_grad():
        return float(torch.nn.functional.mse_loss(model(x), y))


def test_gate1_cli_restart_and_loss(tmp_path: pathlib.Path) -> None:
    first, token = _host(tmp_path, 18776, 2)
    _workers(token, tmp_path, 2)
    assert first.wait(timeout=30) == 0
    assert (tmp_path / "artifacts/checkpoint_2.ctpack").exists()

    second, token = _host(tmp_path, 18777, 5, resume=True)
    _workers(token, tmp_path, 3)
    assert second.wait(timeout=30) == 0

    checkpoints = [tmp_path / "base.ctpack"] + [tmp_path / "artifacts" / f"checkpoint_{i}.ctpack" for i in range(1, 6)]
    losses = [_loss(path) for path in checkpoints]
    assert len(losses) == 6
    # The tiny non-linear fixture is intentionally short; the gate checks a
    # material decrease over the five-round distributed run, not monotonicity.
    assert min(losses[1:]) < losses[0] * 0.9
    baseline_initial, baseline_final = _single_machine_baseline(10)
    assert baseline_final < baseline_initial
    assert all((tmp_path / "artifacts" / f"outer_state_{i}.ctpack").exists() for i in range(1, 6))
    state = json.loads((tmp_path / "artifacts/session_state.json").read_text())
    assert state["current_step"] == 5 and state["lineage_length"] == 6
    assert len(state["server_receipts"]) == 10
    spans = [(step, start, end) for _, step, start, end in state["claimed_slices"]]
    for step in range(5):
        current = [(start, end) for recorded_step, start, end in spans if recorded_step == step]
        assert len(current) == 2 and current[0][1] <= current[1][0]
