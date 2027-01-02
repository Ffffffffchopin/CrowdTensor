"""Local no-model gate for the versioned Route A evidence schema."""
from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path


def test_route_a_complete_runner_dry_run_has_all_release_fields(tmp_path: Path):
    root = Path(__file__).parents[1]
    output = tmp_path / "dry-run"
    env = os.environ.copy()
    env.update({"PYTHONPATH": str(root), "CUDA_VISIBLE_DEVICES": ""})
    result = subprocess.run(
        [sys.executable, str(root / "scripts" / "run_route_a_05b_complete.py"),
         "--dry-run-tiny-cpu", "--output", str(output)],
        cwd=root, env=env, capture_output=True, text=True, timeout=10,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    report = json.loads((output / "route_a_complete_evidence.json").read_text())
    fields = {
        "hardware", "round_curves", "final_metrics", "compression",
        "independent_reload", "sample_generations", "exported_adapter",
    }
    assert fields <= report.keys()
    assert report["dry_run"] and report["schema_fixture_only"] and not report["completed"]
    assert report["max_new_tokens"] == 256
    assert all(len(report["round_curves"][name]) == 7 for name in (
        "centralized", "diloco_raw_fp32", "diloco_int8_blockwise"))
    assert all(report[name] for name in fields)
