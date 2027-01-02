from __future__ import annotations

import json
import os
import pathlib
import subprocess
import sys


ROOT = pathlib.Path(__file__).parents[1]


def test_speculative_benchmark_dry_run_has_complete_schema(tmp_path):
    output = tmp_path / "speculative.json"
    env = os.environ.copy()
    env.update({"PYTHONPATH": str(ROOT), "CUDA_VISIBLE_DEVICES": ""})
    result = subprocess.run(
        [sys.executable, "scripts/run_route_a_speculative_benchmark.py",
         "--dry-run-tiny-cpu", "--output", str(output)],
        cwd=ROOT, env=env, capture_output=True, text=True, check=True)
    report = json.loads(output.read_text())
    assert report["schema"] == "crowdtensor_route_a_speculative_v2"
    assert report["completed"] and report["dry_run"]
    limits = report["limits"]
    assert limits["use_cache"] and limits["ignore_eos"]
    assert 0 < limits["artificial_rtt_ms"] < 150
    n = limits["max_tokens"] * limits["prompt_count"]
    assert report["hardware"]["gpu_devices"] == []
    assert report["equivalence"]["matched_tokens"] == report["equivalence"]["wan_vs_local"] == n
    assert report["equivalence"]["all_equal"]
    assert report["openai_sse_check"]["done"]
    assert report["openai_sse_check"]["requests"] == 10
    assert report["openai_sse_check"]["chunks"] == 2 * (n + 5)
    stats = report["speculative_stats"]
    assert 0 < stats["accepted_tokens"] < stats["proposed_tokens"]
    assert len(stats["per_prompt"]) == len(set(x["name"] for x in stats["per_prompt"])) == 5
    for row in stats["per_prompt"]:
        ids = list(row["ids"].values())
        assert ids[0] == ids[1] == ids[2] and len(ids[0]) == limits["max_tokens"]
    wan = report["wan_metrics"]
    assert wan["target_only_round_trips"] == n
    assert 0 < wan["speculative_round_trips"] == len(wan["verify_response_bytes"]) < n
    assert sum(wan["verify_response_bytes"]) == wan["split_result_bytes_total"]
    assert 0 < wan["max_verify_response_bytes"] < 2048
    throughput = report["throughput"]
    for mode, measurement in throughput.items():
        assert measurement["seconds"] == sum(x["seconds"][mode] for x in stats["per_prompt"])
        assert measurement["tokens_per_second"] == n / measurement["seconds"]
        assert measurement["speedup_vs_target_only_wan"] == (
            throughput["target_only_150ms_wan"]["seconds"] / measurement["seconds"])
    assert throughput["target_only_150ms_wan"]["seconds"] >= n * limits["artificial_rtt_ms"] / 1000
    assert len(report["sample_outputs"]) == 2
    assert "fields" in result.stdout


def test_kv_cache_rolls_back_only_the_rejected_suffix():
    from scripts.run_route_a_speculative_benchmark import tiny
    from crowdtensor.backends.hf_infer import CachedGreedyDecoder
    run = tiny("target")
    decoder = CachedGreedyDecoder(run)
    calls = []
    handle = run.model.register_forward_pre_hook(
        lambda model, args, kwargs: calls.append((kwargs["input_ids"].shape[1], kwargs["use_cache"])),
        with_kwargs=True)
    prefix = [2, 3, 4]
    correct = decoder.propose(prefix, 3)
    assert calls == [(3, True), (1, True), (1, True)]
    decoder = CachedGreedyDecoder(run)
    draft = [correct[0], (correct[1] + 1) % 32, 7]
    verified = decoder.verify(prefix, draft)
    assert verified.rejected_at == 1
    assert list(verified.accepted_token_ids) == correct[:2]
    assert calls[3:] == [(6, True)]
    assert decoder.propose(prefix + correct[:2], 1) == correct[2:]
    assert calls[4:] == [(1, True)]
    handle.remove()


def test_7b_cannot_be_loaded_unquantized():
    import pytest
    from scripts.run_route_a_speculative_benchmark import TARGET, load_model
    with pytest.raises(ValueError, match="7b_requires_nf4"):
        load_model(TARGET, "cuda:1", "none")
