"""Recompute the published Route A tables from the three small records, offline."""
import hashlib
import json
import math
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DOCS = ROOT / "docs" / "benchmarks"
TRAIN = "qwen05b_training_20261231"
INFER = "speculative_20270102"
AUDIT = "reload_audit_20270102"
SHA256 = {
    TRAIN: "c08a3c5c972f9b6edfeb4871fdf1aaada81e085402ebc876c973a41e7fa6165d",
    INFER: "36caee06409abac55d1fb2fc736e9e0d9c5170a36d4290ca8d0f4855e193a3b7",
    AUDIT: "e5bc19563336bafe45fe9a025a0ba5576b06c79e7f89259ccdb7b609a917065a",
}


class BenchmarkEvidence(unittest.TestCase):
    def record(self, name):
        data = (DOCS / f"route_a_{name}.json").read_bytes()
        self.assertLess(len(data), 100_000)
        self.assertEqual(hashlib.sha256(data).hexdigest(), SHA256[name])
        return json.loads(data)

    def table_row(self, *cells):
        line = "| " + " | ".join(map(str, cells)) + " |"
        self.assertIn(line, (DOCS / "README.md").read_text(encoding="utf-8").splitlines())

    def test_training(self):
        r = self.record(TRAIN)
        central, fp, quant = "centralized", "diloco_raw_fp32", "diloco_int8_blockwise"
        curves = [r["round_curves"][key] for key in (central, fp, quant)]
        for i, *points in zip(range(7), *curves, strict=True):
            for point in points:
                self.assertEqual(point["round"], i)
                self.assertAlmostEqual(math.exp(point["nll"]), point["ppl"])
            self.table_row(i, *(f'{p["nll"]:.6f}' for p in points))
        gaps = [abs(a["nll"] - b["nll"]) for a, b in zip(*curves[1:])]
        self.assertEqual((round(max(gaps), 7), round(gaps[-1], 7)), (0.0008381, 0.0000648))
        phases = r["phase_times_seconds"]
        self.assertEqual(round(phases["centralized_train_seconds"] / phases["int8_train_seconds"], 2), 1.58)
        self.assertEqual(sum(step["samples"] for step in r[central]["rounds"]), 768)
        for key, name, phase in (("base", "Base", None), (central, "Centralized", central),
                                 (fp, "FP32 DiLoCo", "raw_fp32"), (quant, "INT8 DiLoCo", "int8")):
            row = r["final_metrics"][key]
            self.assertAlmostEqual(math.exp(row["nll"]), row["ppl"])
            self.assertEqual(row["exact_total"], 128)
            self.assertEqual(row["exact_matches"] / 128, row["exact_match_rate"])
            seconds = f'{phases[phase + "_train_seconds"]:.2f}' if phase else "n/a"
            size = f'{r[key]["total_delta_bytes"]:,}' if key in (fp, quant) else "n/a"
            self.table_row(name, f'{row["nll"]:.6f}', f'{row["ppl"]:.4f}',
                           f'{row["exact_matches"]}/128', seconds, size)
        for key in (fp, quant):
            events = [event for step in r[key]["rounds"] for event in step["events"]]
            sizes = [e["delta_bytes"] for e in events]
            self.assertEqual({e["gpu"] for e in events}, {0, 1})
            self.assertEqual((len(events), sum(e["samples"] for e in events)), (12, 768))
            self.assertEqual(sizes, r["compression"]["per_work_unit_bytes"][r[key]["codec"]])
            self.assertEqual(sum(sizes), r[key]["total_delta_bytes"])
        ratio = r[fp]["total_delta_bytes"] / r[quant]["total_delta_bytes"]
        self.assertAlmostEqual(ratio, r["compression"]["measured_compression_ratio"])
        self.assertEqual(round(ratio, 2), 3.80)

    def test_reload_control_is_distinct(self):
        audit = self.record(AUDIT)
        original = self.record(TRAIN)["independent_reload"]
        self.assertEqual(original["logits_max_abs_error"], audit["historical"]["logits_max_abs_error"])
        self.assertIsNone(audit["historical"]["weight_max_abs_diff"])
        self.assertFalse(audit["same_run_as_historical"])
        self.assertEqual(len(audit["controls"]), 3)
        for control in audit["controls"].values():
            self.assertEqual(control["tensor_count"], 192)
            self.assertTrue(control["export_bitwise_equal"])
            self.assertEqual(control["weight_max_abs_diff"], 0)
        reload = audit["independent_reload"]
        self.assertTrue(reload["reload_bitwise_equal"])
        self.assertEqual(reload["logits_max_abs_error"], 0)

    def test_inference(self):
        r = self.record(INFER)
        self.assertTrue(r["completed"] and not r["dry_run"])
        hw = r["hardware"]
        self.assertEqual(hw["target"]["quantization"], "nf4")
        self.assertEqual([g["model"] for g in hw["gpu_devices"]], ["Tesla T4"] * 2)
        self.assertEqual([round(g["peak_allocated_bytes"] / 2**30, 2) for g in hw["gpu_devices"]], [0.95, 5.33])
        self.assertEqual(r["limits"]["artificial_rtt_ms"], 150)
        self.assertTrue(r["limits"]["use_cache"])
        stats, net = r["speculative_stats"], r["wan_metrics"]
        rows = stats["per_prompt"]
        local, wan, split = "target_only_0ms", "target_only_150ms_wan", "split_speculative_150ms_wan"
        for name, row in zip(("Math", "Python", "Technical", "JSON", "Logic"), rows, strict=True):
            ids, t = row["ids"], row["seconds"]
            self.assertEqual(len(ids[local]), 64)
            self.assertEqual(ids[local], ids[wan])
            self.assertEqual(ids[local], ids[split])
            self.table_row(name, f'{row["accepted_tokens"]}/{row["proposed_tokens"]}', row["round_trips"],
                           f"{t[wan]:.3f}", f"{t[split]:.3f}", f"{t[wan] / t[split]:.3f}x")
        for field in ("accepted_tokens", "proposed_tokens"):
            self.assertEqual(sum(row[field] for row in rows), stats[field])
        self.assertEqual(stats["accepted_tokens"] / stats["proposed_tokens"], stats["acceptance_rate"])
        sizes = net["verify_response_bytes"]
        self.assertEqual(len(sizes), sum(row["round_trips"] for row in rows))
        self.assertEqual((len(sizes), sum(sizes), max(sizes)), (104, 18090, 186))
        self.assertEqual(sum(sizes) / len(sizes), net["average_verify_response_bytes"])
        self.assertEqual((net["target_only_round_trips"], net["speculative_round_trips"]), (320, 104))
        seconds = {k: sum(row["seconds"][k] for row in rows) for k in (local, wan, split)}
        for key, t in seconds.items():
            self.assertAlmostEqual(t, r["throughput"][key]["seconds"])
            self.assertAlmostEqual(320 / t, r["throughput"][key]["tokens_per_second"])
        self.assertEqual(round(seconds[wan] / seconds[split], 3), 1.972)
        self.assertEqual(r["openai_sse_check"], {"requests": 10, "chunks": 650, "done": True})


if __name__ == "__main__":
    unittest.main()
