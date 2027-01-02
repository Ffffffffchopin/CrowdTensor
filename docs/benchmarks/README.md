# Route A: two T4s, two experiments

Both runs used **one host with two Tesla T4s** (14.56 GiB each). Training
measured local parallel workers, not network throughput. Inference used real
loopback HTTP between processes with a controlled delay. Each table describes
one run, not a confidence interval or a production service guarantee.

## Training: what changed after six rounds?

[Training record](route_a_qwen05b_training_20261231.json) ·
[Protocol](../route-a-0.5b-experiment-spec.md) ·
[Reload control](route_a_reload_audit_20270102.json)

Qwen2.5-0.5B-Instruct used 1,081,344 trainable LoRA parameters. Each path saw
the same 768 GSM8K training examples. A round compares 32 centralized AdamW
steps on one T4 with 16 inner steps on each of two T4s. Negative log-likelihood
(NLL) below is the **held-out checkpoint curve** on 128 examples, from
`round_curves`. Lower is better.

| Round | Centralized | FP32 DiLoCo | INT8 DiLoCo |
| ---: | ---: | ---: | ---: |
| 0 | 1.566300 | 1.566300 | 1.566300 |
| 1 | 0.897387 | 1.130034 | 1.129884 |
| 2 | 0.888269 | 0.939449 | 0.939569 |
| 3 | 0.879820 | 0.866784 | 0.866692 |
| 4 | 0.873331 | 0.868466 | 0.868761 |
| 5 | 0.869299 | 0.884420 | 0.883582 |
| 6 | 0.867612 | 0.874174 | 0.874109 |

The maximum FP32/INT8 gap was 0.0008381 at round 5. At round 6 it was
0.0000648, calculated before rounding. The **separate final evaluation**
(`final_metrics`, greedy generation capped at 256 new tokens) recorded
slightly different NLLs. These are historical, pre-fix measurements, not
scores rerun with the current evaluation code.

| Path | Final NLL | PPL | Exact matches | Training seconds | Delta bytes |
| --- | ---: | ---: | ---: | ---: | ---: |
| Base | 1.566166 | 4.7883 | 42/128 | n/a | n/a |
| Centralized | 0.867966 | 2.3821 | 30/128 | 114.13 | n/a |
| FP32 DiLoCo | 0.875214 | 2.3994 | 35/128 | 74.12 | 52,462,548 |
| INT8 DiLoCo | 0.874222 | 2.3970 | 38/128 | 72.22 | 13,795,668 |

- **1.58x** is the ratio of training-phase wall times from
  `phase_times_seconds`, not total job time or a speedup at equal GPU count.
- **3.80x** compares 12 encoded pseudo-gradient files per path:
  4,371,879 versus 1,149,639 bytes per update. This excludes checkpoints,
  protocol overhead and downloads. INT8 is lossy.
- INT8 answered eight more questions correctly than centralized training
  but four fewer than the base. This does not establish an improvement in
  reasoning or protection against forgetting.

### What the reload check establishes

The training record's independent reload scored **36/128**, not 38/128, and
had a maximum absolute logit difference of **0.203125**. The matching weights
are unavailable for a definitive diagnosis. The adapter and evaluator now
preserve precision-sensitive buffers, put both models in evaluation mode and
mask prompts relative to non-padding tokens.

A **different** CPU control used three earlier checkpoint/export pairs.
All 192 LoRA tensors per pair matched bit for bit. Independently reloading
the INT8 path's FP32 adapter on an FP16 base gave **0.0** maximum logit
difference on one 117-token prompt. Changing only RoPE buffer precision gave
0.171875; switching only to training mode gave 1.244140625. These tests
isolate possible mechanisms, not the cause of the original discrepancy.
The audit's historical digest identifies the original training file before
its 24 absolute checkpoint paths were replaced with `artifacts/...`.

## Inference: when does a draft save time?

[Inference record](route_a_speculative_20270102.json) ·
[Benchmark runner](../../scripts/run_route_a_speculative_benchmark.py)

GPU 0 ran Qwen2.5-0.5B-Instruct in FP16 (0.95 GiB peak allocated). GPU 1
ran Qwen2.5-7B-Instruct in NF4 with FP16 compute (5.33 GiB peak allocated).
The run used PyTorch 2.11.0+cu130, Transformers 5.20.2 and bitsandbytes
0.51.0. The 3B fallback was not used. The record pins both model revisions,
the tokenizer vocabulary digest and the benchmark script digest.

All three paths used KV caches, greedy decoding and five fixed prompts of
64 new tokens each, ignoring EOS for the fixed-length comparison. Both HTTP
paths matched the local target's **320/320** token IDs. Ten OpenAI-compatible
SSE requests emitted 650 JSON chunks and all ended with `[DONE]`.

| Path | Logical round trips | Seconds | Tokens/s |
| --- | ---: | ---: | ---: |
| Target local compute | 0 | 16.779 | 19.072 |
| Target lockstep, 150 ms | 320 | 73.856 | 4.333 |
| Split, K=4, 150 ms | 104 | 37.454 | 8.544 |

HTTP measurements run from request start to stream completion. The local
row measures decoding only; none includes model loading. We injected 75 ms
on each leg of a nonempty verification task, not on idle polls. There were
579 claim polls across both HTTP paths. **1.972x** compares split with
a protocol that requires one synchronization per token. A conventional
remote server can decode continuously and stream a single response. That
baseline was not measured; neither was a physical multi-host WAN.

| Prompt | Accepted / proposed | Split rounds | Lockstep seconds | Split seconds | Speedup |
| --- | ---: | ---: | ---: | ---: | ---: |
| Math | 49/63 | 16 | 14.769 | 5.966 | 2.476x |
| Python | 44/78 | 20 | 14.725 | 7.098 | 2.075x |
| Technical | 32/126 | 32 | 14.733 | 11.371 | 1.296x |
| JSON | 49/63 | 16 | 14.836 | 5.766 | 2.573x |
| Logic | 44/80 | 20 | 14.793 | 7.253 | 2.040x |

The worker accepted 218/410 proposals (53.17%). The **O(K) result bodies**
totaled 18,090 B (mean 173.94 B, maximum 186 B). Sending five full rows
of 152,064 FP32 logits would require 3,041,280 B per block. That hypothetical
matrix is not a measured traffic baseline. Split task bodies including
prefixes took another 99,748 B, acknowledgements 10,990 B, excluding HTTP
headers, empty polls and SSE. The request size is not O(K).

## Verify the records offline

From the repository root, run the following with Python 3.11+ and assertions
enabled. It checks the inference file digest, compares every token and derives
throughput, acceptance, round trips, speedup and result sizes. No model,
third-party package or network is required.

```bash
python -I -S - <<'PY'
import hashlib, json
from pathlib import Path
data = Path("docs/benchmarks/route_a_speculative_20270102.json").read_bytes()
assert hashlib.sha256(data).hexdigest() == "36caee06409abac55d1fb2fc736e9e0d9c5170a36d4290ca8d0f4855e193a3b7"
r = json.loads(data)
rows = r["speculative_stats"]["per_prompt"]
local, wan, split = "target_only_0ms", "target_only_150ms_wan", "split_speculative_150ms_wan"
assert not r["dry_run"] and r["completed"] and len(rows) == 5
for x in rows:
    ids = x["ids"]
    assert ids[local] == ids[wan] == ids[split] and len(ids[local]) == 64
seconds = {k: sum(x["seconds"][k] for x in rows) for k in (local, wan, split)}
for k, t in seconds.items():
    assert t == r["throughput"][k]["seconds"] and 320 / t == r["throughput"][k]["tokens_per_second"]
    print(k, round(t, 3), "s", round(320 / t, 3), "tok/s")
sizes = r["wan_metrics"]["verify_response_bytes"]
assert sum(x["round_trips"] for x in rows) == len(sizes) == 104
rate = sum(x["accepted_tokens"] for x in rows) / sum(x["proposed_tokens"] for x in rows)
print("320/320", f"{rate:.2%} accepted", f"{seconds[wan] / seconds[split]:.3f}x")
print("mean/max result bytes", sum(sizes) / len(sizes), max(sizes))
PY
```

For **all three records**, including the training tables, per-prompt timing,
hardware and reload consistency checks, run:

```bash
python -I -S tests/test_benchmark_evidence.py
```

These checks verify recorded values and internal consistency; they do not
rerun the models. The JSON files contain sample outputs, not model weights.
