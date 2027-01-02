# CrowdTensor

[![CI](https://github.com/Ffffffffchopin/CrowdTensor/actions/workflows/ci.yml/badge.svg)](https://github.com/Ffffffffchopin/CrowdTensor/actions/workflows/ci.yml)
[![License: Apache-2.0](https://img.shields.io/badge/License-Apache--2.0-blue.svg)](LICENSE)
[![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue.svg)](pyproject.toml)
[![Core: 423 LOC](https://img.shields.io/badge/core-423%20LOC%20framework--free-2ea44f.svg)](ARCHITECTURE.md)

**A weak-network control plane for collaborative training and inference over
intermittent, heterogeneous compute.**

CrowdTensor lets a session owner accept bounded contributions from machines
that may be slow, behind NAT, or disappear at any time. It owns work leases,
checkpoint lineage, stale-update fencing, resumable artifacts, and the
host/join workflow. Model execution stays with the upstream libraries that
already know how to run the model.

[Dual-GPU benchmarks](docs/benchmarks/README.md) · [CPU quickstart](#60-second-cpu-quickstart)

## How CrowdTensor Handles Latency

### Decoupled training

Each compute island runs several optimizer steps locally. With Transformers
and PEFT the frozen base stays on the worker. Workers download a trainable
checkpoint and upload only the pseudo-gradient `w_base - w_final`. The host
aggregates these updates one tensor at a time.

### O(K) speculative inference

A local draft model proposes up to K tokens. A target worker verifies them
in one forward pass and returns token IDs and counters, not vocabulary-sized
logits. Only the result is O(K): the request also carries the prefix.

### Outbound-only and engine-neutral

Contributors join with `crowdtensor join ct1_...` and need no inbound ports.
They must be able to reach the host. The **423-line** core does not import a
numerical framework. Execution is delegated to `Transformers`, `PEFT`,
`vLLM`, `SGLang`, `llama.cpp`, or `Ollama` through lazy adapters.

```text
                    CrowdTensor session host
       work leases | lineage | validation | OpenAI API gateway
                              |
       outbound HTTP control + resumable binary artifact plane
          /                    |                         \
   CPU Compute Island    GPU Compute Island       OpenAI-compatible engine
   TinyTorch backend     Transformers + PEFT      vLLM / SGLang / llama.cpp

  CrowdTensor layer: scheduling, recovery, weak-network protocols, receipts
  Execution layer:  upstream model/runtime libraries inside each island
```

## 60-Second CPU Quickstart

Install the small local demo surface:

```bash
python -m pip install -e '.[dev,server,aggregation,torch]'
```

Terminal 1, start the owner session:

```bash
crowdtensor host --config examples/train_tiny_cpu.yaml \
  --work-dir /tmp/ct-host --port 8765 --max-rounds 1 --expected-workers 1
```

Terminal 2, paste the invite printed by the host:

```bash
crowdtensor join ct1_... --work-dir /tmp/ct-worker --max-units 1
```

The demo writes `/tmp/ct-host/artifacts/checkpoint_1.ctpack`. For a separate
LoRA run, install the `hf` extra and set local paths in
`examples/train_hf_lora.yaml`. Export the resulting LoRA checkpoint, not
the TinyTorch checkpoint:

```bash
crowdtensor export --config examples/train_hf_lora.yaml \
  --checkpoint /path/to/checkpoint.ctpack --output ./adapter
```

The CPU demo and tests do not download models or datasets. The optional
GPU benchmark scripts fetch pinned upstream assets.

## Inference Quickstart

Set the endpoint and model in `examples/serve_openai_proxy.yaml` to match
an existing OpenAI-compatible engine. Run each command in its own terminal,
using the invite printed by the host:

```bash
crowdtensor host --config examples/serve_openai_proxy.yaml --port 8765
crowdtensor join ct1_... --max-units 1
curl http://127.0.0.1:8765/v1/chat/completions \
  -H 'content-type: application/json' \
  -d '{"model":"local-engine-model","messages":[{"role":"user","content":"Hello"}],"stream":true}'
```

For split speculative decoding, set a smaller compatible `draft_model` in
`examples/serve_hf_speculative.yaml`. The host runs Draft locally, an
independent Target Worker verifies over outbound HTTP, and the host forwards
accepted tokens as OpenAI SSE. These examples use loopback by default.

## Real Dual-GPU Benchmarks (2 × Tesla T4)

Two runs on one host. [Raw records, full curves and offline checks](docs/benchmarks/README.md).

### Collaborative LoRA DiLoCo

Qwen2.5-0.5B-Instruct, 768 GSM8K training examples, 128 held out. The six-round
NLL curves started at **1.5663**. Final generation was scored separately.

| Path | Round 6 NLL | GSM8K exact | Training time | Delta files |
| --- | ---: | ---: | ---: | ---: |
| Base | n/a | 42/128 | n/a | n/a |
| Centralized, 1 GPU | 0.8676 | 30/128 | 114.13 s | n/a |
| DiLoCo FP32, 2 GPUs | 0.8742 | 35/128 | 74.12 s | 52.46 MB |
| DiLoCo INT8, 2 GPUs | 0.8741 | 38/128 | 72.22 s | 13.80 MB |

INT8 reduced delta size **3.80x** to 1.15 MB per update. The round 6 NLL
gap to FP32 was 0.000065. **1.58x** compares training time only. No tuned
path beat the base on exact match. A separate 192-tensor PEFT reload control
had zero logit error; the original run's 0.203125 discrepancy remains unresolved.

### Split Speculative Inference

Qwen2.5-0.5B-Instruct FP16 draft (0.95 GiB peak) and 7B-Instruct NF4 target
(5.33 GiB peak). Five prompts, 64 tokens each, greedy decoding with KV caches.

| Path | Logical round trips | Seconds | Tokens/s |
| --- | ---: | ---: | ---: |
| Target local compute | 0 | 16.779 | 19.07 |
| Target per-token lockstep, 150 ms | 320 | 73.856 | 4.33 |
| Split, K=4, 150 ms | 104 | 37.454 | 8.54 |

Split matched **320/320** target tokens, accepted 53.17% of proposals and
cut round trips by **67.5%**. Verification results averaged **173.94 B**.
Speedup was **1.972x** overall (math 2.476x, JSON 2.573x, Python 2.075x).

This compares protocols requiring cross-node synchronization, with 150 ms
RTT injected over loopback HTTP. It does **not** measure a speedup over a
remote server streaming a full response to one request.

## Reproducible Verification Gates

Run the **60 CPU and evidence checks** from the repository root:

```bash
python -m pip install -e '.[dev,server,aggregation,hf]'
CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
TOKENIZERS_PARALLELISM=false python -m pytest -v tests
```

| Gate | Reproducible result |
| --- | --- |
| 1 | Two-worker TinyTorch DiLoCo, host `--resume`, 3.87x `int8_blockwise` compression, FP32/INT8 loss delta `< 0.0005` |
| 2 | 150 ms RTT and 100 KB/s chaos, interrupted chunk resumed without re-uploading completed chunks, exact lease recovery, stale fencing, dynamic join |
| 3 | 423-line framework-free core and CLI startup with no heavyweight imports |
| 4 | Local Transformers + PEFT LoRA, zero-config model metadata, standard PEFT export, independent reload logits error `0.0` |
| 5A | OpenAI JSON/SSE, engine proxy for vLLM/SGLang/llama.cpp/Ollama, `dead-a -> healthy-b` HTTP 200 failover |
| 5B | Greedy token equality, sampled rejection test L1 `< 0.03`, 1-layer draft / 2-layer target split SSE, synthetic fixed-delay check (16 vs 4 rounds) |

These CPU checks validate the protocols and archived measurements. They do
not rerun the GPU experiments. Historical large-model prototypes are
[archived separately](docs/archive.md).

## Project Shape

- `crowdtensor/core`: framework-neutral contracts, leases, lineage, validation;
- `crowdtensor/transport`: outbound HTTP control and resumable artifacts;
- `crowdtensor/aggregation`: optional streaming `.ctpack` aggregation;
- `crowdtensor/backends`: lazy TinyTorch, HF/PEFT, HF inference, and proxy bridges;
- `crowdtensor/runtime`: host, worker, invitation, and failover lifecycle;
- `crowdtensor/inference`: framework-neutral speculative decoding math.

Read [ARCHITECTURE.md](ARCHITECTURE.md) and
[CONTRIBUTING.md](CONTRIBUTING.md) before changing a protocol boundary.

## Roadmap

1. Compare split verification with continuous remote streaming across real hosts.
2. Add an upstream FSDP2/TorchTitan island launcher without moving model code
   into `core`.
3. Add S3/R2 and optional P2P artifact-plane implementations.
4. Benchmark heterogeneous Draft/Target islands with real engine adapters.

## License

CrowdTensor is Apache-2.0. Model, adapter, and dataset licenses remain
separate and must be reviewed by the session operator.
