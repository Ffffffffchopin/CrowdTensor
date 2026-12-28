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

## Why It Works Over The WAN

### Decoupled training

Each Compute Island runs several local optimizer steps through
`Transformers`, `PEFT`, `QLoRA`, `FSDP2`, or another registered backend. Islands
exchange only the pseudo-gradient
`pseudo_grad = w_base - w_final` at bounded synchronization points. The
streaming `.ctpack` path measured **3.87x INT8 compression** with FP32/INT8
loss differences below **0.0005** on the deterministic gate.

### O(K) speculative inference

A local Draft model proposes a short token block. An independent remote Target
Worker performs verification and rejection sampling while keeping its full
vocabulary logits local. The wire response contains only accepted token IDs and
metadata, typically **117--140 bytes**, never a multi-megabyte vocabulary
matrix. The 150 ms protocol benchmark reduced round trips by **4.0x**; an
incompatible Draft automatically falls back to Target-only generation.

### Outbound-only and engine-neutral

Contributors join with `crowdtensor join ct1_...`; no port forwarding is
required. The framework-neutral core is **423 lines** and does not import a
numerical framework. Execution is delegated to `Transformers`, `PEFT`,
`vLLM`, `SGLang`, `llama.cpp`, or `Ollama` through lazy adapters.

```text
                    CrowdTensor session host
       work leases | lineage | validation | OpenAI API gateway
                              |
       outbound HTTP control + resumable binary artifact plane
          /                    |                         \
   CPU Compute Island    GPU Compute Island       OpenAI-compatible engine
   HF/PEFT backend       upstream sharding        vLLM / SGLang / llama.cpp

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

The host writes `checkpoint_1.ctpack`. For a local Hugging Face LoRA run,
replace the paths in `examples/train_hf_lora.yaml`, then export a standard PEFT
adapter after training:

```bash
crowdtensor export --config examples/train_hf_lora.yaml \
  --checkpoint /path/to/checkpoint.ctpack --output ./adapter
```

The repository intentionally does not download model weights or datasets.

## Inference Quickstart

`examples/serve_openai_proxy.yaml` joins existing `vLLM`, `SGLang`,
`llama.cpp`, or Ollama OpenAI-compatible endpoints behind one host:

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
accepted tokens as OpenAI SSE. Only O(K) metadata crosses the control channel.

## Reproducible Verification Gates

```bash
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
| 5B | 117--140 B O(K) responses, greedy token equality, Leviathan L1 error `< 0.03`, 1-layer Draft / 2-layer Target split SSE, 38.5% acceptance, 4.0x fewer protocol round trips at 150 ms |

These are bounded CPU and local-protocol gates. They do **not** claim
production multi-host GPU throughput, large-model quality, or hosted
accelerator availability. Real 0.5B--32B multi-GPU benchmarks are a future
measurement, not a current capability claim. Historical Kimi K3 and Qwen
235B--397B experiments are intentionally excluded from the public product
surface and remain in the preserved archive branch.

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

1. Publish small real GPU island benchmarks with explicit hardware and network
   disclosures.
2. Add an upstream FSDP2/TorchTitan island launcher without moving model code
   into `core`.
3. Add S3/R2 and optional P2P artifact-plane implementations.
4. Benchmark heterogeneous Draft/Target islands with real engine adapters.

## License

CrowdTensor is Apache-2.0. Model, adapter, and dataset licenses remain
separate and must be reviewed by the session operator.
