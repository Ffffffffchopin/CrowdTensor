# CrowdTensor

**Collaborative training and inference over intermittent, heterogeneous compute.**

CrowdTensor is a framework-neutral control plane for contributors who can
offer a short CPU/GPU work window but cannot promise a permanent cluster. A
session operator owns the run; contributors join outbound, receive bounded
work, and disconnect safely. The core is training-first, with an OpenAI-shaped
inference gateway built on the same session and artifact protocols.

## Why It Exists

Stable clusters already have excellent executors: Transformers, PEFT, FSDP2,
DeepSpeed, vLLM, SGLang, llama.cpp, and Ollama. CrowdTensor owns the parts
those libraries do not: Work Units, data slices, leases, checkpoint lineage,
stale-update fencing, resumable artifacts, contribution receipts, and a simple
host/join workflow.

```text
                 CrowdTensor session host
       Work Units | leases | lineage | validation | API gateway
                              |
          outbound HTTP control + resumable binary artifacts
          /                    |                         \
   CPU contributor      GPU contributor              hosted runtime
   HF/PEFT adapter      FSDP/PEFT adapter            upstream adapter

  Tier 1: CrowdTensor control plane and weak-network protocol
  Tier 2: upstream execution inside each Compute Island
          Transformers / PEFT / FSDP2 / DeepSpeed / vLLM / SGLang /
          llama.cpp / Ollama
```

Intermittent training uses `elastic_delta`: each contributor performs bounded
local work and returns `pseudo_grad = w_base - w_final`. `stable_sharded` is a
separate upstream collective mode and is never silently substituted when a
worker disappears.

## 60-Second CPU Quickstart

Install the tiny default surface plus the local server and CPU backend:

```bash
python -m pip install -e '.[dev,server,aggregation,torch]'
```

In terminal 1, start a session:

```bash
crowdtensor host --config examples/train_tiny_cpu.yaml \
  --work-dir /tmp/ct-host --port 8765 --max-rounds 1 --expected-workers 1
```

Copy the printed `crowdtensor join ct1_...` command into terminal 2:

```bash
crowdtensor join ct1_... --work-dir /tmp/ct-worker --max-units 1
```

The host writes a committed `checkpoint_1.ctpack` under its artifact
directory. For a real HF/PEFT run, replace the paths in
`examples/train_hf_lora.yaml`; the base model and dataset are intentionally
not downloaded by this repository.

## Inference Quickstart

To combine existing OpenAI-compatible engines, configure
`examples/serve_openai_proxy.yaml` and start the host and one or more workers
with the same two commands. The host exposes:

```bash
curl http://127.0.0.1:8765/v1/models
curl http://127.0.0.1:8765/v1/chat/completions \
  -H 'content-type: application/json' \
  -d '{"model":"local-engine-model","messages":[{"role":"user","content":"Hello"}],"stream":true}'
```

For a local Transformers model, use `examples/serve_hf_speculative.yaml`.
Set `draft_model` to a smaller compatible model and `speculative_k: 4` to run
the split path: the Host proposes draft tokens locally, an independent Target
Worker verifies them over the outbound HTTP channel, and the Host forwards
accepted tokens as SSE. The target keeps its vocabulary logits locally; only
O(K) token IDs and acceptance metadata cross the control channel. If the draft
is unavailable or incompatible, the request falls back to Target-only output.

## Reproducible Gates

Run all gates without a CUDA device:

```bash
CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  TOKENIZERS_PARALLELISM=false python -m pytest -v tests
```

| Gate | Scope | Result |
| --- | --- | --- |
| 1 | Tiny PyTorch DiLoCo, restart, and CLI | Loss convergence and checkpoint recovery |
| 2 | 150 ms chaos, chunk resume, stale fencing, failover | Completed without lineage corruption |
| 3 | Framework-free core and CLI import boundary | Active core has no numerical/provider imports |
| 4 | Local Transformers + PEFT LoRA, export, reload | Independent PEFT reload logits error `0.0` |
| 5A | OpenAI JSON/SSE, proxy bridge, inference failover | Passed on local deterministic fixtures |
| 5B | Compact speculative protocol and split Draft/Target SSE | 117-byte verify response; 1-layer/2-layer HTTP split path; 4.0x protocol RTT benchmark at 150 ms |

These are bounded CPU and local-protocol gates, not a claim of production
multi-host GPU throughput, large-model quality, or hosted accelerator
availability. The repository does not ship model weights or datasets.

## Project Shape

- `crowdtensor/core`: contracts, leases, lineage, validation, and scheduling;
- `crowdtensor/transport`: outbound HTTP control and chunked artifact transfer;
- `crowdtensor/aggregation`: optional streaming `.ctpack` aggregation;
- `crowdtensor/backends`: lazy HF, PEFT, TinyTorch, and OpenAI proxy bridges;
- `crowdtensor/runtime`: host, worker, and invitation lifecycle;
- `crowdtensor/inference`: framework-neutral speculative decoding math.

Read [ARCHITECTURE.md](ARCHITECTURE.md) before changing a protocol boundary.
Historical experiments remain in `legacy/` and `research/`; they are not part
of the active import path.

## Roadmap

1. Reproduce small real GPU island benchmarks with explicit hardware and
   network disclosures.
2. Add an upstream FSDP2/TorchTitan island launcher without moving model code
   into `core`.
3. Add S3/R2 and optional P2P artifact-plane implementations.
4. Expand inference scheduling around existing engines and benchmark
   heterogeneous draft/target islands.
5. Keep Kimi/235B experiments as separately labeled research evidence, not as
   default product claims.

## License

CrowdTensor is Apache-2.0. Model, adapter, and dataset licenses remain
separate and must be reviewed by the session operator.
