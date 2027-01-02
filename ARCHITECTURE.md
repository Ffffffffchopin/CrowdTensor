# CrowdTensor Architecture

CrowdTensor is a small control plane for intermittent, heterogeneous compute.
It does not implement model layers or kernels. A session operator owns the
controller and contributors connect outbound to that session.

```text
Contributor machines / hosted runtimes
        | outbound ControlChannel + resumable ArtifactPlane
        v
  CrowdTensor session host
  - Work Units, leases, data slices, receipts
  - checkpoint lineage and stale-update fencing
  - FedAvg / DiLoCo outer policy
  - OpenAI-compatible inference gateway
        |
        +--> Training adapters: Transformers + PEFT, TinyTorch, future FSDP2
        +--> Inference adapters: HF, vLLM/SGLang/llama.cpp/Ollama proxy
```

## Active Modules

- `core/`: framework-neutral contracts, leases, lineage, validation, and
  inference scheduling. It must not import Torch, NumPy, Transformers, PEFT,
  FastAPI, or provider SDKs.
- `transport/`: outbound HTTP control endpoints and a chunked, hash-checked
  artifact plane. JSON carries metadata, never tensor bytes.
- `aggregation/`: optional NumPy-backed `.ctpack` readers/writers and
  per-tensor streaming outer updates.
- `backends/`: lazy bridges to numerical runtimes. A backend is selected by
  configuration and is not imported by `crowdtensor --help`.
- `runtime/`: host and worker loops, invitation decoding, and lifecycle glue.
- `inference/`: framework-neutral speculative decoding math and compact wire
  responses.

## Training Contract

The only accepted pseudo-gradient convention is:

```text
pseudo_grad = w_base - w_final
```

The host applies `w_new = w_base - outer_update`. `fedavg` is the zero outer
momentum case; `diloco_nesterov` and `decoupled_diloco` add persistent outer
state and staleness/token weighting. A worker never gets represented as a
synchronous full-parameter rank merely because it is intermittent.

## Inference Contract

The public endpoint is OpenAI-compatible JSON or SSE. With `draft_model`, the
Host runs the small Draft adapter and submits `verify_draft` Work Units to an
independent outbound Target Worker. Speculative verification keeps the full
vocabulary on the target side. The wire response contains only accepted token
IDs, an optional correction/bonus token, and counters. This O(K) bound
applies to the result, not the prefix or any draft distributions in the
request. The benchmark checks tokenizer mappings and prompt encodings before
greedy decoding.

## Adding Integrations

Implement a backend behind the lazy registry and keep all model-specific code
there. Do not add model names to `core/`, do not move provider credentials into
the repository, and add a CPU test with a local fixture before advertising a
new integration.

## Evidence Boundary

Gates 1 through 5B exercise CPU models and local protocols. The separate
[dual-GPU records](docs/benchmarks/README.md) measure training and inference
on one host. Neither is a production multi-host GPU benchmark.
