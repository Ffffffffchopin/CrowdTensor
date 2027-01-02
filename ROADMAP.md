# Roadmap

CrowdTensor coordinates bounded collaborative training and inference while
upstream libraries own model execution and kernels.

## Complete

- framework-neutral Work Units, leases, checkpoint lineage, stale-update
  fencing, and resumable artifacts;
- TinyTorch and Transformers/PEFT training adapters with INT8 `.ctpack`
  aggregation;
- OpenAI JSON/SSE gateway, upstream engine proxy, failover, and split
  Draft/Target compact speculative verification;
- framework-free core boundary and 60 CPU and evidence checks;
- [single-host dual-T4 benchmarks](docs/benchmarks/README.md) for LoRA
  training and split greedy verification;
- compact public package, examples, wheel build, and CI.

## Next

- measure physical multi-host links and compare against uninterrupted
  single-request streaming;
- add an upstream FSDP2/TorchTitan island launcher without moving model code
  into `core`;
- add S3/R2 and optional P2P artifact-plane implementations;
- benchmark heterogeneous Draft/Target islands with real engine adapters.

## Explicit Non-goals

CrowdTensor will not implement attention kernels, tokenizer semantics, a
bespoke inference engine, cloud-account automation, rewards/billing, or a
required global public Coordinator.
