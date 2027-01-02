# Compatibility Matrix

| Surface | Current support |
| --- | --- |
| Python | 3.11 and 3.12 |
| Package | `0.3.0` |
| CLI | `crowdtensor host`, `join`, `export`, and `version` |
| Training | TinyTorch CPU; Transformers + PEFT LoRA, including a 0.5B dual-T4 run |
| Inference | Hugging Face causal LM, cached greedy verification; OpenAI-compatible proxy |
| Artifact codecs | raw FP32/FP16 and blockwise INT8 |
| Artifact transport | local resumable filesystem; HTTP chunk transport |
| API surface | OpenAI JSON/SSE; compact split Draft/Target path |
| Numerical gates | 60 CPU and offline evidence checks, including Gates 1 through 5B |
| Measured GPU inference | Qwen2.5-0.5B FP16 draft and 7B NF4 target; bitsandbytes 0.51.0, torch 2.11.0+cu130, Transformers 5.20.2 |

See the [benchmark records](benchmarks/README.md) for pinned revisions,
memory, topology, and the distinction between measured compute and simulated
latency. These results do not establish multi-host throughput or sampling
equivalence for other model pairs. NF4 requires an appropriate accelerator
and a compatible bitsandbytes installation; it is not a default dependency.
