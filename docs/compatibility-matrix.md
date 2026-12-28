# Compatibility Matrix

| Surface | Current support |
| --- | --- |
| Python | 3.11 and 3.12 |
| Package | `0.3.0a1` compact training/inference alpha |
| CLI | `crowdtensor host`, `join`, `export`, and `version` |
| Training backends | TinyTorch CPU fixture; Transformers + PEFT LoRA |
| Inference backends | Transformers causal LM; OpenAI-compatible proxy |
| Coordination modes | elastic delta and stable-sharded contracts |
| Delta codecs | raw FP32/FP16 and blockwise INT8 |
| Artifact storage | local resumable filesystem; HTTP chunk transport |
| OpenAI surface | JSON and SSE chat completions; compact split speculative path |
| Python | 3.11 and 3.12 |
| Optional dependencies | server, aggregation, torch, HF/PEFT, and dev groups |
| CPU gates | real protocol gates 1 through 5B, including restart and chaos paths |
| Large-model evidence | historical research only; not a current support claim |

Unknown schemas, plugin IDs, protocol majors, stale generations, and
unsupported launch topologies fail closed. There is no silent protocol or
training-mode downgrade.

The root compatibility modules for the former heterogeneous manifest/scheduler
names are import forwarders only. New code must use `crowdtensor.adapters`.
Historical CLI commands are not compatibility-supported; use Git history when
reproducing old evidence.
