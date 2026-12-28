# Compatibility Matrix

| Surface | Current support |
| --- | --- |
| Python | 3.11 and 3.12 |
| Package | `0.3.0a1` compact training/inference alpha |
| CLI | `crowdtensor host`, `join`, `export`, and `version` |
| Training | TinyTorch CPU fixture; Transformers + PEFT LoRA boundary |
| Inference | Hugging Face causal LM; OpenAI-compatible proxy |
| Artifact codecs | raw FP32/FP16 and blockwise INT8 |
| Artifact transport | local resumable filesystem; HTTP chunk transport |
| API surface | OpenAI JSON/SSE; compact split Draft/Target path |
| Numerical gates | CPU and local-protocol Gates 1 through 5B |
| Large-model execution | not a current support claim |

Unknown backend IDs, stale generations, unsupported wire versions, and invalid
launch topologies fail closed. Optional frameworks are loaded only when the
selected backend is used.
