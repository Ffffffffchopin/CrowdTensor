# Route A: Qwen 0.5B Bounded Experiment

This describes the training protocol, not a new run. The [recorded results
and limitations](benchmarks/README.md) distinguish the original experiment
from the separate reload control.

## Model and Data

| Item | Pinned choice |
| --- | --- |
| Base model | `Qwen/Qwen2.5-0.5B-Instruct` |
| Model revision | `7ae557604adf67be50417f59c2c2f167def9a775` |
| Model license | Apache-2.0, verified from the model card |
| Dataset | GSM8K `main`, fixed JSONL conversion of question/answer records |
| Dataset revision | `740312add88f781978c0658806c59bc2815b9866` |
| Data license | MIT, as stated by the dataset card |
| Train/held-out split | 768 train records / 128 held-out records, fixed indices and digest |
| Vocabulary family | Qwen2.5 Instruct; tokenizer mappings checked separately for split inference |

The converted JSONL file is hashed before launch. Both contributors must use
the same digest, tokenizer revision, seed, and base checkpoint.

## Training Protocol

| Item | Value |
| --- | --- |
| Trainable mode | LoRA only; frozen base is never exchanged |
| LoRA rank / alpha | `r=8`, `alpha=16`, dropout `0.05` |
| Target modules | `q_proj`, `k_proj`, `v_proj`, `o_proj` |
| Base dtype | FP16 on CUDA |
| Trainable dtype | FP32 LoRA parameters and optimizer state |
| Device policy | One T4 per contributor on a single host |
| Sequence length | 512 tokens |
| Batch / accumulation | batch 1, gradient accumulation 4; each 64-record Work Unit yields 16 optimizer steps |
| Inner steps | 16 per Work Unit |
| Outer rounds | 6 |
| Inner optimizer | AdamW, learning rate `2e-4`, max grad norm `1.0` |
| Outer optimizer | `diloco_nesterov`, outer LR `0.7`, momentum `0.7` |
| Delta codecs | `raw_fp32` and `int8_blockwise` from identical starts |
| Seed | `20261229` |

The required comparison has three paths from the same `checkpoint_0`: a
centralized reference, FP32 delta synchronization, and INT8 blockwise delta
synchronization. Every path reports round loss, token/sample counts, artifact
bytes, and wall time. The INT8 path is not accepted solely on compression; its
reconstructed delta and held-out NLL must also be compared to FP32.

## Topology and Bounds

- Two contributors, each with a non-overlapping 64-record slice per round;
  six rounds therefore consume exactly 768 unique training records.
- One bounded run, maximum 30 minutes of accelerator time, followed by
  artifact collection and cleanup. No WAN latency was injected for training.

## Original acceptance criteria

The gate is accepted only when all of the following are present:

1. A complete six-round lineage with both contributors and non-overlapping
   slices.
2. Same-start centralized, FP32, and INT8 curves with no unexplained sign or
   scale divergence.
3. An independently reloaded standard PEFT adapter.
4. Held-out NLL/PPL and exact-match measurements before and after training.
5. Compact evidence containing model/data revisions, parameter counts, actual
   device types, artifact sizes, and cleanup receipts.

The original run measured both workers but did not establish bitwise reload
equivalence or record a reconstruction error for every delta. The separate
reload control does not retroactively satisfy these checks.
