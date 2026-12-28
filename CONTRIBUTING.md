# Contributing

CrowdTensor's active code is intentionally small. Start with a focused issue
and keep protocol changes narrow. Do not add credentials, model weights,
datasets, browser state, or generated checkpoints to a pull request.

## Setup

```bash
python3 -m venv .venv
. .venv/bin/activate
python -m pip install -e '.[dev,server,aggregation,torch,hf]'
```

Run the CPU gates with one thread per numerical library:

```bash
CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 pytest -v tests
```

## Extension Boundaries

1. **Training backend**: implement `prepare`, `sync_checkpoint`, and
   `run_local_steps` from `crowdtensor.adapters.training.TrainingAdapter`.
   Emit a `.ctpack` delta using `pseudo_grad = w_base - w_final`, and report
   finite loss, gradient norm, samples, and tokens.
2. **Inference backend**: implement `prepare` and async `stream_generate`.
   Optional `propose_draft` and `verify_draft_compact` enable speculative
   decoding. Keep complete logits on the target side.
3. **Artifact plane**: implement the transport protocol's idempotent chunk
   operations, SHA-256 checks, resumable status, finalization, and range
   downloads. Never put a tensor or checkpoint in a control JSON envelope.

Register new backends in `crowdtensor/backends/registry.py` using an import
string, so `crowdtensor --help` remains framework-free. Keep integrations
small and test them with local deterministic fixtures. Changes to Work Units,
checkpoint lineage, trust boundaries, or wire formats need a short RFC in the
pull request or under `docs/`.

## Pull Request Checklist

- `pytest -v tests` passes with CUDA hidden.
- `crowdtensor/core` has no framework/provider imports.
- Documentation and a changelog entry cover user-visible changes.
- Claims are limited to reproducible evidence in the repository.
