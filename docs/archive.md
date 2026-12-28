# Repository Archive

The active tree is intentionally small and training-first. The archive
boundary was cut from Git ref `e332a7b` on 2026-08-14 after the Training
Architecture v2 implementation was added.

## Retained In The Active Tree

- `crowdtensor/core`: framework-neutral Work Units, checkpoint lineage,
  controller, recovery, and execution contracts;
- `crowdtensor/transport`: outbound control and resumable artifact protocols;
- `crowdtensor/aggregation`: disk-streamed checkpoint and delta aggregation;
- `crowdtensor/backends`: lazy TinyTorch, HF/PEFT, HF inference, and OpenAI
  proxy adapters;
- `crowdtensor/runtime` and `crowdtensor/inference`: current host/join
  runtime, scheduling, compact speculative-decoding math, and failover;
- root documentation, examples, and the generic repository check.

The exact machine-readable allowlist and archive patterns are in
[`architecture/archive-manifest.json`](../architecture/archive-manifest.json).

## Archived

The removed tree consisted of the former inference/P2P command surface,
provider- and model-specific Kaggle experiments, repeated per-goal
`probe`/`pack`/`check` scripts, duplicate deployment sites, and tests/docs
that only exercised those historical surfaces. They are not silently
supported by the current CLI.

Historical source remains recoverable from `legacy/`, Git history, and release tags. The
ignored local `dist/` directory may contain public-safe evidence bundles, but
it is not part of the package, is not required to build or run CrowdTensor,
and must not be copied into a deployment image.

## Restoring History

Use a separate branch or worktree when inspecting an archived implementation:

```bash
git show e332a7b:crowdtensor/cli.py
git worktree add ../hivemind-history e332a7b
```

Do not revive an old command by adding another top-level import. New work
must enter through the v2 contracts, a backend/provider adapter, or a model
adapter plugin.

Before a release build, remove `build/` and all root `*.egg-info/`
directories. Setuptools can otherwise copy deleted historical modules from a
stale build tree. `python scripts/check_repository.py` enforces this boundary.
