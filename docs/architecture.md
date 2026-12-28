# Architecture (historical v2 notes)

> This document describes the retained pre-v0.1 training architecture. The
> active compact package boundary and current `host`/`join` interfaces are in
> the repository-root [ARCHITECTURE.md](../ARCHITECTURE.md). Commands below
> that are not present in `crowdtensor --help` are historical examples only.

CrowdTensor is a small collaboration layer around established training
runtimes. Its organizing unit is a user-owned training Session, not a hosted
global service.

```text
CLI / optional UI
        |
user-owned Session Controller
        |-- Work Units and capability placement
        |-- checkpoint lineage and restart
        |-- validation and contribution receipts
        |
TrainingBackend --- ModelAdapter --- ProviderAdapter
        |
Transformers / PEFT / Accelerate / FSDP2 / DeepSpeed
```

## Core Contracts

`crowdtensor/core` contains no Torch, JAX, Transformers, Accelerate, DeepSpeed,
or provider SDK imports.

- `contracts.py`: projects, Work Units, checkpoints, lineage, and receipts;
- `data_packs.py`: content-addressed community data and admission decisions;
- `controller.py`: lease ownership, expiry/generation fencing, replay, commit,
  and public projections;
- `execution.py`: provider snapshots, execution plans, and stable launch specs;
- `workspace.py`: idempotent local lifecycle and public export;
- `plugins.py`: structural protocols for backends/providers/adapters;
- `cli.py`: the `crowdtensor train` lifecycle.

`core/benchmark.py` validates bounded research inputs and replays synthetic
resource traces without numerical frameworks. `backends/benchmark.py` runs
offline calibration using upstream Transformers Trainer and the existing
Volunteer/v2 path. It does not introduce another production controller or
change Campaign task sizes. Versioned protocols live in `research/`; generated
traces, private fixtures, and reports belong in ignored `dist/`.

Every persisted contract is schema- and content-hash-bound. Public projections
exclude credentials, local paths, tensor values, and contributor identities.

## Execution Modes

### `elastic_delta`

Independent contributors claim bounded PEFT/delta Work Units from one base
checkpoint. Multiple leases may coexist. Expired leases can be reassigned at a
new generation; old-base or late submissions are fenced. Accepted deltas can
record receipts before quorum, while only a validated aggregate advances
lineage.

The built-in `volunteer_peft` backend bridges to the retained Volunteer
Campaign protocol and real Transformers/PEFT Cell runtime.

### `stable_sharded`

Exactly one stable rank-group Work Unit is active. An upstream trainer owns
model, optimizer, collectives, and distributed checkpointing. CrowdTensor owns
the bounded launch, result validation, checkpoint promotion, retry generation,
and receipt. A rank loss restarts the whole group from the latest commit and
never converts the run to elastic delta work.

The built-in `accelerate_fsdp2` backend produces an explicit launch contract.
See [the trainer contract](stable-sharded-trainer.md).

## Adapter Boundaries

- `crowdtensor/model_adapter.py`: model-family validation, partition/resource
  estimates, PEFT targets, export/reload, and entry-point discovery;
- `crowdtensor/adapters/capabilities.py`: legacy/public capability discovery;
- `crowdtensor/adapters/providers.py`: generic provider snapshot mapping;
- `crowdtensor/adapters/manifests.py`: the retained Qwen model manifest;
- `crowdtensor/adapters/text_data.py`: canonical Data Pack records,
  response-supervised tokenization, and bounded model-neutral text shaping.

Provider adapters discover resources. They do not acquire accounts or weaken
training acceptance. Model adapters execute trusted Python and must be pinned
and reviewed.

## User Surface

The public command tree is intentionally narrow:

```text
crowdtensor train ...
crowdtensor volunteer ...
crowdtensor adapters ...
```

`train run --campaign-dir` and `train join` compose the ordinary elastic
workflow. The optional packaged site/dashboard is served by a user-owned
Volunteer Session; it is not a required central CrowdTensor service.

The Commons Campaign path binds reviewed Data Packs and a pinned model snapshot
to the existing Volunteer protocol. It does not add another scheduler or model
trainer. See [Commons 3B](commons-campaign.md).

## Community Publication Surface

`campaigns/` contains public, non-runtime Campaign briefs. A brief records the
objective, pinned starting point, contribution lanes, success targets, and
claim boundary before an operator opens enrollment. The
`public_community_projection` in the Volunteer snapshot exposes the same
compute, Data Pack, and artifact-review lanes without exposing credentials,
private paths, raw records, or unverified external-contributor counts.

The brief is a launch artifact, not a hosted global queue. Admission, data
review, checkpoint promotion, and pause/rollback remain responsibilities of the
user-owned Session operator.

## Evidence Boundary

Current real gates cover CPU PEFT, local two-rank CPU FSDP2 recovery, and a
bounded SmolLM3-3B `elastic_delta` CUDA Campaign across successive hosted
logical workers. The 3B gate exercised real autograd, aggregation, expiry,
reassignment, restart-safe lineage, trusted held-out evaluation, and public
export. See its [machine-readable evidence](evidence/commons-3b-kaggle-live.json).
A generated plan is still not execution evidence. Hosted-notebook workers are
logical nodes, not proof of independently administered physical machines. CUDA
stable-sharded training, provider-owned multi-machine launch, semantic-poisoning
defenses, and public permissionless operation remain external milestones.

The old inference/P2P architecture and milestone automation are archived at
Git baseline `e332a7b`; see [the archive guide](archive.md). They are not
available through the current CLI and must not return as top-level imports.
