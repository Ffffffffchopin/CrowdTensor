"""Same-initial-checkpoint comparison for centralized and two-worker DiLoCo."""
from __future__ import annotations

from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import torch

from crowdtensor.aggregation import CTPackReader, CTPackWriter, StreamingDeltaAggregator
from crowdtensor.backends.torch_tiny import TinyMLP, TinyTorchAdapter
from crowdtensor.core.contracts import (ArtifactRef, CheckpointRef, ComputeIsland,
                                        DataSlice, DeltaSyncConfig, ModelSpec,
                                        WorkUnit)


def _batch(start: int, size: int = 32):
    generator = torch.Generator().manual_seed(start)
    x = torch.randn(size, 8, generator=generator)
    y = (x[:, 0:1] ** 2 - x[:, 1:2] + 0.25 * x[:, 2:3]).float()
    return x, y


def _loss(path: Path) -> float:
    model = TinyMLP()
    reader = CTPackReader(path)
    model.load_state_dict({key: torch.from_numpy(reader.read_tensor(key)) for key in reader.list_keys()})
    generator = torch.Generator().manual_seed(999)
    x = torch.randn(256, 8, generator=generator)
    y = (x[:, 0:1] ** 2 - x[:, 1:2] + 0.25 * x[:, 2:3]).float()
    with torch.no_grad():
        return float(torch.nn.functional.mse_loss(model(x), y))


def _centralized(base: Path, work: Path) -> list[float]:
    torch.manual_seed(20261228)
    model = TinyMLP()
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.01)
    initial = {key: value.detach().clone() for key, value in model.state_dict().items()}
    losses = []
    for round_index in range(5):
        for worker_index in range(2):
            x, y = _batch(round_index * 64 + worker_index * 32)
            for _ in range(2):
                optimizer.zero_grad(set_to_none=True)
                loss = torch.nn.functional.mse_loss(model(x), y)
                loss.backward(); optimizer.step()
        out = work / f'central-{round_index}.ctpack'
        writer = CTPackWriter(out)
        for key, value in model.state_dict().items(): writer.add(key, value.detach().numpy())
        writer.close(); losses.append(_loss(out))
    return losses


def _diloco(base: Path, work: Path, codec: str) -> list[float]:
    adapter = TinyTorchAdapter()
    runs = [adapter.prepare(ModelSpec('tiny', 'local'), ComputeIsland(str(i), 'cpu', {})) for i in range(2)]
    current = base
    state = None
    losses = []
    config = DeltaSyncConfig('diloco_nesterov', outer_lr=0.5, outer_momentum=0.8)
    for round_index in range(5):
        deltas = []
        for worker_index, run in enumerate(runs):
            adapter.sync_checkpoint(run, current)
            start = round_index * 64 + worker_index * 32
            work_unit = WorkUnit(
                f'{codec}-{round_index}-{worker_index}', 'p', 'elastic_delta',
                CheckpointRef(f'checkpoint-{round_index}', round_index,
                              ArtifactRef('base', str(current), current.stat().st_size,
                                          '0' * 64, 'raw_fp32', 0, 1)), round_index,
                DataSlice('synthetic', 'pinned', 'train', start, start + 32,
                          str(start), 0), 2, 0,
                datetime.now(timezone.utc) + timedelta(minutes=1))
            delta = adapter.run_local_steps(run, work_unit, work, codec=codec)
            deltas.append(work / f'{work_unit.work_id}.ctpack')
        output = work / f'{codec}-checkpoint-{round_index + 1}.ctpack'
        output_state = work / f'{codec}-state-{round_index + 1}.ctpack'
        StreamingDeltaAggregator(config).execute(current, state, deltas, output,
                                                 output_state, weights=[32, 32])
        current, state = output, output_state
        losses.append(_loss(output))
    return losses


def test_gate1_same_start_three_way_comparison(tmp_path: Path):
    torch.manual_seed(20261228)
    base = tmp_path / 'checkpoint_0.ctpack'
    initial = TinyTorchAdapter()
    run = initial.prepare(ModelSpec('tiny', 'local'), ComputeIsland('base', 'cpu', {}))
    initial.write_checkpoint(run, base)
    central = _centralized(base, tmp_path)
    raw = _diloco(base, tmp_path, 'raw_fp32')
    int8 = _diloco(base, tmp_path, 'int8_blockwise')
    start = _loss(base)
    assert start > 0
    assert all(cur < start for cur in (central[-1], raw[-1], int8[-1]))
    assert abs(raw[-1] - int8[-1]) < 0.02
    assert max(abs(a - b) for a, b in zip(raw, int8)) < 0.03
    print({'centralized_adamw': central, 'diloco_raw_fp32': raw,
           'diloco_int8_blockwise': int8, 'initial': start})
