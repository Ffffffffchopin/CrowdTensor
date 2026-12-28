"""Gate 2: real HTTP artifact recovery and lease handoff on a weak link."""
from __future__ import annotations

import hashlib
import time
from datetime import datetime, timedelta, timezone

import numpy as np
import torch
from fastapi.testclient import TestClient

from crowdtensor.aggregation import CTPackReader, CTPackWriter
from crowdtensor.backends.torch_tiny import TinyMLP, TinyTorchAdapter
from crowdtensor.core.contracts import (ArtifactRef, CheckpointRef, ComputeIsland,
                                        DataSlice, DeltaSyncConfig, ModelSpec,
                                        WorkUnit)
from crowdtensor.transport.chaos import ChaosTransport
from crowdtensor.transport.http_client import HttpArtifactClient
from crowdtensor.transport.http_server import HttpTransportServer


def _base(tmp_path):
    adapter = TinyTorchAdapter()
    run = adapter.prepare(ModelSpec('tiny', 'local'), ComputeIsland('host', 'cpu', {}))
    base = tmp_path / 'base.ctpack'
    adapter.write_checkpoint(run, base)
    return base


def test_gate2_artifact_resume_and_idempotence(tmp_path):
    base = _base(tmp_path)
    server = HttpTransportServer(tmp_path / 'store', 'secret', base)
    client = TestClient(server.app)
    headers = {'Authorization': 'Bearer secret'}
    payload = b'x' * 4096 + b'y' * 173
    digest = hashlib.sha256(payload).hexdigest()
    aid = 'chaos-artifact'
    client.post('/v1/artifacts/init', json={'artifact_id': aid, 'byte_length': len(payload),
                 'sha256': digest, 'chunk_size': 1024}, headers=headers).raise_for_status()
    transport = ChaosTransport(client, latency_ms=150, bandwidth_bytes_per_second=100_000,
                               fail_chunk_once=1)
    for index in range(5):
        chunk = payload[index * 1024:(index + 1) * 1024]
        try:
            response = transport.put_chunk(f'/v1/artifacts/{aid}/chunks/{index}', index,
                                           chunk, headers={**headers, 'X-Chunk-SHA256': hashlib.sha256(chunk).hexdigest()})
            response.raise_for_status()
        except ConnectionError:
            pass
    received = client.get(f'/v1/artifacts/{aid}/status', headers=headers).json()['chunks']
    assert received == [0, 2, 3, 4]
    chunk = payload[1024:2048]
    response = transport.put_chunk(f'/v1/artifacts/{aid}/chunks/1', 1, chunk,
                                   headers={**headers, 'X-Chunk-SHA256': hashlib.sha256(chunk).hexdigest()})
    response.raise_for_status()
    # Repeating an already durable chunk is idempotent and does not rewrite it.
    client.put(f'/v1/artifacts/{aid}/chunks/1', content=chunk,
               headers={**headers, 'X-Chunk-SHA256': hashlib.sha256(chunk).hexdigest()}).raise_for_status()
    assert server.artifacts.chunk_receives[(aid, 1)] == 1
    client.post(f'/v1/artifacts/{aid}/finalize', headers=headers).raise_for_status()
    downloaded = client.get(f'/v1/artifacts/{aid}', headers=headers).content
    assert hashlib.sha256(downloaded).hexdigest() == digest
    assert transport.latency_ms == 150 and transport.chunk_attempts[1] == 2


def test_gate2_lease_reclaim_exact_slice_and_dynamic_join(tmp_path):
    base = _base(tmp_path)
    server = HttpTransportServer(tmp_path / 'store', 'secret', base, lease_seconds=0,
                                 expected_workers=1,
                                 config=DeltaSyncConfig('decoupled_diloco', max_staleness=1,
                                                        staleness_decay=.5))
    client = TestClient(server.app)
    headers = {'Authorization': 'Bearer secret'}
    a = client.post('/v1/nodes/register', json={'island_id': 'A', 'runtime': 'cpu'}, headers=headers).json()['session_id']
    b = client.post('/v1/nodes/register', json={'island_id': 'B', 'runtime': 'cpu'}, headers=headers).json()['session_id']
    first = client.post(f'/v1/sessions/{a}/claim', headers=headers).json()['work']
    assert first['data_slice']['start'] == 0
    time.sleep(.01)
    replacement = client.post(f'/v1/sessions/{b}/claim', headers=headers).json()['work']
    assert (replacement['data_slice']['start'], replacement['data_slice']['end']) == (first['data_slice']['start'], first['data_slice']['end'])
    # A real artifact is submitted by B. It advances the lineage after the
    # exact recovered slice is completed.
    adapter = TinyTorchAdapter(); run = adapter.prepare(ModelSpec('tiny', 'local'), ComputeIsland('B', 'cpu', {}))
    local = tmp_path / 'worker'; local.mkdir(); cp = local / 'base.ctpack'; cp.write_bytes(base.read_bytes())
    work = WorkUnit(replacement['work_id'], 'p', 'elastic_delta', CheckpointRef('c0', 0, ArtifactRef('base', str(cp), cp.stat().st_size, '0'*64, 'raw_fp32', 0, 1)), 0,
                    DataSlice('synthetic', 'pinned', 'train', replacement['data_slice']['start'], replacement['data_slice']['end'], replacement['data_slice']['cursor'], replacement['data_slice']['seed']), replacement['inner_steps'], replacement['generation'], datetime.fromisoformat(replacement['expires_at']))
    delta = adapter.run_local_steps(run, work, local, codec='raw_fp32')
    blob = (local / f'{work.work_id}.ctpack').read_bytes(); aid = delta.artifact.artifact_id; digest = hashlib.sha256(blob).hexdigest()
    client.post('/v1/artifacts/init', json={'artifact_id': aid, 'byte_length': len(blob), 'sha256': digest, 'chunk_size': len(blob)}, headers=headers).raise_for_status()
    client.put(f'/v1/artifacts/{aid}/chunks/0', content=blob, headers={**headers, 'X-Chunk-SHA256': digest}).raise_for_status()
    client.post(f'/v1/artifacts/{aid}/finalize', headers=headers).raise_for_status()
    accepted = client.post(f'/v1/sessions/{b}/submit', json={'work_id': work.work_id, 'receipt_id': 'b1', 'artifact': {'artifact_id': aid}, 'metrics': {'samples_processed': 32}}, headers=headers)
    assert accepted.status_code == 200 and server.controller.current_step == 1
    duplicate = client.post(f'/v1/sessions/{b}/submit', json={'work_id': work.work_id, 'receipt_id': 'b1', 'artifact': {'artifact_id': aid}}, headers=headers)
    assert duplicate.status_code == 409


def test_gate2_stale_rejection_does_not_touch_lineage(tmp_path):
    base = _base(tmp_path)
    server = HttpTransportServer(tmp_path / 'store', 'secret', base, lease_seconds=60,
                                 expected_workers=1, config=DeltaSyncConfig('decoupled_diloco', max_staleness=0))
    client = TestClient(server.app); headers = {'Authorization': 'Bearer secret'}
    sid = client.post('/v1/nodes/register', json={'island_id': 'stale', 'runtime': 'cpu'}, headers=headers).json()['session_id']
    item = client.post(f'/v1/sessions/{sid}/claim', headers=headers).json()['work']
    # Move the controller forward without accepting this lease, then submit a
    # real artifact. The stale result must be rejected before aggregation.
    server.controller.current_step = 2
    aid = 'stale-artifact'; payload = b'stale'; digest = hashlib.sha256(payload).hexdigest()
    client.post('/v1/artifacts/init', json={'artifact_id': aid, 'byte_length': len(payload), 'sha256': digest, 'chunk_size': len(payload)}, headers=headers).raise_for_status()
    client.put(f'/v1/artifacts/{aid}/chunks/0', content=payload, headers={**headers, 'X-Chunk-SHA256': digest}).raise_for_status()
    client.post(f'/v1/artifacts/{aid}/finalize', headers=headers).raise_for_status()
    rejected = client.post(f'/v1/sessions/{sid}/submit', json={'work_id': item['work_id'], 'receipt_id': 'stale', 'artifact': {'artifact_id': aid}}, headers=headers)
    assert rejected.status_code == 409 and server.controller.current_step == 2 and len(server.lineage._items) == 1


def test_gate2_legal_stale_and_mid_run_worker_join(tmp_path):
    base = _base(tmp_path)
    server = HttpTransportServer(tmp_path / 'store', 'secret', base, lease_seconds=60,
                                 expected_workers=1,
                                 config=DeltaSyncConfig('decoupled_diloco', max_staleness=1,
                                                        staleness_decay=.5))
    client = TestClient(server.app); headers = {'Authorization': 'Bearer secret'}
    first_sid = client.post('/v1/nodes/register', json={'island_id': 'first', 'runtime': 'cpu'}, headers=headers).json()['session_id']
    first = client.post(f'/v1/sessions/{first_sid}/claim', headers=headers).json()['work']
    adapter = TinyTorchAdapter(); run = adapter.prepare(ModelSpec('tiny', 'local'), ComputeIsland('first', 'cpu', {}))
    local = tmp_path / 'first'; local.mkdir(); checkpoint = local / 'base.ctpack'; checkpoint.write_bytes(base.read_bytes())
    data = first['data_slice']; work = WorkUnit(first['work_id'], 'p', 'elastic_delta', CheckpointRef('c0', 0, ArtifactRef('base', str(checkpoint), checkpoint.stat().st_size, '0'*64, 'raw_fp32', 0, 1)), 0,
        DataSlice('synthetic', 'pinned', 'train', data['start'], data['end'], data['cursor'], data['seed']), first['inner_steps'], first['generation'], datetime.fromisoformat(first['expires_at']))
    delta = adapter.run_local_steps(run, work, local, codec='raw_fp32'); blob = (local / f'{work.work_id}.ctpack').read_bytes(); aid = delta.artifact.artifact_id; digest = hashlib.sha256(blob).hexdigest()
    client.post('/v1/artifacts/init', json={'artifact_id': aid, 'byte_length': len(blob), 'sha256': digest, 'chunk_size': len(blob)}, headers=headers).raise_for_status()
    client.put(f'/v1/artifacts/{aid}/chunks/0', content=blob, headers={**headers, 'X-Chunk-SHA256': digest}).raise_for_status(); client.post(f'/v1/artifacts/{aid}/finalize', headers=headers).raise_for_status()
    # The result is one global step behind the current checkpoint, but within
    # max_staleness and therefore accepted with decay 0.5.
    server.controller.current_step = 1
    accepted = client.post(f'/v1/sessions/{first_sid}/submit', json={'work_id': work.work_id, 'receipt_id': 'legal-stale', 'artifact': {'artifact_id': aid}, 'metrics': {'samples_processed': 32}}, headers=headers)
    assert accepted.status_code == 200
    status = client.get('/v1/project/status', headers=headers).json()
    assert status['accepted_stale'] == 1 and status['accepted_stale_weight'] == 16.0

    # A new participant joins after step 1 and receives the current base step.
    new_sid = client.post('/v1/nodes/register', json={'island_id': 'worker-c', 'runtime': 'cpu'}, headers=headers).json()['session_id']
    joined = client.post(f'/v1/sessions/{new_sid}/claim', headers=headers).json()['work']
    assert joined['base_step'] == server.controller.current_step
    assert joined['base_checkpoint'] == f"checkpoint-{server.controller.current_step}"


def _eval_loss(path):
    model = TinyMLP()
    reader = CTPackReader(path)
    model.load_state_dict({key: torch.from_numpy(reader.read_tensor(key)) for key in reader.list_keys()})
    generator = torch.Generator().manual_seed(999)
    x = torch.randn(256, 8, generator=generator)
    y = (x[:, 0:1] ** 2 - x[:, 1:2] + 0.25 * x[:, 2:3]).float()
    with torch.no_grad():
        return float(torch.nn.functional.mse_loss(model(x), y))


def test_gate2_combined_http_chaos_converges(tmp_path):
    base = _base(tmp_path)
    server = HttpTransportServer(tmp_path / 'store', 'secret', base, expected_workers=1,
                                 config=DeltaSyncConfig('decoupled_diloco', max_staleness=1,
                                                        staleness_decay=.5))
    client = TestClient(server.app); headers = {'Authorization': 'Bearer secret'}
    first_sid = client.post('/v1/nodes/register', json={'island_id': 'first', 'runtime': 'cpu'}, headers=headers).json()['session_id']
    losses = [_eval_loss(base)]
    current = base
    for round_index in range(3):
        sid = first_sid
        if round_index == 1:
            sid = client.post('/v1/nodes/register', json={'island_id': 'worker-c', 'runtime': 'cpu'}, headers=headers).json()['session_id']
        item = client.post(f'/v1/sessions/{sid}/claim', headers=headers).json()['work']
        adapter = TinyTorchAdapter(); run = adapter.prepare(ModelSpec('tiny', 'local'), ComputeIsland(sid, 'cpu', {}))
        local = tmp_path / f'combined-{round_index}'; local.mkdir(); checkpoint = local / 'base.ctpack'; checkpoint.write_bytes(current.read_bytes())
        adapter.sync_checkpoint(run, checkpoint)
        ds = item['data_slice']
        work = WorkUnit(item['work_id'], 'p', 'elastic_delta', CheckpointRef(item['base_checkpoint'], item['base_step'], ArtifactRef('base', str(checkpoint), checkpoint.stat().st_size, '0'*64, 'raw_fp32', 0, 1)), item['base_step'], DataSlice('synthetic', 'pinned', 'train', ds['start'], ds['end'], ds['cursor'], ds['seed']), item['inner_steps'], item['generation'], datetime.fromisoformat(item['expires_at']))
        delta = adapter.run_local_steps(run, work, local, codec='int8_blockwise')
        blob = (local / f'{work.work_id}.ctpack').read_bytes(); aid = delta.artifact.artifact_id; digest = hashlib.sha256(blob).hexdigest(); chunk_size = 256
        client.post('/v1/artifacts/init', json={'artifact_id': aid, 'byte_length': len(blob), 'sha256': digest, 'chunk_size': chunk_size}, headers=headers).raise_for_status()
        transport = ChaosTransport(client, latency_ms=150, bandwidth_bytes_per_second=100_000, fail_chunk_once=1)
        total = (len(blob) + chunk_size - 1) // chunk_size
        for index in range(total):
            chunk = blob[index * chunk_size:(index + 1) * chunk_size]
            try:
                response = transport.put_chunk(f'/v1/artifacts/{aid}/chunks/{index}', index, chunk, headers={**headers, 'X-Chunk-SHA256': hashlib.sha256(chunk).hexdigest()})
                response.raise_for_status()
            except ConnectionError:
                pass
        # Resume exactly the missing part after the injected disconnect.
        received = set(client.get(f'/v1/artifacts/{aid}/status', headers=headers).json()['chunks'])
        for index in range(total):
            if index in received:
                continue
            chunk = blob[index * chunk_size:(index + 1) * chunk_size]
            response = transport.put_chunk(f'/v1/artifacts/{aid}/chunks/{index}', index, chunk, headers={**headers, 'X-Chunk-SHA256': hashlib.sha256(chunk).hexdigest()})
            response.raise_for_status()
        client.post(f'/v1/artifacts/{aid}/finalize', headers=headers).raise_for_status()
        accepted = client.post(f'/v1/sessions/{sid}/submit', json={'work_id': work.work_id, 'receipt_id': f'combined-{round_index}', 'artifact': {'artifact_id': aid}, 'metrics': {'samples_processed': 32, 'loss_start': delta.loss_start, 'loss_end': delta.loss_end}}, headers=headers)
        assert accepted.status_code == 200
        current = server.checkpoint_path
        losses.append(_eval_loss(current))
    status = client.get('/v1/project/status', headers=headers).json()
    print({'losses': losses, 'latency_ms': 150, 'bandwidth_bytes_per_second': 100_000,
           'chunk_attempts': transport.chunk_attempts, 'lineage_length': status['lineage_length']})
    assert status['step'] == 3 and status['lineage_length'] == 4
    assert status['accepted_stale'] == 0 and min(losses[1:]) < losses[0] * .9
