"""Outbound inference worker loop shared by the CLI runtime."""
from __future__ import annotations

import asyncio
from datetime import datetime

from ..backends.registry import get_inference_backend
from ..core.contracts import ComputeIsland, InferenceRequest, ModelSpec


def run_inference_worker(client, session_id: str, task: dict, args) -> None:
    model_cfg=task.get('model',{})
    spec=ModelSpec(model_cfg.get('id',model_cfg.get('model_id','')),model_cfg.get('revision',''),
                   model_cfg.get('architecture','unknown'),task)
    adapter=get_inference_backend(task.get('inference_backend',task.get('backend','hf_infer')))
    run=adapter.prepare(spec,ComputeIsland('worker','cpu',{}))
    max_units=max(1,int(getattr(args,'max_units',1))); completed=0; idle=0
    while completed<max_units:
        response=client.post(f'/v1/sessions/{session_id}/claim_infer')
        response.raise_for_status(); payload=response.json()
        if payload.get('status')!='work':
            idle += 1
            if idle>2000: raise RuntimeError('inference_claim_timeout')
            import time; time.sleep(0.01); continue
        idle=0; raw=payload['task']
        request=InferenceRequest(raw['request_id'],raw['model'],tuple(raw['messages']),raw['max_tokens'],
                                 raw['temperature'],raw['stream'],raw.get('metadata',{}))
        try:
            if request.metadata.get('kind') == 'verify_draft':
                if not hasattr(adapter, 'verify_draft_compact'):
                    raise RuntimeError('backend_does_not_support_compact_verification')
                compact=adapter.verify_draft_compact(
                    run, request.metadata.get('prefix_ids',[]), request.metadata.get('draft_token_ids',[]),
                    draft_distributions=request.metadata.get('draft_distributions'),
                    temperature=request.temperature, seed=int(request.metadata.get('seed',0)))
                client.post(f'/v1/sessions/{session_id}/verify_draft',json={
                    'request_id':request.request_id,'accepted_token_ids':list(compact.accepted_token_ids),
                    'accepted_count':compact.accepted_count,'bonus_token_id':compact.bonus_token_id,
                    'rejected_at':compact.rejected_at}).raise_for_status()
                completed += 1
                continue
            async def emit():
                index=0
                async for chunk in adapter.stream_generate(run,request):
                    client.post(f'/v1/sessions/{session_id}/heartbeat',json={'task_id':raw['task_id']}).raise_for_status()
                    client.post(f'/v1/sessions/{session_id}/infer_chunk',json={'request_id':request.request_id,
                        'index':index,'token_ids':list(chunk.token_ids),'text':chunk.text,
                        'finish_reason':chunk.finish_reason}).raise_for_status()
                    index += 1
            asyncio.run(emit())
            client.post(f'/v1/sessions/{session_id}/infer_complete',json={'request_id':request.request_id,
                'finish_reason':'stop'}).raise_for_status()
        except Exception as exc:
            client.post(f'/v1/sessions/{session_id}/infer_fail',json={'request_id':request.request_id,
                'error':type(exc).__name__+':'+str(exc)[:200]}).raise_for_status()
        completed += 1
