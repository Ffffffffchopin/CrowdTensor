"""Outbound inference worker loop shared by the CLI runtime."""
from __future__ import annotations

import asyncio
from datetime import datetime

from ..backends.registry import get_inference_backend
from ..core.contracts import ComputeIsland, InferenceRequest, ModelSpec


def run_inference_worker(client, session_id: str, task: dict, args, *, prepared=None, stop=None) -> None:
    import os
    model_cfg=task.get('model',{})
    spec=ModelSpec(model_cfg.get('id',model_cfg.get('model_id','')),model_cfg.get('revision',''),
                   model_cfg.get('architecture','unknown'),task)
    adapter=get_inference_backend(task.get('inference_backend',task.get('backend','hf_infer')))
    runtime = str(os.environ.get('CROWDTENSOR_RUNTIME', 'cpu')).lower()
    if runtime not in {'cpu', 'cuda'}:
        raise ValueError(f'unknown_runtime:{runtime}')
    # The worker process owns the target accelerator.  Keeping this aligned
    # with the process environment is essential for split draft/target runs;
    # otherwise a target silently falls back to CPU while the host waits on a
    # seemingly healthy outbound worker.
    run=prepared if prepared is not None else adapter.prepare(
        spec,ComputeIsland('worker',runtime,{'device': runtime}))
    decoder = sequence = None
    max_units=max(1,int(getattr(args,'max_units',1))); completed=0; idle=0
    while completed<max_units and not (stop is not None and stop.is_set()):
        response=client.post(f'/v1/sessions/{session_id}/claim_infer')
        response.raise_for_status(); payload=response.json()
        if payload.get('status')!='work':
            idle += 1
            if idle>2000: raise RuntimeError('inference_claim_timeout')
            import time; time.sleep(0.001 if prepared is not None else 0.01); continue
        idle=0; raw=payload['task']
        request=InferenceRequest(raw['request_id'],raw['model'],tuple(raw['messages']),raw['max_tokens'],
                                 raw['temperature'],raw['stream'],raw.get('metadata',{}))
        try:
            if request.metadata.get('kind') == 'verify_draft':
                if not hasattr(adapter, 'verify_draft_compact'):
                    raise RuntimeError('backend_does_not_support_compact_verification')
                latency_ms=float(request.metadata.get('latency_ms', task.get('target_latency_ms', 0)))
                if latency_ms > 0:
                    import time
                    time.sleep(latency_ms / 1000.0)
                prefix = request.metadata.get('prefix_ids', [])
                draft = request.metadata.get('draft_token_ids', [])
                current = request.metadata.get('sequence_id')
                if current and request.temperature == 0 and hasattr(adapter, 'greedy_decoder'):
                    if sequence != current:
                        decoder, sequence = adapter.greedy_decoder(run), current
                    compact = decoder.verify(prefix, draft)
                else:
                    compact = adapter.verify_draft_compact(
                        run, prefix, draft, draft_distributions=request.metadata.get('draft_distributions'),
                        temperature=request.temperature, seed=int(request.metadata.get('seed',0)))
                client.post(f'/v1/sessions/{session_id}/verify_draft',json={
                    'request_id':request.request_id,'accepted_token_ids':list(compact.accepted_token_ids),
                    'accepted_count':compact.accepted_count,'bonus_token_id':compact.bonus_token_id,
                    'rejected_at':compact.rejected_at}).raise_for_status()
                completed += 1
                continue
            if request.metadata.get('kind') == 'speculative_chat' and hasattr(adapter, 'propose_draft') and hasattr(adapter, 'verify_draft_compact'):
                async def emit_speculative():
                    prompt = adapter._prompt(run, request) if hasattr(adapter, '_prompt') else ''
                    tokenizer = getattr(run, 'tokenizer', None)
                    if tokenizer is None:
                        raise RuntimeError('speculative_backend_requires_tokenizer')
                    encoded = tokenizer(prompt, return_tensors='pt')
                    prefix = [int(value) for value in encoded['input_ids'][0].tolist()]
                    output_count = 0; round_trips = 0; proposed = 0; accepted = 0; index = 0
                    k = max(1, int(request.metadata.get('speculative_k', 1)))
                    while output_count < request.max_tokens:
                        proposal = adapter.propose_draft(run, prefix, min(k, request.max_tokens-output_count), request.temperature)
                        draft_ids = list(proposal.token_ids)
                        if not draft_ids:
                            raise RuntimeError('draft_produced_no_tokens')
                        compact = adapter.verify_draft_compact(run, prefix, draft_ids,
                            draft_distributions=proposal.probabilities if request.temperature > 0 else None,
                            temperature=request.temperature, seed=output_count)
                        token_ids = list(compact.accepted_token_ids)[:request.max_tokens-output_count]
                        if not token_ids:
                            raise RuntimeError('target_produced_no_tokens')
                        round_trips += 1; proposed += len(draft_ids); accepted += compact.accepted_count
                        for token_id in token_ids:
                            text = tokenizer.decode([token_id], skip_special_tokens=True)
                            client.post(f'/v1/sessions/{session_id}/heartbeat',json={'task_id':raw['task_id']}).raise_for_status()
                            client.post(f'/v1/sessions/{session_id}/infer_chunk',json={'request_id':request.request_id,
                                'index':index,'token_ids':[int(token_id)],'text':text,
                                'finish_reason':'stop' if token_id == tokenizer.eos_token_id else None}).raise_for_status()
                            index += 1; output_count += 1; prefix.append(int(token_id))
                            if token_id == tokenizer.eos_token_id or output_count >= request.max_tokens:
                                break
                    return round_trips, proposed, accepted
                round_trips, proposed, accepted = asyncio.run(emit_speculative())
                client.post(f'/v1/sessions/{session_id}/infer_complete',json={'request_id':request.request_id,
                    'finish_reason':'stop','metrics':{'wan_round_trips':round_trips,
                    'proposed_tokens':proposed,'accepted_tokens':accepted}}).raise_for_status()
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
            if prepared is not None:
                raise
        completed += 1
