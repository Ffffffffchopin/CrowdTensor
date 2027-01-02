from __future__ import annotations
def run_worker(args):
    import httpx
    import os
    from .invite import decode_invite
    timeout_seconds = float(os.environ.get('CROWDTENSOR_HTTP_TIMEOUT_SECONDS', '300'))
    data=decode_invite(args.invite); c=httpx.Client(base_url=data['url'],headers={'Authorization':f"Bearer {data['token']}"},timeout=timeout_seconds)
    import uuid
    from datetime import datetime
    from pathlib import Path
    from ..backends.registry import get_training_backend
    from ..core.contracts import ArtifactRef, CheckpointRef, ComputeIsland, DataSlice, ModelSpec, WorkUnit
    out=Path(args.work_dir or './crowdtensor-worker'); out.mkdir(parents=True,exist_ok=True)
    runtime = str(os.environ.get('CROWDTENSOR_RUNTIME', 'cpu')).lower()
    if runtime not in {'cpu', 'cuda'}:
        raise ValueError(f'unknown_runtime:{runtime}')
    registration=c.post('/v1/nodes/register',json={
        'island_id':f'worker-{uuid.uuid4().hex[:8]}',
        'runtime':runtime,
        'capabilities':{'device': runtime, 'cuda_visible_devices': os.environ.get('CUDA_VISIBLE_DEVICES', '')},
    }).json()
    sid=registration['session_id']; task=registration.get('task') or {'backend':'torch_tiny'}
    if task.get('mode','train') == 'infer':
        from .inference_worker import run_inference_worker
        return run_inference_worker(c,sid,task,args)
    backend=task.get('backend','torch_tiny'); a=get_training_backend(backend)
    model=task.get('model',{})
    spec=ModelSpec(model.get('id','tiny'),model.get('revision','local'),model.get('architecture','unknown'),task)
    run=a.prepare(spec,ComputeIsland('worker',runtime,registration.get('capabilities',{})));
    max_units=max(1,int(getattr(args,'max_units',1)))
    completed=0; idle=0
    while completed < max_units:
      claim=c.post(f'/v1/sessions/{sid}/claim').json()
      if claim.get('status')!='work':
        if claim.get('status')=='complete': return
        idle += 1
        if idle > 2000: raise RuntimeError('claim_timeout')
        import time; time.sleep(0.01)
        continue
      idle=0
      w=claim['work']; ds=w['data_slice']; base=out/'base.ctpack'
      r=c.get('/v1/artifacts/base'); r.raise_for_status(); base.write_bytes(r.content)
      a.sync_checkpoint(run,base)
      ref=ArtifactRef('base',str(base),base.stat().st_size,'0'*64,'raw_fp32',0,1); cp=CheckpointRef(w['base_checkpoint'],w['base_step'],ref)
      work=WorkUnit(w['work_id'],'p','elastic_delta',cp,w['base_step'],DataSlice(ds['dataset_id'],ds['revision'],ds['shard_id'],ds['start'],ds['end'],ds['cursor'],ds['seed']),w['inner_steps'],w['generation'],datetime.fromisoformat(w['expires_at']))
      delta=a.run_local_steps(run,work,out,codec=args.codec); blob=(out/f'{work.work_id}.ctpack').read_bytes(); aid=delta.artifact.artifact_id
      digest=__import__('hashlib').sha256(blob).hexdigest(); chunk_size=max(256,len(blob)//4)
      c.post('/v1/artifacts/init',json={'artifact_id':aid,'byte_length':len(blob),'sha256':digest,'chunk_size':chunk_size}).raise_for_status()
      total=(len(blob)+chunk_size-1)//chunk_size; attempts={}; uploaded=set()
      while len(uploaded) < total:
       status=c.get(f'/v1/artifacts/{aid}/status'); status.raise_for_status(); uploaded.update(status.json().get('chunks',[]))
       progressed=False
       for index in range(total):
        if index in uploaded: continue
        chunk=blob[index*chunk_size:(index+1)*chunk_size]
        try:
         c.put(f'/v1/artifacts/{aid}/chunks/{index}',content=chunk,headers={'X-Chunk-SHA256':__import__('hashlib').sha256(chunk).hexdigest()}).raise_for_status()
         uploaded.add(index); progressed=True
        except Exception:
         attempts[index]=attempts.get(index,0)+1
         if attempts[index] > 5: raise
         break
       if not progressed:
        import time; time.sleep(.05)
      c.post(f'/v1/artifacts/{aid}/finalize').raise_for_status()
      c.post(f'/v1/sessions/{sid}/submit',json={'work_id':work.work_id,'receipt_id':work.work_id,'artifact':{'artifact_id':aid},'metrics':{'loss_start':delta.loss_start,'loss_end':delta.loss_end,'grad_norm':delta.grad_norm,'samples_processed':delta.samples_processed}}).raise_for_status()
      completed += 1
