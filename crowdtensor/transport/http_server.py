"""FastAPI HTTP transport surface; all large payloads stay in ArtifactPlane."""
from __future__ import annotations
import hashlib, json, os, threading, functools
from fastapi import FastAPI, Header, HTTPException, Request, Response
from .local import LocalFilesystemArtifactPlane
from ..core.controller import Controller
from ..core.contracts import (DeltaSyncConfig, ArtifactRef, CheckpointRef,
                              CompactVerifyResponse, ComputeIsland, InferenceRequest,
                              ModelSpec, TokenChunk)
from ..core.inference import InferenceScheduler
from ..core.lineage import Lineage
from ..aggregation.streaming_aggregator import StreamingDeltaAggregator
from pathlib import Path
from datetime import datetime, timezone
class HttpTransportServer:
 def __init__(self, root, invite_token, checkpoint_path=None, *, max_rounds=0, expected_workers=1, config=None, lease_seconds=300):
  self.token=invite_token; self.artifacts=LocalFilesystemArtifactPlane(root); self.sessions={}; self.workers={}; self.pending=[]
  self.checkpoint_path=Path(checkpoint_path) if checkpoint_path else None; self.controller=Controller(config or DeltaSyncConfig(), lease_seconds=lease_seconds)
  self.max_rounds=max_rounds; self.expected_workers=expected_workers; self.runtime=None; self._lock=threading.RLock()
  self.lineage=Lineage(self.artifacts.root/'lineage.json')
  if self.checkpoint_path and not self.lineage.latest:
   data=self.checkpoint_path.read_bytes()
   self.lineage.append(CheckpointRef('checkpoint-0',0,ArtifactRef('base',str(self.checkpoint_path),len(data),hashlib.sha256(data).hexdigest(),'raw_fp32',0,1)))
  self._round_results={}; self._claimed_by_step={}; self._claimed_sessions={}; self._receipts=set(); self._active_by_session={}; self._claimed_slices=[]; self.accepted_stale=0; self.rejected_stale=0; self.accepted_stale_weight=0.0; self.received=0; self.rejected=0; self.initial_loss=None; self.last_loss=None; self.task_config={}; self.inference=InferenceScheduler(lease_seconds=lease_seconds); self.inference_metrics={'wan_round_trips':0,'proposed_tokens':0,'accepted_tokens':0,'fallback_count':0,'verify_response_bytes':0}; self._draft_adapter=None; self._draft_run=None
  self.app=FastAPI(title='CrowdTensor transport v0.1'); self._routes()
 def _locked(self, function):
  @functools.wraps(function)
  async def wrapper(*args, **kwargs):
   with self._lock:
    return await function(*args, **kwargs)
  return wrapper
 def save_state(self):
  self.controller.save_state(self.artifacts.root/'session_state.json')
  state=json.loads((self.artifacts.root/'session_state.json').read_text())
  state['lineage_length']=len(self.lineage._items)
  state['claimed_slices']=self._claimed_slices
  state['server_receipts']=sorted(self._receipts)
  target=self.artifacts.root/'session_state.json'; temporary=target.with_suffix('.json.tmp')
  temporary.write_text(json.dumps(state,sort_keys=True)); os.replace(temporary,target)
 def _auth(self, authorization):
  if authorization != f'Bearer {self.token}': raise HTTPException(401,'invalid_token')
 def _split_enabled(self):
  return bool((self.task_config.get('speculative_k', 0) or self.task_config.get('split_lockstep'))
              and self.task_config.get('draft_model'))
 def _prepare_draft(self):
  if self._draft_adapter is not None: return self._draft_adapter, self._draft_run
  from ..backends.registry import get_inference_backend
  draft_cfg=self.task_config.get('draft_model',{})
  if not isinstance(draft_cfg,dict): draft_cfg={'id':draft_cfg}
  metadata=dict(self.task_config); metadata.update(draft_cfg)
  if self.task_config.get('draft_tokenizer_path'):
   metadata['tokenizer_path']=self.task_config['draft_tokenizer_path']
  model_id=str(draft_cfg.get('id',draft_cfg.get('model_id','')))
  spec=ModelSpec(model_id,str(draft_cfg.get('revision','')),str(draft_cfg.get('architecture','unknown')),metadata)
  self._draft_adapter=get_inference_backend(str(self.task_config.get('draft_backend','hf_infer')))
  self._draft_run=self._draft_adapter.prepare(spec,ComputeIsland('host-draft','cpu',{}))
  return self._draft_adapter,self._draft_run
 async def _split_verify(self, parent_id, prefix_ids, draft_ids, distributions, temperature):
  request_id=(
   f'{parent_id}-verify-'
   f'{hashlib.sha256(os.urandom(16)).hexdigest()[:20]}'
  )
  verify_request=InferenceRequest(request_id,'target',(),1,float(temperature),False,{
   'kind':'verify_draft','sequence_id':parent_id,'prefix_ids':[int(x) for x in prefix_ids],
   'draft_token_ids':[int(x) for x in draft_ids],
   'draft_distributions':distributions,'seed':len(prefix_ids)})
  with self._lock: self.inference.submit(verify_request)
  deadline=__import__('time').monotonic()+float(self.task_config.get('inference_timeout',120))
  while __import__('time').monotonic()<deadline:
   with self._lock:
    self.inference.reap(); result=self.inference.get_result(request_id)
   if result is not None and result.compact is not None:
    wire={'request_id':request_id,'accepted_token_ids':list(result.compact.accepted_token_ids),
          'accepted_count':result.compact.accepted_count,'bonus_token_id':result.compact.bonus_token_id,
          'rejected_at':result.compact.rejected_at}
    self.inference_metrics['wan_round_trips'] += 1
    self.inference_metrics['proposed_tokens'] += len(draft_ids)
    self.inference_metrics['accepted_tokens'] += result.compact.accepted_count
    self.inference_metrics['verify_response_bytes'] += len(json.dumps(wire,separators=(',',':')).encode())
    return result.compact
   await __import__('asyncio').sleep(0.001)
  self.inference_metrics['fallback_count'] += 1
  return None
 async def _split_tokens(self, request):
  try:
   adapter,run=self._prepare_draft()
   prompt=adapter._prompt(run,request) if hasattr(adapter,'_prompt') else ''
   tokenizer=run.tokenizer
   encoded=tokenizer(prompt,return_tensors='pt')
   prefix=[int(x) for x in encoded['input_ids'][0].tolist()]
   output=0; k=max(0,int(self.task_config.get('speculative_k',1)))
   greedy=adapter.greedy_decoder(run) if request.temperature==0 and hasattr(adapter,'greedy_decoder') else None
   while output < request.max_tokens:
    count=min(k,request.max_tokens-output)
    distributions=None
    if greedy is not None:
     draft_ids=greedy.propose(prefix,count)
    else:
     proposal=adapter.propose_draft(run,prefix,count,request.temperature)
     draft_ids=list(proposal.token_ids)
     if request.temperature>0: distributions=proposal.probabilities
    compact=await self._split_verify(request.request_id,prefix,draft_ids,distributions,request.temperature)
    if compact is None: return
    token_ids=list(compact.accepted_token_ids)[:request.max_tokens-output]
    if not token_ids: return
    for token_id in token_ids:
     text=tokenizer.decode([int(token_id)],skip_special_tokens=True)
     yield int(token_id),text
     prefix.append(int(token_id)); output += 1
     if output >= request.max_tokens: return
     if token_id == tokenizer.eos_token_id and not self.task_config.get('ignore_eos',False): return
  except Exception:
   self.inference_metrics['fallback_count'] += 1
   return
 def _routes(self):
  @self.app.post('/v1/nodes/register')
  @self._locked
  async def register(body: dict, authorization: str|None=Header(default=None)):
   self._auth(authorization); sid=hashlib.sha256(json.dumps(body,sort_keys=True).encode()).hexdigest()[:24]; self.sessions[sid]=body; self.workers[sid]=body.get('island_id',sid); self.inference.register_worker(self.workers[sid],body,datetime.now(timezone.utc)); return {'session_id':sid,'task':self.task_config}
  @self.app.post('/v1/sessions/{sid}/heartbeat')
  @self._locked
  async def heartbeat(sid, body: dict|None=None, authorization: str|None=Header(default=None)):
   self._auth(authorization)
   if sid not in self.sessions: raise HTTPException(404,'unknown_session')
   if body and body.get('work_id'):
    try: self.controller.heartbeat(self.workers[sid], body['work_id'])
    except (KeyError, ValueError) as exc: raise HTTPException(409,str(exc))
   if body and body.get('task_id'):
    try: self.inference.heartbeat(self.workers[sid], body['task_id'])
    except (KeyError, ValueError) as exc: raise HTTPException(409,str(exc))
   self.inference.heartbeat_worker(self.workers[sid])
   return {'ok':True}
  @self.app.get('/v1/models')
  async def models():
   model=self.task_config.get('model',{}) if isinstance(self.task_config,dict) else {}
   model_id=model.get('id',model.get('model_id','crowdtensor-inference')) if isinstance(model,dict) else str(model)
   return {'object':'list','data':[{'id':model_id,'object':'model','owned_by':'crowdtensor'}]}
  @self.app.post('/v1/sessions/{sid}/claim_infer')
  @self._locked
  async def claim_infer(sid, authorization: str|None=Header(default=None)):
   self._auth(authorization)
   if sid not in self.sessions: raise HTTPException(404,'unknown_session')
   task=self.inference.claim(self.workers[sid])
   if task is None: return {'task':None,'status':'no_work'}
   request=task.request
   return {'status':'work','task':{'task_id':task.task_id,'attempt':task.attempt,
          'expires_at':task.expires_at.isoformat(),'request_id':request.request_id,
          'model':request.model,'messages':[dict(x) for x in request.messages],
          'max_tokens':request.max_tokens,'temperature':request.temperature,
          'stream':request.stream,'metadata':dict(request.metadata)}}
  @self.app.post('/v1/sessions/{sid}/infer_chunk')
  @self._locked
  async def infer_chunk(sid, body: dict, authorization: str|None=Header(default=None)):
   self._auth(authorization)
   if sid not in self.sessions: raise HTTPException(404,'unknown_session')
   try:
    self.inference.push_chunk(self.workers[sid], TokenChunk(body['request_id'], int(body['index']),
      tuple(int(x) for x in body.get('token_ids',[])), body.get('text'), body.get('finish_reason')))
   except (KeyError, ValueError) as exc: raise HTTPException(409,str(exc))
   return {'ok':True}
  @self.app.post('/v1/sessions/{sid}/infer_complete')
  @self._locked
  async def infer_complete(sid, body: dict, authorization: str|None=Header(default=None)):
   self._auth(authorization)
   if sid not in self.sessions: raise HTTPException(404,'unknown_session')
   try: result=self.inference.complete(self.workers[sid], body['request_id'], body.get('finish_reason','stop'))
   except (KeyError, ValueError) as exc: raise HTTPException(409,str(exc))
   for key in ('wan_round_trips','proposed_tokens','accepted_tokens'):
    if key in body.get('metrics',{}):
     self.inference_metrics[key] += int(body['metrics'][key])
   if body.get('metrics',{}).get('proposed_tokens'):
    proposed=int(body['metrics']['proposed_tokens']); accepted=int(body['metrics'].get('accepted_tokens',0))
    self.inference_metrics['acceptance_rate']=accepted/proposed if proposed else 0.0
   return {'ok':True,'chunks':len(result.chunks)}
  @self.app.post('/v1/sessions/{sid}/verify_draft')
  @self._locked
  async def verify_draft(sid, body: dict, authorization: str|None=Header(default=None)):
   self._auth(authorization)
   if sid not in self.sessions: raise HTTPException(404,'unknown_session')
   try:
    result=self.inference.complete_compact(self.workers[sid],body['request_id'],CompactVerifyResponse(
      tuple(int(x) for x in body.get('accepted_token_ids',[])),int(body.get('accepted_count',0)),
      body.get('bonus_token_id'),body.get('rejected_at')))
   except (KeyError, ValueError) as exc: raise HTTPException(409,str(exc))
   return {'ok':True,'accepted_token_ids':list(result.compact.accepted_token_ids),
           'accepted_count':result.compact.accepted_count,'bonus_token_id':result.compact.bonus_token_id,
           'rejected_at':result.compact.rejected_at}
  @self.app.post('/v1/sessions/{sid}/infer_fail')
  @self._locked
  async def infer_fail(sid, body: dict, authorization: str|None=Header(default=None)):
   self._auth(authorization)
   if sid not in self.sessions: raise HTTPException(404,'unknown_session')
   try: self.inference.fail(self.workers[sid], body['request_id'], body.get('error','worker_failure'))
   except (KeyError, ValueError) as exc: raise HTTPException(409,str(exc))
   return {'ok':True,'requeued':True}
  @self.app.post('/v1/chat/completions')
  async def chat_completions(body: dict, request: Request):
   messages=tuple({'role':str(item.get('role','user')),'content':str(item.get('content',''))}
                  for item in body.get('messages',[]))
   if not messages: raise HTTPException(400,'messages_required')
   request_id=str(body.get('request_id') or f"chatcmpl-{hashlib.sha256(os.urandom(16)).hexdigest()[:20]}")
   metadata={}
   speculative_k=max(0,int(self.task_config.get('speculative_k',0)))
   if speculative_k:
    metadata={'kind':'speculative_chat','speculative_k':speculative_k}
   infer_request=InferenceRequest(request_id,str(body.get('model','')) or 'crowdtensor-inference',messages,
       max(1,min(int(body.get('max_tokens',16)),4096)),float(body.get('temperature',0.0)),bool(body.get('stream',False)),metadata)
   if infer_request.stream and self._split_enabled():
    from fastapi.responses import StreamingResponse
    async def split_events():
     emitted=False
     async for token_id,text in self._split_tokens(infer_request):
      emitted=True
      payload={'id':request_id,'object':'chat.completion.chunk','model':infer_request.model,
               'token_ids':[int(token_id)],
               'choices':[{'index':0,'delta':{'content':text},'finish_reason':None}]}
      yield 'data: '+json.dumps(payload,separators=(',',':'))+'\n\n'
     if emitted:
      finish={'id':request_id,'object':'chat.completion.chunk','model':infer_request.model,
              'choices':[{'index':0,'delta':{},'finish_reason':'stop'}]}
      yield 'data: '+json.dumps(finish,separators=(',',':'))+'\n\n'; yield 'data: [DONE]\n\n'; return
     self.inference_metrics['fallback_count'] += 1
     fallback=InferenceRequest(request_id,infer_request.model,infer_request.messages,
       infer_request.max_tokens,infer_request.temperature,True,{})
     with self._lock: self.inference.submit(fallback)
     deadline=__import__('time').monotonic()+float(self.task_config.get('inference_timeout',120))
     next_index=0
     while __import__('time').monotonic()<deadline:
      with self._lock:
       self.inference.reap(); result=self.inference.get_result(request_id)
       chunks=self.inference.get_chunks(request_id)
      while next_index < len(chunks):
       chunk=chunks[next_index]; next_index += 1
       payload={'id':request_id,'object':'chat.completion.chunk','model':infer_request.model,
                'choices':[{'index':0,'delta':({'content':chunk.text} if chunk.text else {}),
                            'finish_reason':chunk.finish_reason}]}
       yield 'data: '+json.dumps(payload,separators=(',',':'))+'\n\n'
      if result is not None:
       finish={'id':request_id,'object':'chat.completion.chunk','model':infer_request.model,
               'choices':[{'index':0,'delta':{},'finish_reason':result.finish_reason}]}
       yield 'data: '+json.dumps(finish,separators=(',',':'))+'\n\n'; yield 'data: [DONE]\n\n'; return
      await __import__('asyncio').sleep(0.01)
     yield 'data: '+json.dumps({'error':{'message':'inference_timeout','type':'timeout'}})+'\n\n'
    return StreamingResponse(split_events(),media_type='text/event-stream',headers={'Cache-Control':'no-cache'})
   with self._lock:
    self.inference.submit(infer_request)
   async def wait_result():
    deadline=__import__('time').monotonic()+float(self.task_config.get('inference_timeout',120))
    while __import__('time').monotonic()<deadline:
     with self._lock:
      self.inference.reap()
      result=self.inference.get_result(request_id)
     if result is not None: return result
     await __import__('asyncio').sleep(0.01)
    raise HTTPException(504,'inference_timeout')
   if not infer_request.stream:
    result=await wait_result()
    text=''.join(chunk.text or '' for chunk in result.chunks)
    return {'id':request_id,'object':'chat.completion','model':infer_request.model,
            'choices':[{'index':0,'message':{'role':'assistant','content':text},'finish_reason':result.finish_reason}],
            'usage':{'prompt_tokens':0,'completion_tokens':len(result.chunks),'total_tokens':len(result.chunks)}}
   from fastapi.responses import StreamingResponse
   async def events():
    next_index=0; observed_attempt=0; deadline=__import__('time').monotonic()+float(self.task_config.get('inference_timeout',120))
    while __import__('time').monotonic()<deadline:
     with self._lock:
      self.inference.reap(); result=self.inference.get_result(request_id); chunks=self.inference.get_chunks(request_id)
      task=self.inference.tasks.get(request_id)
      if task is not None and task.attempt != observed_attempt:
       observed_attempt=task.attempt; next_index=0
     while next_index<len(chunks):
      chunk=chunks[next_index]; next_index+=1
      payload={'id':request_id,'object':'chat.completion.chunk','model':infer_request.model,
               'choices':[{'index':0,'delta':({'content':chunk.text} if chunk.text else {}),
                           'finish_reason':chunk.finish_reason}]}
      yield 'data: '+json.dumps(payload,separators=(',',':'))+'\n\n'
     if result is not None:
      finish={'id':request_id,'object':'chat.completion.chunk','model':infer_request.model,
              'choices':[{'index':0,'delta':{},'finish_reason':result.finish_reason}]}
      yield 'data: '+json.dumps(finish,separators=(',',':'))+'\n\n'; yield 'data: [DONE]\n\n'; return
     await __import__('asyncio').sleep(0.01)
    yield 'data: '+json.dumps({'error':{'message':'inference_timeout','type':'timeout'}})+'\n\n'
   return StreamingResponse(events(),media_type='text/event-stream',headers={'Cache-Control':'no-cache'})
  @self.app.post('/v1/speculative/verify')
  async def speculative_verify(body: dict, authorization: str|None=Header(default=None)):
   self._auth(authorization)
   draft_vocab=body.get('draft_vocab_size'); target_vocab=body.get('target_vocab_size')
   if draft_vocab is not None and target_vocab is not None and int(draft_vocab) != int(target_vocab):
    self.inference_metrics['fallback_count'] += 1
    return {'fallback':True,'mode':'target_only','reason':'vocab_mismatch'}
   request_id=str(body.get('request_id') or f"verify-{hashlib.sha256(os.urandom(16)).hexdigest()[:20]}")
   request=InferenceRequest(request_id,str(body.get('model','')) or 'crowdtensor-inference',(),1,
       float(body.get('temperature',0.0)),False,{
           'kind':'verify_draft', 'prefix_ids':[int(x) for x in body.get('prefix_ids',[])],
           'draft_token_ids':[int(x) for x in body.get('draft_token_ids',[])],
           'draft_distributions':body.get('draft_distributions'), 'seed':int(body.get('seed',0)),
           'latency_ms':float(body.get('latency_ms', self.task_config.get('target_latency_ms', 0)))})
   with self._lock:
    self.inference.submit(request)
   deadline=__import__('time').monotonic()+float(self.task_config.get('inference_timeout',120))
   while __import__('time').monotonic()<deadline:
    with self._lock:
     self.inference.reap(); result=self.inference.get_result(request_id)
    if result is not None:
     if result.compact is None: raise HTTPException(500,'invalid_compact_result')
     wire={'request_id':request_id,'accepted_token_ids':list(result.compact.accepted_token_ids),
           'accepted_count':result.compact.accepted_count,'bonus_token_id':result.compact.bonus_token_id,
           'rejected_at':result.compact.rejected_at}
     self.inference_metrics['wan_round_trips'] += 1
     self.inference_metrics['proposed_tokens'] += len(body.get('draft_token_ids',[]))
     self.inference_metrics['accepted_tokens'] += result.compact.accepted_count
     self.inference_metrics['verify_response_bytes'] += len(json.dumps(wire,separators=(',',':')).encode())
     return wire
    await __import__('asyncio').sleep(0.01)
   raise HTTPException(504,'inference_timeout')
  @self.app.post('/v1/sessions/{sid}/claim')
  @self._locked
  async def claim(sid, authorization: str|None=Header(default=None)):
   self._auth(authorization)
   if sid not in self.sessions: raise HTTPException(404,'unknown_session')
   if self.checkpoint_path is None: return {'work':None,'status':'no_work'}
   if sid not in self.workers: raise HTTPException(404,'unknown_session')
   if self.max_rounds and self.controller.current_step >= self.max_rounds: return {'work':None,'status':'complete','step':self.controller.current_step}
   if sid in self._active_by_session: return {'work':None,'status':'busy'}
   if sid in self._claimed_sessions.get(self.controller.current_step,set()): return {'work':None,'status':'waiting','step':self.controller.current_step}
   lost=self.controller.reclaim(datetime.now(timezone.utc))
   for lost_work in lost:
    for session_id, active_work_id in list(self._active_by_session.items()):
     if active_work_id == lost_work.work_id:
      self._active_by_session.pop(session_id,None)
      self._claimed_by_step[lost_work.base_step]=max(0,self._claimed_by_step.get(lost_work.base_step,1)-1)
      self._claimed_sessions.setdefault(lost_work.base_step,set()).discard(session_id)
   if self._claimed_by_step.get(self.controller.current_step, 0) >= self.expected_workers:
    return {'work':None,'status':'waiting','step':self.controller.current_step}
   dataset=self.task_config.get('dataset',{}) if isinstance(self.task_config,dict) else {}
   count=int(dataset.get('samples_per_work',self.task_config.get('samples_per_work',32)))
   inner_steps=int(self.task_config.get('inner_steps',2))
   work=self.controller.claim(self.workers[sid], self._checkpoint_ref(), count=count, inner_steps=inner_steps)
   self._active_by_session[sid]=work.work_id
   self._claimed_by_step[self.controller.current_step]=self._claimed_by_step.get(self.controller.current_step,0)+1
   self._claimed_sessions.setdefault(self.controller.current_step,set()).add(sid)
   self._claimed_slices.append((work.work_id,work.base_step,work.data_slice.start,work.data_slice.end))
   self.pending.append(work.work_id)
   return {'status':'work','work':self._work_dict(work)}
  @self.app.post('/v1/sessions/{sid}/submit')
  @self._locked
  async def submit(sid, body: dict, authorization: str|None=Header(default=None)):
   self._auth(authorization)
   if sid not in self.sessions: raise HTTPException(404,'unknown_session')
   if 'artifact' not in body or 'work_id' not in body: raise HTTPException(400,'invalid_result_metadata')
   receipt=body.get('receipt_id',body['work_id'])
   if receipt in self._receipts: raise HTTPException(409,'duplicate_receipt')
   lease=self.controller.leases.get(body['work_id'])
   if lease is None: raise HTTPException(409,'unknown_work')
   if self._active_by_session.get(sid) != body['work_id']: raise HTTPException(409,'worker_work_mismatch')
   stale=self.controller.current_step-lease.work.base_step
   if stale > self.controller.config.max_staleness:
    self.rejected += 1
    self.rejected_stale += 1
    self._active_by_session.pop(sid,None)
    self._claimed_by_step[lease.work.base_step]=max(0,self._claimed_by_step.get(lease.work.base_step,1)-1)
    self.controller.leases.pop(body['work_id'],None)
    raise HTTPException(409,'max_staleness')
   aid=body['artifact'].get('artifact_id'); artifact_path=self.artifacts.root/aid/'artifact.bin'
   if not artifact_path.exists(): raise HTTPException(400,'missing_artifact')
   self._receipts.add(receipt); self.received += 1
   self._active_by_session.pop(sid,None)
   metrics=body.get('metrics',{})
   if metrics.get('loss_start') is not None and self.initial_loss is None: self.initial_loss=float(metrics['loss_start'])
   if metrics.get('loss_end') is not None: self.last_loss=float(metrics['loss_end'])
   base_step=lease.work.base_step
   results=self._round_results.setdefault(base_step,[])
   tokens=max(1,int(metrics.get('tokens_processed',metrics.get('samples_processed',1))))
   weight=float(tokens)*(self.controller.config.staleness_decay**max(0,stale))
   if stale:
    self.accepted_stale += 1
    self.accepted_stale_weight += weight
   results.append((body['work_id'],artifact_path,body.get('metrics',{}),weight))
   self.pending=[x for x in self.pending if x != body['work_id']]
   expected=self.expected_workers
   if len(results) < expected:
    return {'accepted':True,'pending':True,'receipt_id':receipt,'step':self.controller.current_step}
   out=self.artifacts.root/f'checkpoint_{self.controller.current_step+1}.ctpack'; state=self.artifacts.root/f'outer_state_{self.controller.current_step+1}.ctpack'
   previous_state=self.artifacts.root/f'outer_state_{self.controller.current_step}.ctpack'
   aggregate=StreamingDeltaAggregator(self.controller.config).execute(self.checkpoint_path,previous_state if previous_state.exists() else None,[p for _,p,_,_ in results],out,state,weights=[item[3] for item in results])
   self.checkpoint_path=out; self.controller.current_step += 1
   # Keep the stable download alias so workers can reuse the same control-plane
   # contract while the checkpoint lineage advances.
   alias=self.artifacts.root/'base'/'artifact.bin'; alias.parent.mkdir(parents=True,exist_ok=True)
   alias.write_bytes(out.read_bytes())
   parent=self.lineage.latest['checkpoint_id'] if self.lineage.latest else None
   self.lineage.append(CheckpointRef(f'checkpoint-{self.controller.current_step}',self.controller.current_step,aggregate.artifact,parent_id=parent,outer_state_artifact=aggregate.outer_state_artifact))
   for work_id,_,_,_ in results: self.controller.leases.pop(work_id,None)
   self._round_results.pop(base_step,None); self._claimed_by_step.pop(base_step,None); self._claimed_sessions.pop(base_step,None); self.save_state()
   if self.max_rounds and self.controller.current_step >= self.max_rounds and self.runtime is not None:
    self.runtime.should_exit=True
   return {'accepted':True,'pending':False,'receipt_id':receipt,'step':self.controller.current_step,'checkpoint':str(out)}
  @self.app.get('/v1/project/status')
  @self._locked
  async def project_status(authorization: str|None=Header(default=None)):
   self._auth(authorization); metrics=dict(self.inference_metrics); metrics['acceptance_rate']=(metrics['accepted_tokens']/metrics['proposed_tokens'] if metrics['proposed_tokens'] else 0.0); metrics['avg_response_bytes']=(metrics['verify_response_bytes']/metrics['wan_round_trips'] if metrics['wan_round_trips'] else 0.0); return {'step':self.controller.current_step,'generation':0,'active_islands':len(self.sessions),'received':self.received,'rejected':self.rejected,'accepted_stale':self.accepted_stale,'rejected_stale':self.rejected_stale,'accepted_stale_weight':self.accepted_stale_weight,'pending':sum(len(x) for x in self._round_results.values()),'checkpoint':str(self.checkpoint_path) if self.checkpoint_path else None,'lineage_length':len(self.lineage._items),'claimed_slices':self._claimed_slices,'initial_loss':self.initial_loss,'last_loss':self.last_loss,'online_workers':len(self.inference.workers),'inference':metrics}
  @self.app.post('/v1/artifacts/init')
  @self._locked
  async def init_artifact(body: dict, authorization: str|None=Header(default=None)):
   self._auth(authorization); self.artifacts.begin_upload(body['artifact_id'],byte_length=body['byte_length'],sha256=body['sha256'],chunk_size=body['chunk_size']); return {'ok':True}
  @self.app.put('/v1/artifacts/{aid}/chunks/{index}')
  @self._locked
  async def upload_chunk(aid,index,request: Request, authorization: str|None=Header(default=None), x_chunk_sha256: str|None=Header(default=None)):
   self._auth(authorization); index=int(index); data=await request.body()
   if not x_chunk_sha256: raise HTTPException(400,'missing_chunk_hash')
   try: self.artifacts.upload_chunk(aid,index,data,x_chunk_sha256)
   except ValueError as e: raise HTTPException(400,str(e))
   return {'ok':True}
  @self.app.get('/v1/artifacts/{aid}/status')
  @self._locked
  async def artifact_status(aid,authorization: str|None=Header(default=None)):
   self._auth(authorization); return {'chunks':sorted(self.artifacts.resume_upload(aid))}
  @self.app.post('/v1/artifacts/{aid}/finalize')
  @self._locked
  async def finalize_artifact(aid,authorization: str|None=Header(default=None)):
   self._auth(authorization)
   try: return {'path':str(self.artifacts.finalize_upload(aid))}
   except (ValueError, FileNotFoundError) as e: raise HTTPException(400,str(e))
  @self.app.get('/v1/artifacts/{aid}')
  async def download_artifact(aid, request: Request, authorization: str|None=Header(default=None)):
   self._auth(authorization); path=self.artifacts.root/aid/'artifact.bin'
   if not path.exists(): raise HTTPException(404,'unknown_artifact')
   size=path.stat().st_size; rng=request.headers.get('range'); start=0; end=size
   if rng and rng.startswith('bytes='):
    raw=rng[6:].split('-',1); start=int(raw[0] or 0); end=int(raw[1])+1 if len(raw)>1 and raw[1] else size
    if start<0 or start>=size or end<=start: raise HTTPException(416,'invalid_range')
   with path.open('rb') as f: f.seek(start); data=f.read(end-start)
   headers={'Accept-Ranges':'bytes','Content-Length':str(len(data))}
   if rng: headers['Content-Range']=f'bytes {start}-{start+len(data)-1}/{size}'
   return Response(data,status_code=206 if rng else 200,headers=headers)
 def _checkpoint_ref(self):
  data=self.checkpoint_path.read_bytes(); return CheckpointRef(f'checkpoint-{self.controller.current_step}',self.controller.current_step,ArtifactRef('base',str(self.checkpoint_path),len(data),hashlib.sha256(data).hexdigest(),'raw_fp32',0,1))
 @staticmethod
 def _work_dict(w):
  return {'work_id':w.work_id,'base_step':w.base_step,'generation':w.generation,'inner_steps':w.inner_steps,'expires_at':w.expires_at.isoformat(),'data_slice':{'dataset_id':w.data_slice.dataset_id,'revision':w.data_slice.revision,'shard_id':w.data_slice.shard_id,'start':w.data_slice.start,'end':w.data_slice.end,'cursor':w.data_slice.cursor,'seed':w.data_slice.seed},'base_checkpoint':w.base_checkpoint.checkpoint_id}
