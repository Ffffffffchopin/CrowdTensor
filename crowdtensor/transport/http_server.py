"""FastAPI HTTP transport surface; all large payloads stay in ArtifactPlane."""
from __future__ import annotations
import hashlib, json
from fastapi import FastAPI, Header, HTTPException, Request, Response
from .local import LocalFilesystemArtifactPlane
from ..core.controller import Controller
from ..core.contracts import DeltaSyncConfig, ArtifactRef, CheckpointRef
from ..aggregation.streaming_aggregator import StreamingDeltaAggregator
from pathlib import Path
class HttpTransportServer:
 def __init__(self, root, invite_token, checkpoint_path=None):
  self.token=invite_token; self.artifacts=LocalFilesystemArtifactPlane(root); self.sessions={}; self.workers={}; self.pending=[]; self.checkpoint_path=Path(checkpoint_path) if checkpoint_path else None; self.controller=Controller(DeltaSyncConfig()); self.app=FastAPI(title='CrowdTensor transport v0.1'); self._routes()
 def save_state(self): self.controller.save_state(self.artifacts.root/'session_state.json')
 def _auth(self, authorization):
  if authorization != f'Bearer {self.token}': raise HTTPException(401,'invalid_token')
 def _routes(self):
  @self.app.post('/v1/nodes/register')
  async def register(body: dict, authorization: str|None=Header(default=None)):
   self._auth(authorization); sid=hashlib.sha256(json.dumps(body,sort_keys=True).encode()).hexdigest()[:24]; self.sessions[sid]=body; self.workers[sid]=body.get('island_id',sid); return {'session_id':sid}
  @self.app.post('/v1/sessions/{sid}/heartbeat')
  async def heartbeat(sid, authorization: str|None=Header(default=None)):
   self._auth(authorization)
   if sid not in self.sessions: raise HTTPException(404,'unknown_session')
   return {'ok':True}
  @self.app.post('/v1/sessions/{sid}/claim')
  async def claim(sid, authorization: str|None=Header(default=None)):
   self._auth(authorization)
   if sid not in self.sessions: raise HTTPException(404,'unknown_session')
   if self.checkpoint_path is None: return {'work':None,'status':'no_work'}
   if sid not in self.workers: raise HTTPException(404,'unknown_session')
   work=self.controller.claim(self.workers[sid], self._checkpoint_ref())
   self.pending.append(work.work_id)
   return {'status':'work','work':self._work_dict(work)}
  @self.app.post('/v1/sessions/{sid}/submit')
  async def submit(sid, body: dict, authorization: str|None=Header(default=None)):
   self._auth(authorization)
   if sid not in self.sessions: raise HTTPException(404,'unknown_session')
   if 'artifact' not in body or 'work_id' not in body: raise HTTPException(400,'invalid_result_metadata')
   lease=self.controller.leases.get(body['work_id'])
   if lease is None: raise HTTPException(409,'unknown_work')
   aid=body['artifact'].get('artifact_id'); artifact_path=self.artifacts.root/aid/'artifact.bin'
   if not artifact_path.exists(): raise HTTPException(400,'missing_artifact')
   self.pending=[x for x in self.pending if x != body['work_id']]
   out=self.artifacts.root/f'checkpoint_{self.controller.current_step+1}.ctpack'; state=self.artifacts.root/f'outer_state_{self.controller.current_step+1}.ctpack'
   StreamingDeltaAggregator(self.controller.config).execute(self.checkpoint_path,None,[artifact_path],out,state)
   self.checkpoint_path=out; self.controller.current_step += 1
   return {'accepted':True,'receipt_id':body.get('receipt_id','unbound'),'step':self.controller.current_step,'checkpoint':str(out)}
  @self.app.get('/v1/project/status')
  async def project_status(authorization: str|None=Header(default=None)):
   self._auth(authorization); return {'step':self.controller.current_step,'generation':0,'active_islands':len(self.sessions),'received':0,'rejected':0}
  @self.app.post('/v1/artifacts/init')
  async def init_artifact(body: dict, authorization: str|None=Header(default=None)):
   self._auth(authorization); self.artifacts.begin_upload(body['artifact_id'],byte_length=body['byte_length'],sha256=body['sha256'],chunk_size=body['chunk_size']); return {'ok':True}
  @self.app.put('/v1/artifacts/{aid}/chunks/{index}')
  async def upload_chunk(aid,index,request: Request, authorization: str|None=Header(default=None), x_chunk_sha256: str|None=Header(default=None)):
   self._auth(authorization); index=int(index); data=await request.body()
   if not x_chunk_sha256: raise HTTPException(400,'missing_chunk_hash')
   try: self.artifacts.upload_chunk(aid,index,data,x_chunk_sha256)
   except ValueError as e: raise HTTPException(400,str(e))
   return {'ok':True}
  @self.app.get('/v1/artifacts/{aid}/status')
  async def artifact_status(aid,authorization: str|None=Header(default=None)):
   self._auth(authorization); return {'chunks':sorted(self.artifacts.resume_upload(aid))}
 def _checkpoint_ref(self):
  data=self.checkpoint_path.read_bytes(); return CheckpointRef('c0',self.controller.current_step,ArtifactRef('base',str(self.checkpoint_path),len(data),hashlib.sha256(data).hexdigest(),'raw_fp32',0,1))
 @staticmethod
 def _work_dict(w):
  return {'work_id':w.work_id,'base_step':w.base_step,'generation':w.generation,'inner_steps':w.inner_steps,'expires_at':w.expires_at.isoformat(),'data_slice':{'dataset_id':w.data_slice.dataset_id,'revision':w.data_slice.revision,'shard_id':w.data_slice.shard_id,'start':w.data_slice.start,'end':w.data_slice.end,'cursor':w.data_slice.cursor,'seed':w.data_slice.seed},'base_checkpoint':w.base_checkpoint.checkpoint_id}
  @self.app.post('/v1/artifacts/init')
  async def init(body: dict, authorization: str|None=Header(default=None)):
   self._auth(authorization); self.artifacts.begin_upload(body['artifact_id'],byte_length=body['byte_length'],sha256=body['sha256'],chunk_size=body['chunk_size']); return {'ok':True}
  @self.app.put('/v1/artifacts/{aid}/chunks/{index}')
  async def chunk(aid,index,request: Request, authorization: str|None=Header(default=None), x_chunk_sha256: str|None=Header(default=None)):
   self._auth(authorization); index=int(index); data=await request.body()
   if not x_chunk_sha256: raise HTTPException(400,'missing_chunk_hash')
   try: self.artifacts.upload_chunk(aid,index,data,x_chunk_sha256)
   except ValueError as e: raise HTTPException(400,str(e))
   return {'ok':True}
  @self.app.get('/v1/artifacts/{aid}/status')
  async def status(aid,authorization: str|None=Header(default=None)):
   self._auth(authorization); return {'chunks':sorted(self.artifacts.resume_upload(aid))}
  @self.app.post('/v1/artifacts/{aid}/finalize')
  async def finalize(aid,authorization: str|None=Header(default=None)):
   self._auth(authorization)
   try: return {'path':str(self.artifacts.finalize_upload(aid))}
   except ValueError as e: raise HTTPException(400,str(e))
  @self.app.get('/v1/artifacts/{aid}')
  async def download(aid, request: Request, authorization: str|None=Header(default=None)):
   self._auth(authorization); path=self.artifacts.root/aid/'artifact.bin'; size=path.stat().st_size; rng=request.headers.get('range')
   start,end=0,size
   if rng and rng.startswith('bytes='):
    a,b=rng[6:].split('-'); start=int(a); end=int(b)+1 if b else size
   with path.open('rb') as f: f.seek(start); data=f.read(end-start)
   return Response(data,status_code=206 if rng else 200,headers={'Content-Range':f'bytes {start}-{end-1}/{size}'})
  
