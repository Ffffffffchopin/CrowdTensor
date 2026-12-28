from __future__ import annotations
import hashlib
from pathlib import Path
import httpx
class HttpArtifactClient:
 def __init__(self, base_url, token): self.client=httpx.Client(base_url=base_url,headers={'Authorization':f'Bearer {token}'})
 def init(self, artifact_id, path, chunk_size):
  p=Path(path); data=p.read_bytes(); self.client.post('/v1/artifacts/init',json={'artifact_id':artifact_id,'byte_length':len(data),'sha256':hashlib.sha256(data).hexdigest(),'chunk_size':chunk_size}).raise_for_status(); return data
 def upload(self, artifact_id, data, chunk_size):
  total=(len(data)+chunk_size-1)//chunk_size; uploaded=set(); attempts={}
  while len(uploaded)<total:
   status=self.client.get(f'/v1/artifacts/{artifact_id}/status'); status.raise_for_status(); uploaded.update(status.json().get('chunks',[]))
   for index in range(total):
    if index in uploaded: continue
    chunk=data[index*chunk_size:(index+1)*chunk_size]
    try:
     self.client.put(f'/v1/artifacts/{artifact_id}/chunks/{index}',content=chunk,headers={'X-Chunk-SHA256':hashlib.sha256(chunk).hexdigest()}).raise_for_status()
     uploaded.add(index)
    except (httpx.HTTPError,OSError):
     attempts[index]=attempts.get(index,0)+1
     if attempts[index]>5: raise
     break
  return self.client.post(f'/v1/artifacts/{artifact_id}/finalize').json()
class HttpControlClient:
 def __init__(self, base_url, token): self.client=httpx.Client(base_url=base_url,headers={'Authorization':f'Bearer {token}'})
 def register(self, island):
  r=self.client.post('/v1/nodes/register',json=island); r.raise_for_status(); return r.json()['session_id']
 def heartbeat(self, session): self.client.post(f'/v1/sessions/{session}/heartbeat').raise_for_status()
 def claim(self, session):
  r=self.client.post(f'/v1/sessions/{session}/claim'); r.raise_for_status(); return r.json()
 def status(self):
  r=self.client.get('/v1/project/status'); r.raise_for_status(); return r.json()
 def claim_infer(self, session):
  r=self.client.post(f'/v1/sessions/{session}/claim_infer'); r.raise_for_status(); return r.json()
 def infer_chunk(self, session, request_id, index, *, token_ids=(), text=None, finish_reason=None):
  r=self.client.post(f'/v1/sessions/{session}/infer_chunk',json={'request_id':request_id,'index':index,
      'token_ids':list(token_ids),'text':text,'finish_reason':finish_reason}); r.raise_for_status(); return r.json()
 def infer_complete(self, session, request_id, finish_reason='stop'):
  r=self.client.post(f'/v1/sessions/{session}/infer_complete',json={'request_id':request_id,'finish_reason':finish_reason}); r.raise_for_status(); return r.json()
 def infer_fail(self, session, request_id, error):
  r=self.client.post(f'/v1/sessions/{session}/infer_fail',json={'request_id':request_id,'error':error}); r.raise_for_status(); return r.json()
 def verify_draft(self, session, request_id, accepted_token_ids, accepted_count, bonus_token_id=None, rejected_at=None):
  r=self.client.post(f'/v1/sessions/{session}/verify_draft',json={'request_id':request_id,
    'accepted_token_ids':list(accepted_token_ids),'accepted_count':accepted_count,
    'bonus_token_id':bonus_token_id,'rejected_at':rejected_at}); r.raise_for_status(); return r.json()
