from __future__ import annotations
import hashlib
from pathlib import Path
import httpx
class HttpArtifactClient:
 def __init__(self, base_url, token): self.client=httpx.Client(base_url=base_url,headers={'Authorization':f'Bearer {token}'})
 def init(self, artifact_id, path, chunk_size):
  p=Path(path); data=p.read_bytes(); self.client.post('/v1/artifacts/init',json={'artifact_id':artifact_id,'byte_length':len(data),'sha256':hashlib.sha256(data).hexdigest(),'chunk_size':chunk_size}).raise_for_status(); return data
 def upload(self, artifact_id, data, chunk_size):
  for i in range(0,len(data),chunk_size):
   chunk=data[i:i+chunk_size]; self.client.put(f'/v1/artifacts/{artifact_id}/chunks/{i//chunk_size}',content=chunk,headers={'X-Chunk-SHA256':hashlib.sha256(chunk).hexdigest()}).raise_for_status()
  return self.client.post(f'/v1/artifacts/{artifact_id}/finalize').json()
