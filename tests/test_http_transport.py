import hashlib
from fastapi.testclient import TestClient
from crowdtensor.transport.http_server import HttpTransportServer
def test_http_auth_and_chunked_artifact(tmp_path):
 s=HttpTransportServer(tmp_path/'a','secret'); bad=TestClient(s.app)
 assert bad.post('/v1/artifacts/init',json={},headers={'Authorization':'Bearer bad'}).status_code==401
 data=b'0123456789'*100; h=hashlib.sha256(data).hexdigest(); hdr={'Authorization':'Bearer secret'}
 assert bad.post('/v1/artifacts/init',json={'artifact_id':'x','byte_length':len(data),'sha256':h,'chunk_size':100},headers=hdr).status_code==200
 for i in range(2):
  c=data[i*100:(i+1)*100]; assert bad.put(f'/v1/artifacts/x/chunks/{i}',content=c,headers={**hdr,'X-Chunk-SHA256':hashlib.sha256(c).hexdigest()}).status_code==200
 assert bad.get('/v1/artifacts/x/status',headers=hdr).json()['chunks']==[0,1]
