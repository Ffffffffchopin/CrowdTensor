from datetime import datetime,timezone,timedelta
from fastapi.testclient import TestClient
from crowdtensor.transport.http_server import HttpTransportServer
from crowdtensor.backends.torch_tiny import TinyTorchAdapter
from crowdtensor.aggregation import CTPackWriter
from crowdtensor.core.contracts import ModelSpec,ComputeIsland,CheckpointRef,ArtifactRef,WorkUnit,DataSlice
import hashlib
def test_real_http_claim_train_submit_aggregate(tmp_path):
 adapter=TinyTorchAdapter(); run=adapter.prepare(ModelSpec('tiny','local'),ComputeIsland('i','cpu',{})); base=tmp_path/'base.ctpack'; adapter.write_checkpoint(run,base)
 server=HttpTransportServer(tmp_path/'store','secret',base); client=TestClient(server.app); h={'Authorization':'Bearer secret'}
 sid=client.post('/v1/nodes/register',json={'island_id':'i','runtime':'cpu'},headers=h).json()['session_id']
 work=client.post(f'/v1/sessions/{sid}/claim',headers=h).json()['work']; assert work['data_slice']['start']==0
 w=WorkUnit(work['work_id'],'p','elastic_delta',CheckpointRef('c0',0,ArtifactRef('a',str(base),base.stat().st_size,'0'*64,'raw_fp32',0,1)),0,DataSlice('synthetic','pinned','train',work['data_slice']['start'],work['data_slice']['end'],work['data_slice']['cursor'],work['data_slice']['seed']),work['inner_steps'],work['generation'],datetime.fromisoformat(work['expires_at']))
 delta=adapter.run_local_steps(run,w,tmp_path,codec='raw_fp32'); aid=delta.artifact.artifact_id; d=server.artifacts.root/aid; d.mkdir(); (d/'artifact.bin').write_bytes((tmp_path/f'{w.work_id}.ctpack').read_bytes())
 result=client.post(f'/v1/sessions/{sid}/submit',json={'work_id':w.work_id,'receipt_id':'r1','artifact':{'artifact_id':aid}},headers=h); assert result.status_code==200; assert result.json()['step']==1; assert (server.artifacts.root/'checkpoint_1.ctpack').exists()
