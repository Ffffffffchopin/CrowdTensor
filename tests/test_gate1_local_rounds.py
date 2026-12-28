from datetime import datetime
from fastapi.testclient import TestClient
from crowdtensor.transport.http_server import HttpTransportServer
from crowdtensor.backends.torch_tiny import TinyTorchAdapter
from crowdtensor.core.contracts import *
def test_two_workers_three_real_http_rounds(tmp_path):
 a=TinyTorchAdapter(); run=a.prepare(ModelSpec('tiny','local'),ComputeIsland('i','cpu',{})); base=tmp_path/'base.ctpack'; a.write_checkpoint(run,base); s=HttpTransportServer(tmp_path/'store','t',base,expected_workers=2); c=TestClient(s.app); h={'Authorization':'Bearer t'}
 sessions=[c.post('/v1/nodes/register',json={'island_id':str(i),'runtime':'cpu'},headers=h).json()['session_id'] for i in (1,2)]
 starts=[]
 for _ in range(3):
  for sid in sessions:
   item=c.post(f'/v1/sessions/{sid}/claim',headers=h).json()['work']; starts.append(item['data_slice']['start'])
   cp=s.checkpoint_path; w=WorkUnit(item['work_id'],'p','elastic_delta',CheckpointRef('c',s.controller.current_step,ArtifactRef('a',str(cp),cp.stat().st_size,'0'*64,'raw_fp32',0,1)),s.controller.current_step,DataSlice('synthetic','pinned','train',item['data_slice']['start'],item['data_slice']['end'],item['data_slice']['cursor'],item['data_slice']['seed']),item['inner_steps'],item['generation'],datetime.fromisoformat(item['expires_at']))
   d=a.run_local_steps(run,w,tmp_path,codec='raw_fp32'); src=tmp_path/f'{w.work_id}.ctpack'; aid=d.artifact.artifact_id; ad=s.artifacts.root/aid; ad.mkdir(exist_ok=True); (ad/'artifact.bin').write_bytes(src.read_bytes())
   assert c.post(f'/v1/sessions/{sid}/submit',json={'work_id':w.work_id,'receipt_id':w.work_id,'artifact':{'artifact_id':aid}},headers=h).status_code==200
 assert s.controller.current_step==3; assert len(starts)==6 and len(set(starts))==6
 s.save_state(); restored=__import__('crowdtensor.core.controller',fromlist=['Controller']).Controller.load_state(s.artifacts.root/'session_state.json',s.controller.config); assert restored.current_step==3 and restored._next==s.controller._next
