from datetime import datetime,timezone,timedelta
from crowdtensor.backends.torch_tiny import TinyTorchAdapter
from crowdtensor.core.contracts import ArtifactRef,CheckpointRef,ComputeIsland,DataSlice,ModelSpec,WorkUnit
def test_real_cpu_adapter_writes_delta(tmp_path):
 a=TinyTorchAdapter(); run=a.prepare(ModelSpec('tiny','local'),ComputeIsland('i','cpu',{})); cp=tmp_path/'base.ctpack'; a.write_checkpoint(run,cp)
 w=WorkUnit('w','p','elastic_delta',CheckpointRef('c',0,ArtifactRef('a',str(cp),cp.stat().st_size,'0'*64,'raw_fp32',1,1)),0,DataSlice('d','r','s',0,32,'0',7),2,0,datetime.now(timezone.utc)+timedelta(minutes=1))
 d=a.run_local_steps(run,w,tmp_path,codec='int8_blockwise'); assert d.is_finite and d.loss_start>=d.loss_end; assert (tmp_path/'w.ctpack').exists()
