from datetime import datetime, timezone, timedelta
from crowdtensor.backends.torch_tiny import TinyTorchAdapter
from crowdtensor.core.contracts import ArtifactRef, CheckpointRef, ComputeIsland, DataSlice, ModelSpec, WorkUnit
def test_cpu_adapter_loss_decreases_over_local_work_units(tmp_path):
    a=TinyTorchAdapter(); run=a.prepare(ModelSpec('tiny','local'),ComputeIsland('i','cpu',{}))
    cp=tmp_path/'base.ctpack'; a.write_checkpoint(run,cp); previous=None
    for i in range(3):
        w=WorkUnit(f'w{i}','p','elastic_delta',CheckpointRef('c',i,ArtifactRef('a',str(cp),cp.stat().st_size,'0'*64,'raw_fp32',1,1)),i,DataSlice('d','r','s',0,64,'0',0),8,i,datetime.now(timezone.utc)+timedelta(minutes=1))
        d=a.run_local_steps(run,w,tmp_path,codec='int8_blockwise'); previous=d.loss_end if previous is None else previous
    assert d.loss_end < d.loss_start
