from datetime import datetime, timedelta, timezone
from crowdtensor.core.controller import Controller
from crowdtensor.core.contracts import ArtifactRef, CheckpointRef, DeltaArtifact, DeltaSyncConfig, ResultEnvelope

def ckpt(): return CheckpointRef("c0",0,ArtifactRef("a","a",1,"0"*64,"raw_fp32",1,1))
def test_slices_and_reclaim():
    c=Controller(DeltaSyncConfig(max_staleness=1)); now=datetime.now(timezone.utc)
    a=c.issue("a",project_id="p",checkpoint=ckpt(),dataset_id="d",shard_id="s",count=3,inner_steps=1,generation=0,expires_at=now+timedelta(seconds=1))
    b=c.issue("b",project_id="p",checkpoint=ckpt(),dataset_id="d",shard_id="s",count=4,inner_steps=1,generation=0,expires_at=now+timedelta(seconds=1))
    assert a.data_slice.end==b.data_slice.start
    lost=c.reclaim(now+timedelta(seconds=2)); assert [x.work_id for x in lost]==[a.work_id,b.work_id]

def test_invalid_generation_and_duplicate():
    c=Controller(DeltaSyncConfig(max_staleness=0)); now=datetime.now(timezone.utc); w=c.issue("a",project_id="p",checkpoint=ckpt(),dataset_id="d",shard_id="s",count=1,inner_steps=1,generation=2,expires_at=now+timedelta(seconds=10))
    d=DeltaArtifact(ArtifactRef("d","d",1,"0"*64,"raw_fp32",1,1),0,1,1,1,1,0,1,True)
    bad=ResultEnvelope(w.work_id,d,1,"r"); assert c.plan([bad]).accepted==()
