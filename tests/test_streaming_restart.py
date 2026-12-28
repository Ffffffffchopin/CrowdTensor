import numpy as np
from crowdtensor.aggregation import CTPackReader, CTPackWriter, StreamingDeltaAggregator
from crowdtensor.core.contracts import DeltaSyncConfig
def put(p,d):
 w=CTPackWriter(p)
 for k,v in d.items(): w.add(k,v)
 w.close()
def test_three_round_restart_and_key_reads(tmp_path):
 base={"a":np.ones((2,3),dtype=np.float32),"b":np.arange(8,dtype=np.float32).reshape(2,2,2)}; bp=tmp_path/'b.ctpack'; put(bp,base); state=None; current=base; out_paths=[]
 for r in range(3):
  dp=tmp_path/f'd{r}.ctpack'; put(dp,{k:np.ones_like(v)*0.1 for k,v in current.items()}); op=tmp_path/f'c{r}.ctpack'; sp=tmp_path/f's{r}.ctpack'
  StreamingDeltaAggregator(DeltaSyncConfig('diloco_nesterov',outer_lr=.5,outer_momentum=.8)).execute(bp if r==0 else out_paths[-1][0],state,[dp],op,sp)
  out_paths.append((op,sp)); bp, state=op,sp; current={k:CTPackReader(op).read_tensor(k) for k in base}
 assert all(np.isfinite(v).all() for v in current.values()); assert set(CTPackReader(out_paths[-1][0]).list_keys())==set(base)
