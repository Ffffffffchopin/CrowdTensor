import numpy as np
from crowdtensor.aggregation import CTPackReader, CTPackWriter, StreamingDeltaAggregator
from crowdtensor.core.contracts import DeltaSyncConfig

def pack(path, values, codec="raw_fp32"):
    w=CTPackWriter(path)
    for k,v in values.items(): w.add(k,v,codec)
    w.close()

def test_ctpack_multidim_and_streaming(tmp_path):
    base={"bias":np.ones(8,dtype=np.float32),"linear":np.arange(12,dtype=np.float32).reshape(3,4),"cube":np.ones((2,2,2),dtype=np.float32)*2}
    # Wire format is always pseudo_grad = w_base - w_final.
    d1={k:np.ones_like(v)*1 for k,v in base.items()}; d2={k:np.ones_like(v)*3 for k,v in base.items()}
    bp=tmp_path/"base.ctpack"; p1=tmp_path/"d1.ctpack"; p2=tmp_path/"d2.ctpack"; out=tmp_path/"out.ctpack"; state=tmp_path/"state.ctpack"
    pack(bp,base); pack(p1,d1); pack(p2,d2)
    StreamingDeltaAggregator(DeltaSyncConfig("fedavg")).execute(bp,None,[p1,p2],out,state)
    r=CTPackReader(out)
    for k in base: np.testing.assert_allclose(r.read_tensor(k),base[k]-2,atol=1e-6)
    assert set(r.list_keys())==set(base)

def test_int8_is_real_file_compression(tmp_path):
    x=np.linspace(-1,1,10000,dtype=np.float32); raw=tmp_path/"raw.ctpack"; q=tmp_path/"q.ctpack"
    pack(raw,{"w":x},"raw_fp32"); pack(q,{"w":x},"int8_blockwise")
    assert raw.stat().st_size/q.stat().st_size >= 3.0
    np.testing.assert_allclose(CTPackReader(q).read_tensor("w"),x,atol=.01)
