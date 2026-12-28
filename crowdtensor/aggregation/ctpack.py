"""Seekable, named-tensor container used by the CPU aggregation backend."""
from __future__ import annotations
import hashlib, json, struct
from pathlib import Path
import numpy as np

MAGIC=b"CTPK0001"; HEADER=struct.Struct("<Q")
def _encode(a, codec, block=256):
    a=np.asarray(a); raw=a.astype(np.float32, copy=False).ravel()
    if codec=="raw_fp32": return raw.astype("<f4").tobytes(), {"dtype":"float32"}
    if codec=="raw_fp16": return raw.astype("<f2").tobytes(), {"dtype":"float16"}
    if codec!="int8_blockwise": raise ValueError("unsupported_codec")
    out=bytearray(struct.pack("<I",block))
    for i in range(0,len(raw),block):
        part=raw[i:i+block]; scale=float(np.max(np.abs(part))/127) if len(part) else 1.0; scale=scale or 1.0
        out.extend(struct.pack("<f",scale)); out.extend(np.clip(np.rint(part/scale),-127,127).astype("i1").tobytes())
    return bytes(out), {"dtype":"float32","block_size":block}
def _decode(data, meta):
    if meta["codec"]=="raw_fp32": return np.frombuffer(data,"<f4").astype(np.float32,copy=True)
    if meta["codec"]=="raw_fp16": return np.frombuffer(data,"<f2").astype(np.float32)
    block=struct.unpack_from("<I",data)[0]; pos=4; out=[]; count=int(np.prod(meta["shape"]))
    while len(out)<count:
        scale=struct.unpack_from("<f",data,pos)[0]; pos+=4; n=min(block,count-len(out)); out.extend(np.frombuffer(data,dtype="i1",count=n,offset=pos).astype(np.float32)*scale); pos+=n
    return np.asarray(out,dtype=np.float32)
class CTPackWriter:
    def __init__(self,path): self.path=Path(path); self.items=[]; self._data=bytearray()
    def add(self,key,array,codec="raw_fp32",block_size=256):
        payload, extra=_encode(array,codec,block_size); self.items.append({"key":key,"shape":list(np.asarray(array).shape),"codec":codec,"offset":len(self._data),"length":len(payload),"sha256":hashlib.sha256(payload).hexdigest(),**extra}); self._data.extend(payload)
    def close(self):
        head=json.dumps({"tensors":self.items},sort_keys=True,separators=(",",":")).encode()
        with open(self.path,"wb") as f:
            f.write(MAGIC); f.write(HEADER.pack(len(head))); f.write(head); f.write(self._data)
        return self.path
class CTPackReader:
    def __init__(self,path):
        self.path=Path(path)
        with self.path.open("rb") as f:
            if f.read(8)!=MAGIC: raise ValueError("invalid_ctpack")
            n=HEADER.unpack(f.read(8))[0]; self._header_start=16; self.index=json.loads(f.read(n)); self._data_start=16+n
        self.items={x["key"]:x for x in self.index["tensors"]}
    def list_keys(self): return tuple(self.items)
    def read_tensor(self,key):
        m=self.items[key]
        with self.path.open("rb") as f: f.seek(self._data_start+m["offset"]); data=f.read(m["length"])
        if hashlib.sha256(data).hexdigest()!=m["sha256"]: raise ValueError("ctpack_checksum")
        return _decode(data,m).reshape(m["shape"])
