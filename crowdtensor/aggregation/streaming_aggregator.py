"""Disk-backed per-key aggregation with persistent velocity state."""
from __future__ import annotations
import hashlib
from pathlib import Path
import numpy as np
from .ctpack import CTPackReader, CTPackWriter
from ..core.contracts import ArtifactRef, CheckpointRef, DeltaSyncConfig

class StreamingDeltaAggregator:
    """Aggregate artifacts using one wire convention: ``w_base - w_final``."""
    def __init__(self, config: DeltaSyncConfig): self.config=config
    def execute(self, base_ckpt_path, outer_state_path, delta_paths, out_ckpt_path, out_state_path, *, weights=None):
        base=CTPackReader(base_ckpt_path); states=CTPackReader(outer_state_path) if outer_state_path and Path(outer_state_path).exists() else None
        deltas=[CTPackReader(p) for p in delta_paths]; weights=weights or [1.0]*len(deltas); wsum=sum(weights)
        out=CTPackWriter(out_ckpt_path); state_out=CTPackWriter(out_state_path)
        for key in base.list_keys():
            b=base.read_tensor(key).astype(np.float32); g=[]
            for reader,weight in zip(deltas,weights):
                pseudo_grad=reader.read_tensor(key).astype(np.float32)
                g.append(pseudo_grad*weight/wsum)
            grad=sum(g, np.zeros_like(b)); old=states.read_tensor(key).astype(np.float32) if states and key in states.list_keys() else np.zeros_like(b)
            v=self.config.outer_momentum*old+grad
            update=grad if self.config.algorithm=="fedavg" else grad+self.config.outer_momentum*v
            out.add(key,b-self.config.outer_lr*update,"raw_fp32"); state_out.add(key,v,"raw_fp32")
        out.close(); state_out.close()
        def ref(path, codec="raw_fp32"):
            data=Path(path).read_bytes(); return ArtifactRef(Path(path).stem,str(path),len(data),hashlib.sha256(data).hexdigest(),codec,0,1)
        stem=Path(out_ckpt_path).stem
        import re
        match=re.search(r'(?:_|-)(\d+)$',stem)
        step=int(match.group(1)) if match else 1
        return CheckpointRef(stem, step, ref(out_ckpt_path), outer_state_artifact=ref(out_state_path))
