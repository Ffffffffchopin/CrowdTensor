"""Deterministic CPU PyTorch adapter used by the v0.1 integration gate."""
from __future__ import annotations
import hashlib
from pathlib import Path
import torch
from torch import nn
from ..adapters.training import PreparedRun
from ..aggregation.ctpack import CTPackReader, CTPackWriter
from ..core.contracts import ArtifactRef, ComputeIsland, DeltaArtifact, ModelSpec, WorkUnit

class TinyMLP(nn.Module):
    def __init__(self):
        super().__init__(); self.fc1=nn.Linear(8,32); self.fc2=nn.Linear(32,16); self.fc3=nn.Linear(16,1)
    def forward(self,x): return self.fc3(torch.tanh(self.fc2(torch.tanh(self.fc1(x)))))

class TinyPreparedRun(PreparedRun):
    def __init__(self, model, optimizer): self.model=model; self.optimizer=optimizer; self.base={}

class TinyTorchAdapter:
    def prepare(self, model_spec: ModelSpec, island: ComputeIsland) -> TinyPreparedRun:
        if island.runtime != 'cpu': raise ValueError('tiny_adapter_cpu_only')
        torch.manual_seed(20261228); model=TinyMLP().to('cpu'); return TinyPreparedRun(model,torch.optim.AdamW(model.parameters(),lr=0.01))
    def _load(self, run, path):
        reader=CTPackReader(path); state={k:torch.from_numpy(reader.read_tensor(k)) for k in reader.list_keys()}; run.model.load_state_dict(state,strict=True); run.base={k:v.detach().clone() for k,v in state.items()}
    def sync_checkpoint(self, run, checkpoint_path: Path, *, reset_inner_optimizer=False):
        self._load(run,checkpoint_path)
        if reset_inner_optimizer: run.optimizer.state.clear()
    @staticmethod
    def write_checkpoint(run, path: Path):
        w=CTPackWriter(path)
        for k,v in run.model.state_dict().items(): w.add(k,v.detach().cpu().numpy(),'raw_fp32')
        w.close(); return path
    def run_local_steps(self, run, work: WorkUnit, output_dir: Path, *, codec='int8_blockwise'):
        if not run.base: run.base={k:v.detach().clone() for k,v in run.model.state_dict().items()}
        n=work.data_slice.end-work.data_slice.start; g=torch.Generator().manual_seed(work.data_slice.seed+work.data_slice.start)
        x=torch.randn(n,8,generator=g); y=(x[:,0:1]**2-x[:,1:2]+0.25*x[:,2:3]).float(); loss_fn=nn.MSELoss(); first=None; last=None
        for _ in range(work.inner_steps):
            run.optimizer.zero_grad(set_to_none=True); loss=loss_fn(run.model(x),y); first=first or float(loss.detach()); loss.backward(); last=float(loss.detach()); run.optimizer.step()
        grad_norm=float(torch.sqrt(sum((p.grad.detach()**2).sum() for p in run.model.parameters() if p.grad is not None)))
        output_dir.mkdir(parents=True,exist_ok=True); path=output_dir/f'{work.work_id}.ctpack'; w=CTPackWriter(path)
        for k,v in run.model.state_dict().items(): w.add(k,(run.base[k]-v.detach()).numpy(),codec)
        w.close(); data=path.read_bytes(); run.base={k:v.detach().clone() for k,v in run.model.state_dict().items()}
        ref=ArtifactRef(path.stem,str(path),len(data),hashlib.sha256(data).hexdigest(),codec,0,1)
        return DeltaArtifact(ref,work.base_step,work.base_step+work.inner_steps,n,n,float(first),float(last),grad_norm,True)
