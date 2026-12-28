"""Workload-neutral CLI; optional runtime dependencies remain lazy."""
from __future__ import annotations
import argparse
from .version import __version__
def main(argv: list[str] | None = None) -> None:
 p=argparse.ArgumentParser(prog='crowdtensor'); s=p.add_subparsers(dest='command')
 h=s.add_parser('host'); h.add_argument('--config'); h.add_argument('--port',type=int,default=8765); h.add_argument('--work-dir'); h.add_argument('--resume',action='store_true'); h.add_argument('--max-rounds',type=int,default=1); h.add_argument('--expected-workers',type=int,default=1)
 j=s.add_parser('join'); j.add_argument('invite'); j.add_argument('--work-dir'); j.add_argument('--max-units',type=int,default=1); j.add_argument('--codec',default='int8_blockwise')
 e=s.add_parser('export'); e.add_argument('--config',required=True); e.add_argument('--checkpoint',required=True); e.add_argument('--output',required=True)
 s.add_parser('version'); a=p.parse_args(argv)
 if a.command=='version': print(__version__)
 elif a.command=='host':
  from .runtime.host import run_host
  run_host(a)
 elif a.command=='join':
  from .runtime.worker import run_worker
  run_worker(a)
 elif a.command=='export':
  from .runtime.config import load_task
  from .backends.hf_peft import export_peft_adapter
  from .core.contracts import ModelSpec
  task=load_task(a.config); model=task.get('model',{}); spec=ModelSpec(model.get('id',model.get('model_id')),model.get('revision',''),model.get('architecture','unknown'),task)
  export_peft_adapter(spec,a.checkpoint,a.output)
 else: p.print_help()
if __name__ == '__main__': main()
