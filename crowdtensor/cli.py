"""Workload-neutral CLI; optional runtime dependencies remain lazy."""
from __future__ import annotations
import argparse
from .version import __version__
def main(argv: list[str] | None = None) -> None:
 p=argparse.ArgumentParser(prog='crowdtensor'); s=p.add_subparsers(dest='command')
 h=s.add_parser('host'); h.add_argument('--config'); h.add_argument('--port',type=int,default=8765); h.add_argument('--work-dir'); h.add_argument('--resume',action='store_true'); h.add_argument('--max-rounds',type=int,default=1); h.add_argument('--expected-workers',type=int,default=1)
 j=s.add_parser('join'); j.add_argument('invite'); j.add_argument('--work-dir'); j.add_argument('--max-units',type=int,default=1); j.add_argument('--codec',default='int8_blockwise')
 s.add_parser('version'); a=p.parse_args(argv)
 if a.command=='version': print(__version__)
 elif a.command=='host':
  from .runtime.host import run_host
  run_host(a)
 elif a.command=='join':
  from .runtime.worker import run_worker
  run_worker(a)
 else: p.print_help()
if __name__ == '__main__': main()
