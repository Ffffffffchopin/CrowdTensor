"""Minimal workload-neutral CLI; runtimes load through adapters."""
from __future__ import annotations
import argparse
from .version import __version__
def main(argv: list[str] | None = None) -> None:
    p=argparse.ArgumentParser(prog="crowdtensor"); s=p.add_subparsers(dest="command")
    for name in ("host", "join"): s.add_parser(name)
    s.add_parser("version"); a=p.parse_args(argv)
    if a.command == "version": print(__version__)
    elif a.command in {"host", "join"}: print(f"{a.command}: protocol scaffold")
    else: p.print_help()
