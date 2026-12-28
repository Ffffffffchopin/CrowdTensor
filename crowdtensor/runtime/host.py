from __future__ import annotations
def run_host(args):
    from ..transport.http_server import HttpTransportServer
    print('host runtime scaffold; config=',args.config)
