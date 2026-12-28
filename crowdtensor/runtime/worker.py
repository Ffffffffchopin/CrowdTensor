from __future__ import annotations
def run_worker(args):
    from .invite import decode_invite
    print('worker runtime scaffold; url=',decode_invite(args.invite)['url'])
