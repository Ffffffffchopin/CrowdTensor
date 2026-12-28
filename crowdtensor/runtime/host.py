from __future__ import annotations
def run_host(args):
    import secrets, sys
    from pathlib import Path
    import uvicorn
    from ..transport.http_server import HttpTransportServer
    from .invite import encode_invite
    from ..backends.torch_tiny import TinyTorchAdapter
    from ..core.contracts import ModelSpec, ComputeIsland
    root=Path(args.work_dir or './crowdtensor-run'); root.mkdir(parents=True,exist_ok=True)
    artifacts=root/'artifacts'; state_path=artifacts/'session_state.json'
    if getattr(args,'resume',False) and state_path.exists():
        import glob
        candidates=sorted(artifacts.glob('checkpoint_*.ctpack'), key=lambda p:int(p.stem.rsplit('_',1)[1]))
        if not candidates: raise SystemExit('resume_missing_checkpoint')
        base=candidates[-1]
    else:
        base=root/'base.ctpack'; adapter=TinyTorchAdapter(); run=adapter.prepare(ModelSpec('tiny','local'),ComputeIsland('host','cpu',{})); adapter.write_checkpoint(run,base)
    token=secrets.token_urlsafe(18); server=HttpTransportServer(artifacts,token,base,max_rounds=getattr(args,'max_rounds',0),expected_workers=max(1,int(getattr(args,'expected_workers',1))))
    if getattr(args,'resume',False) and state_path.exists():
        import json
        from ..core.controller import Controller
        server.controller=Controller.load_state(state_path,server.controller.config)
        saved=json.loads(state_path.read_text())
        server._claimed_slices=[tuple(item) for item in saved.get('claimed_slices',[])]
        server._receipts=set(saved.get('server_receipts',[]))
    base_art=server.artifacts.root/'base'; base_art.mkdir(parents=True,exist_ok=True); (base_art/'artifact.bin').write_bytes(base.read_bytes())
    print('crowdtensor join '+encode_invite(f'http://{getattr(args,"host","127.0.0.1")}:{args.port}',token),flush=True)
    config=uvicorn.Config(server.app,host=getattr(args,'host','127.0.0.1'),port=args.port,log_level='warning')
    runtime=uvicorn.Server(config); server.runtime=runtime; runtime.run()
