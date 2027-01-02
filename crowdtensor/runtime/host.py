from __future__ import annotations
def run_host(args):
    import secrets, sys
    from pathlib import Path
    import uvicorn
    from ..transport.http_server import HttpTransportServer
    from .invite import encode_invite
    from ..core.contracts import DeltaSyncConfig, ModelSpec, ComputeIsland
    from .config import load_task
    root=Path(args.work_dir or './crowdtensor-run'); root.mkdir(parents=True,exist_ok=True)
    task=load_task(args.config) if getattr(args,'config',None) else {'backend':'torch_tiny'}
    backend_name=task.get('backend','torch_tiny')
    artifacts=root/'artifacts'; state_path=artifacts/'session_state.json'
    model_cfg=task.get('model',{})
    spec=ModelSpec(model_cfg.get('id',model_cfg.get('model_id','tiny')),model_cfg.get('revision',''),model_cfg.get('architecture','unknown'),task)
    inference_mode=task.get('mode','train') == 'infer'
    if inference_mode:
        base=None
    elif getattr(args,'resume',False) and state_path.exists():
        import glob
        candidates=sorted(artifacts.glob('checkpoint_*.ctpack'), key=lambda p:int(p.stem.rsplit('_',1)[1]))
        if not candidates: raise SystemExit('resume_missing_checkpoint')
        base=candidates[-1]
    else:
        base=root/'base.ctpack'
        from ..backends.registry import get_training_backend
        adapter=get_training_backend(backend_name)
        run=adapter.prepare(spec,ComputeIsland('host',str(task.get('host_runtime','cpu')),{}))
        if not hasattr(adapter,'write_checkpoint'):
            raise SystemExit('backend_cannot_write_checkpoint')
        adapter.write_checkpoint(run,base)
    sync_cfg=dict(task.get('delta_sync',{}))
    for key in ('algorithm','outer_lr','outer_momentum','max_staleness','staleness_decay','min_tokens'):
        if key in task and key not in sync_cfg: sync_cfg[key]=task[key]
    token=secrets.token_urlsafe(18); server=HttpTransportServer(artifacts,token,base,max_rounds=getattr(args,'max_rounds',0),expected_workers=max(1,int(getattr(args,'expected_workers',1))),config=DeltaSyncConfig(**sync_cfg))
    server.task_config=task
    if getattr(args,'resume',False) and state_path.exists():
        import json
        from ..core.controller import Controller
        server.controller=Controller.load_state(state_path,server.controller.config)
        saved=json.loads(state_path.read_text())
        server._claimed_slices=[tuple(item) for item in saved.get('claimed_slices',[])]
        server._receipts=set(saved.get('server_receipts',[]))
    if base is not None:
        base_art=server.artifacts.root/'base'; base_art.mkdir(parents=True,exist_ok=True); (base_art/'artifact.bin').write_bytes(base.read_bytes())
    config=uvicorn.Config(server.app,host=getattr(args,'host','127.0.0.1'),port=args.port,log_level='warning')
    runtime=uvicorn.Server(config); server.runtime=runtime
    import socket, threading, time
    thread=threading.Thread(target=runtime.run, daemon=True); thread.start()
    deadline=time.time()+10
    while time.time()<deadline:
        try:
            with socket.create_connection((getattr(args,'host','127.0.0.1'),args.port),timeout=0.2):
                break
        except OSError:
            time.sleep(0.01)
    print('crowdtensor join '+encode_invite(f'http://{getattr(args,"host","127.0.0.1")}:{args.port}',token),flush=True)
    thread.join()
