"""Streaming local artifact plane with idempotent chunk uploads."""
from __future__ import annotations
import hashlib, json
from pathlib import Path
from .protocol import ArtifactPlane

class LocalFilesystemArtifactPlane:
    def __init__(self, root: str | Path): self.root=Path(root); self.root.mkdir(parents=True,exist_ok=True); self.chunk_receives={}
    def begin_upload(self, artifact_id: str, *, byte_length: int, sha256: str, chunk_size: int) -> None:
        d=self.root/artifact_id; d.mkdir(exist_ok=True); (d/'meta.json').write_text(json.dumps({'byte_length':byte_length,'sha256':sha256,'chunk_size':chunk_size}))
    def upload_chunk(self, artifact_id: str, index: int, payload: bytes, sha256: str) -> None:
        if hashlib.sha256(payload).hexdigest()!=sha256: raise ValueError('chunk_checksum')
        d=self.root/artifact_id; meta=json.loads((d/'meta.json').read_text());
        if index < 0 or len(payload)>meta['chunk_size']: raise ValueError('invalid_chunk')
        part=d/f'{index:012d}.part'
        if part.exists():
            return
        self.chunk_receives[(artifact_id,index)]=self.chunk_receives.get((artifact_id,index),0)+1
        part.write_bytes(payload)
    def resume_upload(self, artifact_id: str) -> set[int]:
        d=self.root/artifact_id; return {int(p.stem) for p in d.glob('*.part')}
    def finalize_upload(self, artifact_id: str) -> Path:
        d=self.root/artifact_id; meta=json.loads((d/'meta.json').read_text()); parts=sorted(d.glob('*.part'))
        if sum(p.stat().st_size for p in parts)!=meta['byte_length']: raise ValueError('incomplete_artifact')
        out=d/'artifact.bin'; temporary=d/'artifact.bin.tmp'; h=hashlib.sha256()
        with temporary.open('wb') as dst:
            for p in parts:
                with p.open('rb') as src:
                    while chunk:=src.read(1024*1024): h.update(chunk); dst.write(chunk)
        if h.hexdigest()!=meta['sha256']: raise ValueError('artifact_checksum')
        temporary.replace(out)
        return out
    def download(self, artifact_id: str, destination: str | Path, ranges=None) -> None:
        src=self.root/artifact_id/'artifact.bin'; dst=Path(destination)
        with src.open('rb') as f, dst.open('wb') as out:
            if ranges is None:
                while chunk:=f.read(1024*1024): out.write(chunk)
            else:
                for start,end in ranges: f.seek(start); out.write(f.read(end-start))
