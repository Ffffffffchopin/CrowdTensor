"""Small persistent checkpoint lineage state machine."""
from __future__ import annotations
import json
import os
from pathlib import Path
from .contracts import CheckpointRef
class Lineage:
    def __init__(self, path: Path): self.path = path; self.path.parent.mkdir(parents=True, exist_ok=True); self._items = json.loads(path.read_text()) if path.exists() else []
    @property
    def latest(self): return self._items[-1] if self._items else None
    def append(self, checkpoint: CheckpointRef) -> None:
        if self._items and checkpoint.parent_id != self._items[-1]["checkpoint_id"]: raise ValueError("checkpoint_parent_mismatch")
        self._items.append({"checkpoint_id": checkpoint.checkpoint_id, "step": checkpoint.step, "parent_id": checkpoint.parent_id, "outer_state_artifact": checkpoint.outer_state_artifact.artifact_id if checkpoint.outer_state_artifact else None})
        temporary=self.path.with_suffix(self.path.suffix+'.tmp')
        temporary.write_text(json.dumps(self._items, sort_keys=True, indent=2))
        os.replace(temporary,self.path)
