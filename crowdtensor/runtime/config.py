"""Small JSON/YAML task configuration loader with no model imports."""
from __future__ import annotations
import json
from pathlib import Path

def load_task(path: str | Path) -> dict:
    path = Path(path)
    text = path.read_text(encoding="utf-8")
    if path.suffix.lower() in {".yaml", ".yml"}:
        import yaml
        value = yaml.safe_load(text)
    else:
        value = json.loads(text)
    if not isinstance(value, dict):
        raise ValueError("task_config_must_be_object")
    return value
