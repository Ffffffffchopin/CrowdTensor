import ast
from pathlib import Path

FORBIDDEN = {"torch", "transformers", "peft", "accelerate", "jax", "safetensors"}
def test_core_has_no_framework_imports_or_model_names():
    root=Path(__file__).parents[1]/"crowdtensor"/"core"
    for path in root.rglob("*.py"):
        tree=ast.parse(path.read_text(), str(path))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import): names=[x.name.split('.')[0] for x in node.names]
            elif isinstance(node, ast.ImportFrom): names=[(node.module or '').split('.')[0]]
            else: continue
            assert not (set(names) & FORBIDDEN), (path, names)
            assert not any(x in " ".join(names).lower() for x in ("kimi", "qwen", "nf4", "research", "legacy")), (path, names)
def test_cli_import_does_not_load_frameworks():
    source=(Path(__file__).parents[1]/"crowdtensor"/"cli.py").read_text()
    assert not any(f"import {name}" in source or f"from {name}" in source for name in FORBIDDEN)
