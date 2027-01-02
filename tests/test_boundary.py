import ast
import os
from pathlib import Path
import subprocess
import sys

FORBIDDEN = {"torch", "transformers", "peft", "accelerate", "jax", "safetensors",
             "numpy", "fastapi", "httpx", "uvicorn"}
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

def test_cli_help_subprocess_is_framework_free():
    root = Path(__file__).parents[1]
    env = os.environ.copy()
    env["PYTHONPATH"] = str(root)
    result = subprocess.run([sys.executable, "-m", "crowdtensor.cli", "--help"],
                            cwd=root, env=env, text=True, capture_output=True, check=True)
    assert "crowdtensor" in result.stdout
    probe = subprocess.run(
        [sys.executable, "-c", "import sys, crowdtensor.cli; "
         f"print(sorted(set(sys.modules) & {FORBIDDEN!r}))"],
        cwd=root, env=env, text=True, capture_output=True, check=True,
    )
    assert probe.stdout.strip() == "[]"


def test_repository_rejects_research_code_even_with_stale_bytecode(tmp_path):
    from scripts.check_repository import check

    archive = tmp_path / "research"
    cache = archive / "__pycache__"
    cache.mkdir(parents=True)
    (cache / "old.cpython-312.pyc").touch()
    assert check(tmp_path)["checks"]["archived_paths_absent"]
    (archive / "old.py").touch()
    assert "research" in check(tmp_path)["forbidden_paths_present"]

def test_active_package_does_not_import_archives():
    root = Path(__file__).parents[1] / "crowdtensor"
    for path in root.rglob("*.py"):
        tree = ast.parse(path.read_text(), str(path))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                names = [item.name for item in node.names]
            elif isinstance(node, ast.ImportFrom):
                names = [node.module or ""]
            else:
                continue
            assert not any("legacy" in name or "research" in name for name in names), (path, names)
