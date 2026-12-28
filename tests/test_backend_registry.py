import json
import os
import subprocess
import sys


def test_backend_registry_is_lazy_until_backend_selection():
    root = os.fspath(__import__("pathlib").Path(__file__).parents[1])
    code = r'''
import json
import sys
from crowdtensor.backends.registry import available_backends
before = {name: name in sys.modules for name in ("torch", "transformers", "peft")}
assert "hf_peft" in available_backends()
after_registry = {name: name in sys.modules for name in before}
backend = __import__("crowdtensor.backends.registry", fromlist=["get_training_backend"]).get_training_backend("torch_tiny")
after_tiny = {name: name in sys.modules for name in before}
print(json.dumps({"before": before, "after_registry": after_registry, "after_tiny": after_tiny,
                  "backend": type(backend).__name__}, sort_keys=True))
'''
    env = os.environ.copy()
    env["PYTHONPATH"] = root
    result = subprocess.run([sys.executable, "-c", code], env=env, text=True,
                            capture_output=True, check=True)
    report = json.loads(result.stdout)
    assert report["before"] == {"torch": False, "transformers": False, "peft": False}
    assert report["after_registry"] == report["before"]
    assert report["after_tiny"]["torch"] is True
    assert report["after_tiny"]["transformers"] is False
    assert report["after_tiny"]["peft"] is False
    assert report["backend"] == "TinyTorchAdapter"

def test_inference_backends_are_registered_lazily():
    root = os.fspath(__import__("pathlib").Path(__file__).parents[1])
    code = r'''
import json
import sys
from crowdtensor.backends.registry import available_inference_backends, get_inference_backend
assert set(available_inference_backends()) == {"hf_infer", "openai_engine"}
before = {name: name in sys.modules for name in ("torch", "transformers", "httpx")}
assert before == {"torch": False, "transformers": False, "httpx": False}
get_inference_backend("openai_engine")
after_proxy = {name: name in sys.modules for name in before}
assert after_proxy["torch"] is False and after_proxy["transformers"] is False
print(json.dumps(after_proxy, sort_keys=True))
'''
    env = os.environ.copy()
    env["PYTHONPATH"] = root
    result = subprocess.run([sys.executable, "-c", code], env=env, text=True,
                            capture_output=True, check=True)
    assert json.loads(result.stdout)["httpx"] is True
