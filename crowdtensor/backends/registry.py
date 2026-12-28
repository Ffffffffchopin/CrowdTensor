"""Lazy backend registry; optional model frameworks are never imported eagerly."""
from __future__ import annotations

from importlib import import_module

_BACKENDS = {
    "torch_tiny": ("crowdtensor.backends.torch_tiny", "TinyTorchAdapter"),
    "hf_peft": ("crowdtensor.backends.hf_peft", "HfPeftTrainingAdapter"),
}

_INFERENCE_BACKENDS = {
    "hf_infer": ("crowdtensor.backends.hf_infer", "HfCausalInferenceAdapter"),
    "openai_engine": ("crowdtensor.backends.openai_engine", "OpenAIProxyInferenceAdapter"),
}


def get_training_backend(name: str):
    try:
        module_name, class_name = _BACKENDS[name]
    except KeyError as exc:
        raise ValueError(f"unknown_training_backend:{name}") from exc
    return getattr(import_module(module_name), class_name)()


def available_backends() -> tuple[str, ...]:
    return tuple(_BACKENDS)

def get_inference_backend(name: str):
    try:
        module_name, class_name = _INFERENCE_BACKENDS[name]
    except KeyError as exc:
        raise ValueError(f"unknown_inference_backend:{name}") from exc
    return getattr(import_module(module_name), class_name)()

def available_inference_backends() -> tuple[str, ...]:
    return tuple(_INFERENCE_BACKENDS)
