"""Lazy backend registry; optional model frameworks are never imported eagerly."""
from __future__ import annotations

from importlib import import_module

_BACKENDS = {
    "torch_tiny": ("crowdtensor.backends.torch_tiny", "TinyTorchAdapter"),
    "hf_peft": ("crowdtensor.backends.hf_peft", "HfPeftTrainingAdapter"),
}


def get_training_backend(name: str):
    try:
        module_name, class_name = _BACKENDS[name]
    except KeyError as exc:
        raise ValueError(f"unknown_training_backend:{name}") from exc
    return getattr(import_module(module_name), class_name)()


def available_backends() -> tuple[str, ...]:
    return tuple(_BACKENDS)
