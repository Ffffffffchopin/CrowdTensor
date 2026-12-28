# Model Adapter Boundary

CrowdTensor does not implement model layers, tokenizers, attention kernels, or
model-family partitioning. A backend adapter delegates those concerns to an
upstream runtime and exposes only the session lifecycle required by the
control plane.

## Active Adapters

- `torch_tiny`: deterministic CPU fixture for protocol and convergence gates;
- `hf_peft`: `Transformers` + `PEFT` LoRA/QLoRA-compatible training boundary;
- `hf_infer`: Hugging Face causal-language-model inference and compact draft /
  target verification;
- `openai_engine`: proxy for an existing OpenAI-compatible vLLM, SGLang,
  llama.cpp, or Ollama endpoint.

Adapters are selected lazily through `crowdtensor.backends.registry`. Importing
`crowdtensor.cli --help` or `crowdtensor.core` does not import numerical or
provider frameworks.

## Adding One

Implement the protocol in `crowdtensor.adapters.training` or
`crowdtensor.adapters.inference`, register an import path, and add a
deterministic CPU fixture. Model-specific names and execution code belong in
the adapter, never in `crowdtensor/core`.
