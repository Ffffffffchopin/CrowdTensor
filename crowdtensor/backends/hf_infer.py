"""Generic Hugging Face causal language-model inference adapter."""
from __future__ import annotations

from dataclasses import dataclass
from inspect import signature
from typing import Any, AsyncIterator

import torch

from ..adapters.inference import PreparedInferenceRun
from ..core.contracts import (CompactVerifyResponse, ComputeIsland, DraftProposal,
                              InferenceRequest, ModelSpec, TokenChunk, VerifyResponse)
from ..inference.speculative import greedy_verify, leviathan_verify


@dataclass
class HfInferenceRun(PreparedInferenceRun):
    model: Any
    tokenizer: Any
    device: torch.device
    model_name: str


class CachedGreedyDecoder:
    """Request-local KV cache shared by sequential and block greedy decoding."""

    def __init__(self, run: HfInferenceRun):
        self.run = run
        self.cache = None
        self.history = []
        self.keep = "logits_to_keep" in signature(run.model.forward).parameters

    @torch.inference_mode()
    def _next(self, prefix, draft):
        if not prefix:
            raise ValueError("empty_prefix")
        # Drop rejected suffixes. The final prefix token must be recomputed
        # when already cached: its logits predict the first proposed token.
        reuse = 0
        if self.cache is not None:
            for a, b in zip(self.history, prefix[:-1]):
                if a != b:
                    break
                reuse += 1
            if reuse == 0:
                self.cache = None
            elif reuse < len(self.history):
                if hasattr(self.cache, "crop"):
                    self.cache.crop(reuse - len(self.history))
                else:
                    self.cache = None
                    reuse = 0
        self.history = list(prefix) + list(draft)
        ids = torch.tensor([self.history[reuse:]], dtype=torch.long, device=self.run.device)
        positions = len(draft) + 1
        kwargs = {"logits_to_keep": positions} if self.keep else {}
        output = self.run.model(input_ids=ids, use_cache=True, past_key_values=self.cache, **kwargs)
        self.cache = output.past_key_values
        if self.cache is None:
            raise ValueError("backend_did_not_return_kv_cache")
        return output.logits[0, -positions:].argmax(dim=-1).tolist()

    def propose(self, prefix, count):
        tokens = []
        for _ in range(count):
            tokens.append(self._next(list(prefix) + tokens, [])[0])
        return tokens

    def verify(self, prefix, draft):
        tokens = self._next(prefix, draft)
        return greedy_verify(draft, tokens[:-1], tokens[-1]).compact()


class HfCausalInferenceAdapter:
    def greedy_decoder(self, run: HfInferenceRun) -> CachedGreedyDecoder:
        return CachedGreedyDecoder(run)

    def prepare(self, model_spec: ModelSpec, island: ComputeIsland) -> HfInferenceRun:
        from transformers import AutoModelForCausalLM, AutoTokenizer

        metadata = dict(model_spec.metadata)
        requested = str(metadata.get("device", island.capabilities.get("device", island.runtime)))
        if requested == "auto":
            requested = "cuda" if torch.cuda.is_available() else "cpu"
        if requested.startswith("cuda") and not torch.cuda.is_available():
            raise ValueError("cuda_runtime_unavailable")
        device = torch.device(requested)
        dtype_name = str(metadata.get("dtype", "fp32")).lower()
        dtype = {"fp16": torch.float16, "bf16": torch.bfloat16,
                 "fp32": torch.float32}.get(dtype_name)
        if dtype is None:
            raise ValueError("unsupported_dtype")
        if device.type == "cpu" and dtype in (torch.float16, torch.bfloat16):
            dtype = torch.float32
        model_kwargs = {"revision": model_spec.revision} if model_spec.revision else {}
        model_kwargs["torch_dtype"] = dtype
        quantization = str(metadata.get("quantization", "none")).lower()
        if quantization not in {"nf4", "none"}:
            raise ValueError("unsupported_quantization")
        if quantization == "nf4":
            if device.type != "cuda":
                quantization = "none"
            else:
                try:
                    import bitsandbytes  # noqa: F401
                    from transformers import BitsAndBytesConfig
                except ImportError as exc:
                    raise ValueError("nf4_requires_bitsandbytes") from exc
                model_kwargs["quantization_config"] = BitsAndBytesConfig(
                    load_in_4bit=True, bnb_4bit_quant_type="nf4",
                    bnb_4bit_compute_dtype=dtype, bnb_4bit_use_double_quant=True)
                model_kwargs["device_map"] = {"": device.index if device.index is not None
                                              else torch.cuda.current_device()}
        model = AutoModelForCausalLM.from_pretrained(model_spec.model_id, **model_kwargs)
        if quantization != "nf4":
            model = model.to(device)
        tokenizer_path = metadata.get("tokenizer_path", model_spec.model_id)
        tokenizer = AutoTokenizer.from_pretrained(tokenizer_path, revision=model_spec.revision or None)
        if tokenizer.pad_token_id is None:
            tokenizer.pad_token = tokenizer.eos_token or tokenizer.unk_token
        model.eval()
        return HfInferenceRun(model, tokenizer, device, model_spec.model_id)

    def _prompt(self, run: HfInferenceRun, request: InferenceRequest) -> str:
        messages = [dict(message) for message in request.messages]
        if hasattr(run.tokenizer, "apply_chat_template"):
            try:
                return run.tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
            except Exception:
                pass
        return "\n".join(str(message.get("content", "")) for message in messages)

    async def stream_generate(self, run: HfInferenceRun, request: InferenceRequest) -> AsyncIterator[TokenChunk]:
        prompt = self._prompt(run, request)
        encoded = run.tokenizer(prompt, return_tensors="pt")
        input_ids = encoded["input_ids"].to(run.device)
        attention_mask = encoded.get("attention_mask")
        if attention_mask is not None:
            attention_mask = attention_mask.to(run.device)
        sequence = input_ids
        with torch.inference_mode():
            for index in range(max(1, int(request.max_tokens))):
                mask = torch.ones_like(sequence, device=run.device)
                logits = run.model(input_ids=sequence, attention_mask=mask).logits[:, -1, :]
                if request.temperature > 0:
                    probs = torch.softmax(logits.float() / float(request.temperature), dim=-1)
                    token_id = int(torch.multinomial(probs, num_samples=1).item())
                else:
                    token_id = int(torch.argmax(logits, dim=-1).item())
                text = run.tokenizer.decode([token_id], skip_special_tokens=True)
                yield TokenChunk(request.request_id, index, (token_id,), text=text,
                                 finish_reason="stop" if token_id == run.tokenizer.eos_token_id else None)
                sequence = torch.cat([sequence, torch.tensor([[token_id]], device=run.device)], dim=1)
                if token_id == run.tokenizer.eos_token_id:
                    break

    def _probabilities(self, logits: torch.Tensor) -> tuple[tuple[float, ...], ...]:
        values = logits.float().detach().cpu()
        if values.numel() and not torch.allclose(values.sum(dim=-1), torch.ones(values.shape[0]), atol=1e-4):
            values = torch.softmax(values, dim=-1)
        return tuple(tuple(float(item) for item in row) for row in values)

    def propose_draft(self, run: HfInferenceRun, prefix_ids: list[int], k: int,
                      temperature: float = 0.0) -> DraftProposal:
        ids = torch.tensor([prefix_ids], dtype=torch.long, device=run.device)
        chosen: list[int] = []
        distributions: list[tuple[float, ...]] = []
        with torch.inference_mode():
            for _ in range(max(0, k)):
                logits = run.model(input_ids=ids).logits[:, -1, :]
                probs = torch.softmax(logits.float() / max(temperature, 1e-5), dim=-1)
                distributions.extend(self._probabilities(probs))
                next_id = int(torch.argmax(probs, dim=-1).item())
                chosen.append(next_id)
                ids = torch.cat([ids, torch.tensor([[next_id]], device=run.device)], dim=1)
        return DraftProposal(tuple(chosen), tuple(distributions))

    def verify_draft(self, run: HfInferenceRun, prefix_ids: list[int], draft_token_ids: list[int],
                     temperature: float = 0.0) -> VerifyResponse:
        if not prefix_ids:
            prefix_ids = [run.tokenizer.bos_token_id or run.tokenizer.eos_token_id or 0]
        sequence = torch.tensor([prefix_ids + list(draft_token_ids)], dtype=torch.long, device=run.device)
        with torch.inference_mode():
            logits = run.model(input_ids=sequence).logits[0]
        start = max(0, len(prefix_ids) - 1)
        rows = logits[start:start + len(draft_token_ids) + 1]
        probs = self._probabilities(rows / max(temperature, 1e-5))
        accepted = 0
        for index, token_id in enumerate(draft_token_ids):
            if int(torch.argmax(rows[index]).item()) != int(token_id):
                break
            accepted += 1
        next_id = int(torch.argmax(rows[-1]).item()) if len(rows) else None
        return VerifyResponse(probs, accepted, next_id)

    def verify_draft_compact(self, run: HfInferenceRun, prefix_ids: list[int],
                             draft_token_ids: list[int], *, draft_distributions=None,
                             temperature: float = 0.0, seed: int = 0) -> CompactVerifyResponse:
        if not prefix_ids:
            prefix_ids = [run.tokenizer.bos_token_id or run.tokenizer.eos_token_id or 0]
        sequence = torch.tensor([prefix_ids + list(draft_token_ids)], dtype=torch.long, device=run.device)
        with torch.inference_mode():
            logits = run.model(input_ids=sequence).logits[0]
        start = max(0, len(prefix_ids) - 1)
        rows = logits[start:start + len(draft_token_ids) + 1]
        if temperature == 0.0:
            target_ids = [int(torch.argmax(row).item()) for row in rows]
            result = greedy_verify(draft_token_ids, target_ids[:-1], target_ids[-1])
            return result.compact()
        if draft_distributions is None:
            raise ValueError("draft_distributions_required_for_exact_sampling")
        target = torch.softmax(rows.float() / float(temperature), dim=-1).cpu().tolist()
        result = leviathan_verify(draft_token_ids, draft_distributions, target, seed=seed)
        return result.compact()
