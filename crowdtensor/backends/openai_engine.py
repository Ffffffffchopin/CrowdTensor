"""Thin adapter for any local OpenAI-compatible inference server."""
from __future__ import annotations

import json
from dataclasses import dataclass
from typing import AsyncIterator

import httpx

from ..adapters.inference import PreparedInferenceRun
from ..core.contracts import ComputeIsland, DraftProposal, InferenceRequest, ModelSpec, TokenChunk, VerifyResponse


@dataclass(frozen=True)
class OpenAIProxyRun(PreparedInferenceRun):
    base_url: str
    model: str
    timeout: float = 120.0


class OpenAIProxyInferenceAdapter:
    def prepare(self, model_spec: ModelSpec, island: ComputeIsland) -> OpenAIProxyRun:
        metadata = dict(model_spec.metadata)
        base_url = str(metadata.get("engine_url", model_spec.model_id)).rstrip("/")
        model = str(metadata.get("engine_model", model_spec.model_id))
        return OpenAIProxyRun(base_url, model, float(metadata.get("engine_timeout", 120.0)))

    def _payload(self, run: OpenAIProxyRun, request: InferenceRequest) -> dict:
        return {"model": run.model, "messages": [dict(item) for item in request.messages],
                "max_tokens": max(1, int(request.max_tokens)), "temperature": float(request.temperature),
                "stream": True}

    async def stream_generate(self, run: OpenAIProxyRun, request: InferenceRequest) -> AsyncIterator[TokenChunk]:
        url = run.base_url + "/v1/chat/completions"
        index = 0
        async with httpx.AsyncClient(timeout=run.timeout) as client:
            async with client.stream("POST", url, json=self._payload(run, request)) as response:
                response.raise_for_status()
                async for line in response.aiter_lines():
                    if not line.startswith("data:"):
                        continue
                    data = line[5:].strip()
                    if data == "[DONE]":
                        break
                    try:
                        payload = json.loads(data)
                    except json.JSONDecodeError:
                        continue
                    choices = payload.get("choices") or []
                    if not choices:
                        continue
                    choice = choices[0]
                    delta = choice.get("delta", {})
                    text = delta.get("content") or ""
                    if not text and choice.get("finish_reason") is None:
                        continue
                    yield TokenChunk(request.request_id, index, (), text=text,
                                     finish_reason=choice.get("finish_reason"))
                    index += 1

    def propose_draft(self, run: OpenAIProxyRun, prefix_ids: list[int], k: int,
                      temperature: float = 0.0) -> DraftProposal:
        raise NotImplementedError("openai_engine_draft_requires_local_token_ids")

    def verify_draft(self, run: OpenAIProxyRun, prefix_ids: list[int], draft_token_ids: list[int],
                     temperature: float = 0.0) -> VerifyResponse:
        raise NotImplementedError("openai_engine_verify_requires_logprobs")
