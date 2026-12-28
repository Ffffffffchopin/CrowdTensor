from __future__ import annotations
from typing import AsyncIterator, Protocol
from ..core.contracts import TokenChunk
class InferenceGateway(Protocol):
    def stream_generate(self, request: object) -> AsyncIterator[TokenChunk]: ...
