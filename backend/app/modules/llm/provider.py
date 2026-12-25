from __future__ import annotations

from collections.abc import AsyncIterator
from typing import Protocol

from app.modules.llm.types import ChatChunk, ChatRequest, ModelInfo, ProviderHealth, ResolvedModel


class LLMProvider(Protocol):
    """Interface every inference backend implements (Ollama now; others later)."""

    name: str

    async def health(self) -> ProviderHealth: ...

    async def list_models(self) -> list[ModelInfo]: ...

    def chat_stream(self, model: ResolvedModel, req: ChatRequest) -> AsyncIterator[ChatChunk]:
        """Yield text chunks, then exactly one final chunk with done=True and usage."""
        ...

    async def embed(self, model: ResolvedModel, texts: list[str]) -> list[list[float]]: ...

    async def aclose(self) -> None: ...
