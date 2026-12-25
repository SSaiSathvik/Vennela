"""Deterministic provider for tests and for the benchmark script's self-test. Never used in production."""
from __future__ import annotations

import asyncio
import hashlib
import math
from collections.abc import AsyncIterator, Callable

from app.modules.llm.errors import LLMError, ModelNotFound, ProviderRequestError
from app.modules.llm.names import is_installed
from app.modules.llm.types import (
    ChatChunk,
    ChatRequest,
    ModelInfo,
    ProviderHealth,
    ResolvedModel,
    Usage,
)


class FakeProvider:
    name = "fake"

    def __init__(
        self,
        reply: str | Callable[[ChatRequest], str] | None = None,
        *,
        token_delay: float = 0.0,
        fail_before_first: LLMError | None = None,
        fail_after_tokens: tuple[int, LLMError] | None = None,
        installed: list[str] | None = None,
        healthy: bool = True,
        reject_think: bool = False,
        embed_dim: int = 8,
        running: list[dict] | None = None,
    ):
        self._reply = reply
        self.token_delay = token_delay
        self.fail_before_first = fail_before_first
        self.fail_after_tokens = fail_after_tokens
        self.installed = installed
        self.healthy = healthy
        self.reject_think = reject_think
        self.embed_dim = embed_dim
        self.running = running or []
        self.calls: list[tuple[str, ChatRequest]] = []  # (model name, request)

    async def aclose(self) -> None:
        return None

    async def health(self) -> ProviderHealth:
        if not self.healthy:
            return ProviderHealth(ok=False, detail="fake provider is down")
        return ProviderHealth(ok=True, version="fake-1")

    async def list_models(self) -> list[ModelInfo]:
        return [ModelInfo(name=n) for n in (self.installed or [])]

    async def running_models(self) -> list[dict]:
        return list(self.running)

    def _text_for(self, req: ChatRequest) -> str:
        if callable(self._reply):
            return self._reply(req)
        if isinstance(self._reply, str):
            return self._reply
        last_user = next((m.content for m in reversed(req.messages) if m.role == "user"), "")
        return f"echo: {last_user}"

    async def chat_stream(self, model: ResolvedModel, req: ChatRequest) -> AsyncIterator[ChatChunk]:
        self.calls.append((model.model, req))
        if self.installed is not None and not is_installed(model.model, self.installed):
            raise ModelNotFound(f"Model '{model.model}' is not installed. Run: ollama pull {model.model}")
        if self.reject_think and model.think is not None:
            raise ProviderRequestError("Ollama rejected the request: model does not support think")
        if self.fail_before_first is not None:
            raise self.fail_before_first
        words = self._text_for(req).split(" ")
        finish = "stop"
        if req.max_tokens is not None and len(words) > req.max_tokens:  # simulate hitting the token cap
            words, finish = words[: req.max_tokens], "length"
        for i, word in enumerate(words):
            if self.fail_after_tokens and i == self.fail_after_tokens[0]:
                raise self.fail_after_tokens[1]
            if self.token_delay:
                await asyncio.sleep(self.token_delay)
            yield ChatChunk(text=word + (" " if i < len(words) - 1 else ""))
        yield ChatChunk(
            done=True,
            finish_reason=finish,
            model=model.model,
            usage=Usage(prompt_tokens=sum(len(m.content.split()) for m in req.messages),
                        completion_tokens=len(words), ttft_ms=1.0, total_ms=2.0, tokens_per_second=50.0),
        )

    async def embed(self, model: ResolvedModel, texts: list[str]) -> list[list[float]]:
        out = []
        for t in texts:
            digest = hashlib.sha256(t.encode()).digest()
            vec = [b / 255.0 - 0.5 for b in digest[: self.embed_dim]]
            norm = math.sqrt(sum(x * x for x in vec)) or 1.0
            out.append([x / norm for x in vec])
        return out
