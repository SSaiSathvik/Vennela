"""LLMService: resolves roles, applies one-generation-at-a-time, falls back, records metadata (never content)."""
from __future__ import annotations

import asyncio
import json
import logging
from collections.abc import AsyncIterator
from dataclasses import replace
from typing import Protocol

from app.modules.llm.errors import (
    LLMError,
    ModelNotFound,
    ProviderBusy,
    ProviderTimeout,
    ProviderUnavailable,
)
from app.modules.llm.names import is_installed
from app.modules.llm.provider import LLMProvider
from app.modules.llm.registry import ModelRegistry
from app.modules.llm.types import ChatChunk, ChatRequest, ChatResult, ResolvedModel, Usage

log = logging.getLogger("llm")

# Failures that may be retried on a fallback role, but only if no text has been produced yet.
_FALLBACK_ERRORS = (ProviderUnavailable, ModelNotFound, ProviderTimeout)


class UsageRecorder(Protocol):
    def record(self, role: str, provider: str, model: str, usage: Usage | None) -> None: ...


class LoggingUsageRecorder:
    """Logs metadata only (role, model, token counts, timings). Never prompt or reply text.
    Database persistence (table model_usage) arrives with the encrypted-conversation migration."""

    def record(self, role: str, provider: str, model: str, usage: Usage | None) -> None:
        log.info(json.dumps({
            "event": "llm_usage", "role": role, "provider": provider, "model": model,
            "prompt_tokens": usage.prompt_tokens if usage else None,
            "completion_tokens": usage.completion_tokens if usage else None,
            "ttft_ms": usage.ttft_ms if usage else None,
            "tokens_per_second": usage.tokens_per_second if usage else None,
        }))


class LLMService:
    def __init__(
        self,
        registry: ModelRegistry,
        providers: dict[str, LLMProvider],
        *,
        busy_timeout: float = 2.0,
        recorder: UsageRecorder | None = None,
    ):
        self.registry = registry
        self.providers = providers
        self._busy_timeout = busy_timeout
        self._recorder = recorder or LoggingUsageRecorder()
        self._gate = asyncio.Semaphore(1)  # CPU inference: one generation at a time

    def _provider_for(self, rm: ResolvedModel) -> LLMProvider:
        return self.providers[rm.provider]

    async def _acquire(self) -> None:
        try:
            await asyncio.wait_for(self._gate.acquire(), timeout=self._busy_timeout)
        except asyncio.TimeoutError:
            raise ProviderBusy("Another response is still being generated. Try again in a moment.")

    def _role_chain(self, role: str) -> list[ResolvedModel]:
        chain, seen, queue = [], set(), [role]
        while queue:
            r = queue.pop(0)
            if r in seen:
                continue
            seen.add(r)
            rm = self.registry.resolve(r)
            chain.append(rm)
            queue.extend(rm.fallback_roles)
        return chain

    async def chat_stream(self, req: ChatRequest) -> AsyncIterator[ChatChunk]:
        chain = self._role_chain(req.role)  # raises UnknownRoleError before taking the gate
        await self._acquire()
        try:
            last_error: LLMError | None = None
            for rm in chain:
                emitted = False
                try:
                    async for chunk in self._provider_for(rm).chat_stream(rm, req):
                        if chunk.text:
                            emitted = True
                        if chunk.done:
                            chunk = replace(chunk, model=chunk.model or rm.model)
                            self._recorder.record(rm.role, rm.provider, rm.model, chunk.usage)
                        yield chunk
                    return
                except _FALLBACK_ERRORS as exc:
                    if emitted:
                        raise  # never splice two models' output together
                    last_error = exc
                    log.warning("role '%s' failed before output (%s); trying fallback", rm.role, type(exc).__name__)
            assert last_error is not None
            raise last_error
        finally:
            self._gate.release()

    async def chat(self, req: ChatRequest) -> ChatResult:
        parts: list[str] = []
        final: ChatChunk | None = None
        async for chunk in self.chat_stream(req):
            parts.append(chunk.text)
            if chunk.done:
                final = chunk
        rm = self.registry.resolve(req.role)
        return ChatResult(
            text="".join(parts),
            finish_reason=final.finish_reason if final else None,
            usage=final.usage if final else None,
            model=(final.model if final else None) or rm.model,
            provider=rm.provider,
        )

    async def embed(self, role: str, texts: list[str]) -> list[list[float]]:
        rm = self.registry.resolve(role)
        await self._acquire()
        try:
            return await self._provider_for(rm).embed(rm, texts)
        finally:
            self._gate.release()

    async def status(self) -> dict:
        """Health and installed models per provider, and whether each role's model is installed."""
        provider_rows, installed = [], {}
        for name, provider in self.providers.items():
            health = await provider.health()
            provider_rows.append({"name": name, "ok": health.ok, "version": health.version, "detail": health.detail})
            if health.ok:
                try:
                    installed[name] = sorted(m.name for m in await provider.list_models())
                except LLMError as exc:
                    provider_rows[-1].update(ok=False, detail=str(exc))
        roles = []
        for role, rm in self.registry.roles.items():
            have = installed.get(rm.provider)
            roles.append({
                "role": role, "provider": rm.provider, "model": rm.model, "num_ctx": rm.num_ctx,
                "installed": None if have is None else is_installed(rm.model, have),
            })
        return {"providers": provider_rows, "installed": installed, "roles": roles}

    async def aclose(self) -> None:
        for p in self.providers.values():
            await p.aclose()
