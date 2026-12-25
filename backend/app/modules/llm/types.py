"""Provider-neutral data types. Application code uses model ROLES ("chat", "fast", ...), never model names."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal

Role = Literal["system", "user", "assistant"]


@dataclass(frozen=True)
class ChatMessage:
    role: Role
    content: str


@dataclass(frozen=True)
class ChatRequest:
    role: str  # a model role from config/models.toml, NOT a model name
    messages: list[ChatMessage]
    temperature: float | None = None
    max_tokens: int | None = None
    json_schema: dict[str, Any] | None = None
    stop: list[str] = field(default_factory=list)


@dataclass(frozen=True)
class Usage:
    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    load_ms: float | None = None  # model load time reported by the runtime
    ttft_ms: float | None = None  # wall-clock time to first generated token (includes load)
    total_ms: float | None = None
    tokens_per_second: float | None = None


@dataclass(frozen=True)
class ChatChunk:
    text: str = ""
    done: bool = False
    finish_reason: str | None = None
    usage: Usage | None = None
    model: str | None = None  # set on the final chunk


@dataclass(frozen=True)
class ChatResult:
    text: str
    finish_reason: str | None
    usage: Usage | None
    model: str | None
    provider: str | None


@dataclass(frozen=True)
class ModelInfo:
    name: str
    size_bytes: int | None = None
    parameter_size: str | None = None
    quantization: str | None = None


@dataclass(frozen=True)
class ProviderHealth:
    ok: bool
    version: str | None = None
    detail: str | None = None


@dataclass(frozen=True)
class ResolvedModel:
    """A role resolved from configuration."""

    role: str
    provider: str
    model: str
    num_ctx: int = 4096
    temperature: float | None = None
    max_tokens: int | None = None
    keep_alive: str = "5m"
    think: bool | None = None
    fallback_roles: tuple[str, ...] = ()
