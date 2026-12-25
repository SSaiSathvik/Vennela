from __future__ import annotations

from functools import lru_cache
from pathlib import Path

from app.core.config import get_settings
from app.modules.llm.errors import ConfigError
from app.modules.llm.ollama import OllamaProvider
from app.modules.llm.registry import ModelRegistry
from app.modules.llm.service import LLMService

DEFAULT_MODELS_CONFIG = Path(__file__).resolve().parents[3] / "config" / "models.toml"


def build_llm_service(models_config: str | Path | None = None) -> LLMService:
    settings = get_settings()
    path = Path(models_config or settings.models_config or DEFAULT_MODELS_CONFIG)
    registry = ModelRegistry.from_file(path)
    providers = {}
    for name, cfg in registry.providers.items():
        if cfg["type"] != "ollama":
            raise ConfigError(f"Provider '{name}' has unsupported type '{cfg['type']}'")
        providers[name] = OllamaProvider(
            settings.ollama_base_url or cfg.get("base_url", "http://127.0.0.1:11434"),
            connect_timeout=float(cfg.get("connect_timeout_s", 3)),
            read_timeout=float(cfg.get("read_timeout_s", 120)),
            allow_remote=settings.allow_remote_provider,
        )
    return LLMService(registry, providers)


@lru_cache
def get_llm_service() -> LLMService:
    """FastAPI dependency (cached). Tests override it with a FakeProvider-backed service."""
    return build_llm_service()
