from functools import lru_cache

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Environment-driven settings (prefix PAI_). No secrets live in source code."""

    model_config = SettingsConfigDict(env_prefix="PAI_", env_file=".env", extra="ignore")

    env: str = "dev"
    database_url: str = "sqlite:///./data/personal_ai.db"
    secret_key: str = Field(min_length=32)
    access_token_minutes: int = 15
    refresh_token_days: int = 30
    max_failed_logins: int = 5
    lockout_minutes: int = 15
    cors_origins: list[str] = ["http://localhost:3000"]
    models_config: str | None = None  # path to a models.toml; default is backend/config/models.toml
    ollama_base_url: str | None = None  # overrides base_url in models.toml
    allow_remote_provider: bool = False  # keep False: the app is offline-first, loopback only


@lru_cache
def get_settings() -> Settings:
    return Settings()
