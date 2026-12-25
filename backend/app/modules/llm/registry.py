"""Reads config/models.toml (stdlib tomllib, no extra dependency) and resolves roles to models."""
from __future__ import annotations

import tomllib
from dataclasses import dataclass, field
from pathlib import Path

from app.modules.llm.errors import ConfigError, UnknownRoleError
from app.modules.llm.types import ResolvedModel


@dataclass
class ModelRegistry:
    providers: dict[str, dict]
    roles: dict[str, ResolvedModel]
    benchmark: dict[str, list[str]] = field(default_factory=dict)

    def resolve(self, role: str) -> ResolvedModel:
        try:
            return self.roles[role]
        except KeyError:
            raise UnknownRoleError(f"Unknown model role '{role}'. Defined roles: {', '.join(sorted(self.roles))}")

    @classmethod
    def from_file(cls, path: str | Path) -> "ModelRegistry":
        p = Path(path)
        try:
            data = tomllib.loads(p.read_text(encoding="utf-8"))
        except FileNotFoundError:
            raise ConfigError(f"Model config not found: {p}")
        except tomllib.TOMLDecodeError as exc:
            raise ConfigError(f"Model config is not valid TOML: {exc}")
        return cls.from_dict(data)

    @classmethod
    def from_dict(cls, data: dict) -> "ModelRegistry":
        providers = data.get("providers")
        if not isinstance(providers, dict) or not providers:
            raise ConfigError("Model config needs at least one [providers.<name>] table")
        for name, cfg in providers.items():
            if not isinstance(cfg, dict) or "type" not in cfg:
                raise ConfigError(f"Provider '{name}' needs a 'type'")

        raw_roles = data.get("roles")
        if not isinstance(raw_roles, dict) or not raw_roles:
            raise ConfigError("Model config needs at least one [roles.<name>] table")

        roles: dict[str, ResolvedModel] = {}
        for role, cfg in raw_roles.items():
            if not isinstance(cfg, dict):
                raise ConfigError(f"Role '{role}' must be a table")
            provider, model = cfg.get("provider"), cfg.get("model")
            if provider not in providers:
                raise ConfigError(f"Role '{role}' references unknown provider '{provider}'")
            if not isinstance(model, str) or not model.strip():
                raise ConfigError(f"Role '{role}' needs a non-empty 'model'")
            num_ctx = cfg.get("num_ctx", 4096)
            if not isinstance(num_ctx, int) or isinstance(num_ctx, bool) or not 512 <= num_ctx <= 131072:
                raise ConfigError(f"Role '{role}': num_ctx must be an integer between 512 and 131072")
            temperature = cfg.get("temperature")
            if temperature is not None and (not isinstance(temperature, (int, float)) or not 0 <= temperature <= 2):
                raise ConfigError(f"Role '{role}': temperature must be between 0 and 2")
            max_tokens = cfg.get("max_tokens")
            if max_tokens is not None and (not isinstance(max_tokens, int) or max_tokens <= 0):
                raise ConfigError(f"Role '{role}': max_tokens must be a positive integer")
            think = cfg.get("think")
            if think is not None and not isinstance(think, bool):
                raise ConfigError(f"Role '{role}': think must be true or false")
            fallback = cfg.get("fallback", [])
            if not isinstance(fallback, list) or not all(isinstance(f, str) for f in fallback):
                raise ConfigError(f"Role '{role}': fallback must be a list of role names")
            roles[role] = ResolvedModel(
                role=role,
                provider=provider,
                model=model.strip(),
                num_ctx=num_ctx,
                temperature=float(temperature) if temperature is not None else None,
                max_tokens=max_tokens,
                keep_alive=str(cfg.get("keep_alive", "5m")),
                think=think,
                fallback_roles=tuple(fallback),
            )

        for role, rm in roles.items():
            for fb in rm.fallback_roles:
                if fb not in roles:
                    raise ConfigError(f"Role '{role}': fallback role '{fb}' is not defined")
                if fb == role:
                    raise ConfigError(f"Role '{role}' cannot fall back to itself")

        bench = data.get("benchmark", {})
        if not isinstance(bench, dict) or not all(
            isinstance(v, list) and all(isinstance(x, str) for x in v) for v in bench.values()
        ):
            raise ConfigError("[benchmark] must map role names to lists of model tags")
        return cls(providers=providers, roles=roles, benchmark=bench)
