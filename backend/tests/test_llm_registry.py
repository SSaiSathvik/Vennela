import re
from pathlib import Path

import pytest

from app.modules.llm.errors import ConfigError, UnknownRoleError
from app.modules.llm.factory import DEFAULT_MODELS_CONFIG
from app.modules.llm.registry import ModelRegistry

GOOD = {
    "providers": {"ollama": {"type": "ollama"}},
    "roles": {
        "chat": {"provider": "ollama", "model": "m1", "fallback": ["fast"]},
        "fast": {"provider": "ollama", "model": "m2", "num_ctx": 2048, "temperature": 0.2, "think": False},
    },
}


def _with(**role_overrides):
    data = {"providers": dict(GOOD["providers"]), "roles": {k: dict(v) for k, v in GOOD["roles"].items()}}
    for k, v in role_overrides.items():
        data["roles"][k].update(v)
    return data


def test_default_config_loads_and_has_required_roles():
    reg = ModelRegistry.from_file(DEFAULT_MODELS_CONFIG)
    assert {"chat", "fast", "extract", "embed"} <= set(reg.roles)
    assert reg.resolve("chat").num_ctx == 4096  # decided default
    assert reg.benchmark["chat"]


def test_resolve_and_defaults():
    reg = ModelRegistry.from_dict(GOOD)
    chat, fast = reg.resolve("chat"), reg.resolve("fast")
    assert (chat.model, chat.num_ctx, chat.fallback_roles, chat.keep_alive) == ("m1", 4096, ("fast",), "5m")
    assert (fast.num_ctx, fast.temperature, fast.think) == (2048, 0.2, False)


def test_unknown_role():
    with pytest.raises(UnknownRoleError, match="Defined roles"):
        ModelRegistry.from_dict(GOOD).resolve("nope")


@pytest.mark.parametrize("bad", [
    {"chat": {"provider": "missing"}},
    {"chat": {"model": ""}},
    {"chat": {"num_ctx": 10}},
    {"chat": {"num_ctx": True}},
    {"chat": {"temperature": 5}},
    {"chat": {"max_tokens": 0}},
    {"chat": {"think": "yes"}},
    {"chat": {"fallback": ["ghost"]}},
    {"chat": {"fallback": ["chat"]}},
    {"chat": {"fallback": "fast"}},
])
def test_invalid_role_config_rejected(bad):
    with pytest.raises(ConfigError):
        ModelRegistry.from_dict(_with(**bad))


def test_structural_errors(tmp_path):
    with pytest.raises(ConfigError):
        ModelRegistry.from_dict({"roles": GOOD["roles"]})
    with pytest.raises(ConfigError):
        ModelRegistry.from_dict({"providers": GOOD["providers"]})
    with pytest.raises(ConfigError):
        ModelRegistry.from_dict({**GOOD, "providers": {"x": {}}})
    with pytest.raises(ConfigError):
        ModelRegistry.from_dict({**GOOD, "benchmark": {"chat": "not-a-list"}})
    with pytest.raises(ConfigError, match="not found"):
        ModelRegistry.from_file(tmp_path / "missing.toml")
    broken = tmp_path / "broken.toml"
    broken.write_text("[roles\n")
    with pytest.raises(ConfigError, match="TOML"):
        ModelRegistry.from_file(broken)


def test_no_model_names_hardcoded_in_application_code():
    """Model tags may appear only in config/models.toml, never in app/ source."""
    reg = ModelRegistry.from_file(DEFAULT_MODELS_CONFIG)
    tags = {r.model for r in reg.roles.values()} | {t for v in reg.benchmark.values() for t in v}
    app_dir = Path(__file__).resolve().parents[1] / "app"
    offenders = []
    for py in app_dir.rglob("*.py"):
        text = py.read_text(encoding="utf-8")
        for tag in tags:
            if re.search(rf"(?<![\w.-]){re.escape(tag)}(?![\w.-])", text):
                offenders.append((py.name, tag))
    assert offenders == []
