"""Model-name normalization. ONE implementation, used by status, the fake provider and the benchmark.

Ollama stores a model pulled without a tag as `name:latest`, and `ollama list` shows it that way, while
configuration may say just `name`. Both refer to the same model. Rule: if the last path segment has no ':tag',
the tag is `latest`. Explicit tags are never altered, and a bare name never matches a different tag
(`family` means `family:latest`, never `family:small`)."""
from __future__ import annotations

from collections.abc import Iterable


def normalize_model_name(name: str) -> str:
    name = (name or "").strip()
    if not name:
        return ""
    last_segment = name.rsplit("/", 1)[-1]  # a ':' before the last '/' is a registry port, not a tag
    return name if ":" in last_segment else f"{name}:latest"


def same_model(a: str, b: str) -> bool:
    na, nb = normalize_model_name(a), normalize_model_name(b)
    return bool(na) and na == nb


def is_installed(model: str, installed: Iterable[str]) -> bool:
    target = normalize_model_name(model)
    return bool(target) and any(normalize_model_name(n) == target for n in installed)
