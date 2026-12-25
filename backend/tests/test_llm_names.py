import asyncio

import pytest

from app.modules.llm.errors import ModelNotFound
from app.modules.llm.fake import FakeProvider
from app.modules.llm.names import is_installed, normalize_model_name, same_model
from app.modules.llm.registry import ModelRegistry
from app.modules.llm.service import LLMService
from app.modules.llm.types import ChatMessage, ChatRequest


def test_bare_name_equals_latest_tag_both_ways():
    assert same_model("bge-m3", "bge-m3:latest") and same_model("bge-m3:latest", "bge-m3")
    assert normalize_model_name("bge-m3") == "bge-m3:latest"
    assert is_installed("bge-m3", ["gemma3:4b", "bge-m3:latest"])  # the exact case from `ollama list`
    assert is_installed("bge-m3:latest", ["bge-m3"])


@pytest.mark.parametrize("name", ["gemma3:4b", "gemma3:12b", "qwen3:1.7b", "bge-m3:latest", "llama3.2:3b"])
def test_explicitly_tagged_names_are_unchanged(name):
    assert normalize_model_name(name) == name


def test_namespaced_models():
    assert normalize_model_name("hf.co/user/model:Q4_K_M") == "hf.co/user/model:Q4_K_M"  # tag kept
    assert normalize_model_name("hf.co/user/model") == "hf.co/user/model:latest"
    assert normalize_model_name("localhost:5000/team/model") == "localhost:5000/team/model:latest"  # port is not a tag
    assert normalize_model_name("localhost:5000/team/model:v2") == "localhost:5000/team/model:v2"
    assert is_installed("hf.co/user/model:Q4_K_M", ["hf.co/user/model:Q4_K_M"])
    assert not is_installed("hf.co/user/model:Q4_K_M", ["hf.co/user/model:Q8_0"])
    assert not is_installed("hf.co/user/model", ["hf.co/user/model:Q4_K_M"])


def test_bare_name_never_matches_a_different_tag():
    assert not is_installed("gemma3", ["gemma3:4b"])
    assert not is_installed("gemma3", ["gemma3:1b", "gemma3:4b", "gemma3:12b"])
    assert not is_installed("gemma3:4b", ["gemma3:latest"])
    assert not is_installed("gemma3:4b", ["gemma3:12b", "gemma3:1b"])
    assert not same_model("gemma3", "gemma3:4b")
    assert is_installed("gemma3", ["gemma3:latest"])


def test_blank_names_never_match():
    assert normalize_model_name("") == "" and normalize_model_name("   ") == ""
    assert not same_model("", "") and not is_installed("", ["", "x:latest"])
    assert normalize_model_name("  bge-m3  ") == "bge-m3:latest"


REG = {
    "providers": {"p": {"type": "ollama"}},
    "roles": {"chat": {"provider": "p", "model": "gemma3:4b"}, "embed": {"provider": "p", "model": "bge-m3"}},
}


def test_status_regression_bge_m3_latest_installed_bare_name_configured():
    """The reported bug: `ollama list` shows bge-m3:latest, config says bge-m3."""
    svc = LLMService(ModelRegistry.from_dict(REG), {"p": FakeProvider(installed=["gemma3:4b", "bge-m3:latest"])})
    st = asyncio.run(svc.status())
    assert {r["role"]: r["installed"] for r in st["roles"]} == {"chat": True, "embed": True}
    assert st["installed"]["p"] == ["bge-m3:latest", "gemma3:4b"]  # raw names are reported untouched


def test_status_still_reports_genuinely_missing_models():
    svc = LLMService(ModelRegistry.from_dict(REG), {"p": FakeProvider(installed=["gemma3:1b", "bge-m3:latest"])})
    st = asyncio.run(svc.status())
    assert {r["role"]: r["installed"] for r in st["roles"]} == {"chat": False, "embed": True}


def test_fake_provider_resolves_bare_names_like_ollama_and_still_rejects_missing():
    fake = FakeProvider("hi", installed=["bge-m3:latest"])
    svc = LLMService(ModelRegistry.from_dict(REG), {"p": fake})
    req = ChatRequest(role="embed", messages=[ChatMessage("user", "x")])
    assert asyncio.run(svc.chat(req)).text == "hi"  # bare 'bge-m3' found as bge-m3:latest
    req_missing = ChatRequest(role="chat", messages=[ChatMessage("user", "x")])
    with pytest.raises(ModelNotFound):
        asyncio.run(svc.chat(req_missing))
