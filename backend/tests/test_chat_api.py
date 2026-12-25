import json
import pytest

from app.main import app
from app.modules.llm.errors import ProviderTimeout
from app.modules.llm.factory import get_llm_service
from app.modules.llm.fake import FakeProvider
from app.modules.llm.registry import ModelRegistry
from app.modules.llm.service import LLMService
from tests.conftest import bearer


@pytest.fixture
def providers():
    registry = ModelRegistry.from_dict({
        "providers": {"a": {"type": "ollama"}, "b": {"type": "ollama"}},
        "roles": {"chat": {"model": "big", "provider": "a", "fallback": ["fast"]},
                  "fast": {"model": "small", "provider": "b"}}})
    first, second = FakeProvider("first answer"), FakeProvider("second answer")
    service = LLMService(registry, {"a": first, "b": second})
    app.dependency_overrides[get_llm_service] = lambda: service
    try:
        yield first, second
    finally:
        app.dependency_overrides.pop(get_llm_service, None)


def send(client, tokens):
    r = client.post("/v1/chat", headers=bearer(tokens["access_token"]), json={"message": "hello"})
    assert r.status_code == 200 and r.headers["content-type"].startswith("application/x-ndjson")
    return [json.loads(line) for line in r.iter_lines()]


def test_auth_required(client, providers):
    assert client.post("/v1/chat", json={"message": "hello"}).status_code == 401
    assert not providers[0].calls


def test_stream(client, tokens, providers):
    rows = send(client, tokens)
    assert [row["text"] for row in rows] == ["first ", "answer", ""]
    assert rows[-1]["done"] and rows[-1]["model"] == "big"


def test_timeout_before_output(client, tokens, providers):
    providers[0].fail_before_first = ProviderTimeout("timeout")
    rows = send(client, tokens)
    assert rows[-1]["model"] == "small"
    assert "".join(r["text"] for r in rows) == "second answer"


def test_no_splicing(client, tokens, providers):
    providers[0].fail_after_tokens = (1, ProviderTimeout("private detail"))
    rows = send(client, tokens)
    assert rows[0]["text"] == "first "
    assert rows[-1] == {"done": True, "error": "ProviderTimeout"}
    assert not providers[1].calls
