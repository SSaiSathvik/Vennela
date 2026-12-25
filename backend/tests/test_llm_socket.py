"""Adapter tests over REAL sockets (local fake Ollama server, real httpx pooling, HTTP/1.1 keep-alive).

These guard the event-loop lifecycle: a provider is created, used and closed within one event loop.
Run under anyio's pytest plugin with a function-scoped async fixture, the same structure the live tests use."""
import asyncio

import pytest

from app.modules.llm.errors import ModelNotFound
from app.modules.llm.ollama import OllamaProvider
from app.modules.llm.registry import ModelRegistry
from app.modules.llm.service import LLMService
from app.modules.llm.types import ChatMessage, ChatRequest
from tests.support.fake_ollama import FakeOllamaServer

pytestmark = pytest.mark.anyio

REG = {
    "providers": {"ollama": {"type": "ollama"}},
    "roles": {
        "chat": {"provider": "ollama", "model": "m:1", "fallback": ["fast"]},
        "fast": {"provider": "ollama", "model": "m:2"},
        "embed": {"provider": "ollama", "model": "m:1"},
    },
}


@pytest.fixture(scope="module")
def server():
    with FakeOllamaServer(installed=("m:1", "m:2")) as s:
        yield s


@pytest.fixture
async def svc(server, anyio_backend):
    """Function-scoped ASYNC fixture: client created, used and closed in the test's own event loop."""
    service = LLMService(ModelRegistry.from_dict(REG), {"ollama": OllamaProvider(server.url)})
    service.loop_at_creation = asyncio.get_running_loop()
    try:
        yield service
    finally:
        await service.aclose()


def req(text="hi", role="chat"):
    return ChatRequest(role=role, messages=[ChatMessage("user", text)])


async def test_fixture_and_test_share_one_event_loop(svc):
    assert svc.loop_at_creation is asyncio.get_running_loop()


async def test_many_calls_in_one_loop_reuse_the_client(svc, server):
    for _ in range(5):
        assert (await svc.providers["ollama"].health()).ok
        res = await svc.chat(req())
        assert res.text.strip() == "hello from the fake server" and res.usage.completion_tokens == 5
        assert len(await svc.embed("embed", ["a", "b"])) == 2
    assert sum(1 for r in server.requests if r[1] == "/api/chat") >= 5


# Two consecutive tests, each with its OWN fixture instance and loop. Before the fix, the second test of a
# pair like this failed with "RuntimeError: Event loop is closed" because one client was shared across loops.
async def test_second_test_gets_a_fresh_working_service_a(svc):
    assert (await svc.chat(req())).text.strip()


async def test_second_test_gets_a_fresh_working_service_b(svc):
    assert (await svc.chat(req())).text.strip()
    assert (await svc.status())["providers"][0]["ok"] is True


async def test_status_lists_installed_models_over_real_http(svc):
    st = await svc.status()
    assert st["installed"]["ollama"] == ["m:1", "m:2"]
    assert {r["role"]: r["installed"] for r in st["roles"]} == {"chat": True, "fast": True, "embed": True}


async def test_missing_model_is_reported_over_real_http(server, anyio_backend):
    reg = {**REG, "roles": {**REG["roles"], "chat": {"provider": "ollama", "model": "absent:9"}}}
    service = LLMService(ModelRegistry.from_dict(reg), {"ollama": OllamaProvider(server.url)})
    try:
        with pytest.raises(ModelNotFound, match="ollama pull absent:9"):
            await service.chat(req())
    finally:
        await service.aclose()


async def test_aclose_is_idempotent(server, anyio_backend):
    p = OllamaProvider(server.url)
    assert (await p.health()).ok
    await p.aclose()
    await p.aclose()


def test_supported_pattern_works_across_separate_event_loops(server):
    """The supported way to use several event loops one after another: each loop builds, uses and closes its
    OWN provider. (Reusing one provider across loops is what raised 'Event loop is closed'.)"""
    async def one_round():
        p = OllamaProvider(server.url)
        try:
            assert (await p.health()).ok
            rm = REG_MODEL
            text = "".join([c.text async for c in p.chat_stream(rm, req())])
            assert text.strip() == "hello from the fake server"
        finally:
            await p.aclose()

    for _ in range(3):
        asyncio.run(one_round())


from app.modules.llm.types import ResolvedModel  # noqa: E402

REG_MODEL = ResolvedModel(role="chat", provider="ollama", model="m:1")
