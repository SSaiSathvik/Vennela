import asyncio

import pytest

from app.modules.llm.errors import (
    ModelNotFound,
    ProviderBusy,
    ProviderProtocolError,
    ProviderRequestError,
    ProviderUnavailable,
    UnknownRoleError,
)
from app.modules.llm.fake import FakeProvider
from app.modules.llm.registry import ModelRegistry
from app.modules.llm.service import LLMService
from app.modules.llm.types import ChatMessage, ChatRequest

REG = {
    "providers": {"p": {"type": "ollama"}},
    "roles": {
        "chat": {"provider": "p", "model": "big", "fallback": ["fast"]},
        "fast": {"provider": "p", "model": "small"},
        "embed": {"provider": "p", "model": "emb"},
    },
}


def make(provider, **kw):
    return LLMService(ModelRegistry.from_dict(REG), {"p": provider}, **kw)


def req(text="hello there", role="chat", **kw):
    return ChatRequest(role=role, messages=[ChatMessage("user", text)], **kw)


async def collect(svc, r):
    return [c async for c in svc.chat_stream(r)]


def test_streams_text_then_single_final_chunk_with_usage_and_model():
    chunks = asyncio.run(collect(make(FakeProvider("one two three")), req()))
    assert "".join(c.text for c in chunks) == "one two three"
    assert [c.done for c in chunks].count(True) == 1 and chunks[-1].done
    assert chunks[-1].model == "big" and chunks[-1].usage.completion_tokens == 3


def test_chat_collects_result():
    res = asyncio.run(make(FakeProvider("a b")).chat(req()))
    assert (res.text, res.model, res.provider, res.finish_reason) == ("a b", "big", "p", "stop")


def test_fallback_when_primary_model_missing_before_output():
    fake = FakeProvider("from fallback", installed=["small"])
    chunks = asyncio.run(collect(make(fake), req()))
    assert "".join(c.text for c in chunks) == "from fallback"
    assert chunks[-1].model == "small"
    assert [m for m, _ in fake.calls] == ["big", "small"]


def test_fallback_on_unreachable_provider_before_output():
    fake = FakeProvider("x", fail_before_first=ProviderUnavailable("down"))
    with pytest.raises(ProviderUnavailable):  # fallback also fails -> original error surfaces
        asyncio.run(collect(make(fake), req()))
    assert len(fake.calls) == 2


def test_no_fallback_after_text_was_emitted():
    fake = FakeProvider("a b c d", fail_after_tokens=(2, ProviderUnavailable("dropped")))
    got = []

    async def go():
        async for c in make(fake).chat_stream(req()):
            got.append(c.text)

    with pytest.raises(ProviderUnavailable):
        asyncio.run(go())
    assert "".join(got) == "a b "
    assert len(fake.calls) == 1  # never spliced a second model's output


def test_non_fallback_errors_propagate_immediately():
    fake = FakeProvider(fail_before_first=ProviderProtocolError("bad stream"))
    with pytest.raises(ProviderProtocolError):
        asyncio.run(collect(make(fake), req()))
    assert len(fake.calls) == 1
    fake2 = FakeProvider(fail_before_first=ProviderRequestError("bad request"))
    with pytest.raises(ProviderRequestError):
        asyncio.run(collect(make(fake2), req()))


def test_unknown_role_fails_before_taking_the_gate():
    svc = make(FakeProvider())
    with pytest.raises(UnknownRoleError):
        asyncio.run(collect(svc, req(role="nope")))
    assert asyncio.run(collect(svc, req()))  # gate still free


def test_only_one_generation_at_a_time_second_gets_busy():
    async def go():
        svc = make(FakeProvider("a b c d e f", token_delay=0.05), busy_timeout=0.05)
        first = asyncio.create_task(collect(svc, req()))
        await asyncio.sleep(0.02)
        with pytest.raises(ProviderBusy):
            await collect(svc, req())
        assert len(await first) > 0
        return await collect(svc, req())  # free again afterwards

    assert asyncio.run(go())


def test_gate_released_after_cancellation_and_after_error():
    async def go():
        svc = make(FakeProvider("a b c d e f g h", token_delay=0.05), busy_timeout=0.05)
        task = asyncio.create_task(collect(svc, req()))
        await asyncio.sleep(0.08)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        await collect(svc, req())  # would raise ProviderBusy if the gate leaked

        bad = make(FakeProvider(fail_before_first=ProviderProtocolError("x")), busy_timeout=0.05)
        with pytest.raises(ProviderProtocolError):
            await collect(bad, req())
        with pytest.raises(ProviderProtocolError):
            await collect(bad, req())  # still not busy

    asyncio.run(go())


def test_embed_deterministic_and_shape():
    svc = make(FakeProvider())
    a = asyncio.run(svc.embed("embed", ["x", "y"]))
    b = asyncio.run(svc.embed("embed", ["x", "y"]))
    assert a == b and len(a) == 2 and len(a[0]) == 8 and a[0] != a[1]


def test_status_reports_installed_roles():
    st = asyncio.run(make(FakeProvider(installed=["big", "emb"])).status())
    by_role = {r["role"]: r["installed"] for r in st["roles"]}
    assert by_role == {"chat": True, "fast": False, "embed": True}
    assert st["providers"][0]["ok"] is True


def test_status_when_provider_down_is_not_an_error():
    st = asyncio.run(make(FakeProvider(healthy=False)).status())
    assert st["providers"][0]["ok"] is False
    assert all(r["installed"] is None for r in st["roles"])


def test_usage_logging_never_contains_prompt_or_reply_text(caplog):
    import logging
    secret = "SECRET-MARKER-12345"
    with caplog.at_level(logging.INFO):
        asyncio.run(make(FakeProvider(f"reply {secret}")).chat(req(f"prompt {secret}")))
    assert "llm_usage" in caplog.text
    assert secret not in caplog.text
