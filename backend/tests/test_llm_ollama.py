import asyncio
import json

import httpx
import pytest

from app.modules.llm.errors import (
    ConfigError,
    ModelNotFound,
    ProviderProtocolError,
    ProviderRequestError,
    ProviderTimeout,
    ProviderUnavailable,
)
from app.modules.llm.ollama import OllamaProvider
from app.modules.llm.types import ChatMessage, ChatRequest, ResolvedModel

RM = ResolvedModel(role="chat", provider="ollama", model="m:1", num_ctx=4096, temperature=0.5, keep_alive="7m")


def ndjson(*objs):
    return ("\n".join(json.dumps(o) for o in objs) + "\n").encode()


def provider(handler):
    return OllamaProvider(transport=httpx.MockTransport(handler))


def chat_req(**kw):
    return ChatRequest(role="chat", messages=[ChatMessage("user", "hi")], **kw)


async def collect(p, r=None, model=RM):
    return [c async for c in p.chat_stream(model, r or chat_req())]


FINAL = {"message": {"content": ""}, "done": True, "done_reason": "stop", "prompt_eval_count": 5,
         "eval_count": 20, "eval_duration": 2_000_000_000, "load_duration": 1_500_000_000,
         "total_duration": 4_000_000_000}


def test_stream_parsing_usage_and_ignoring_thinking():
    body = ndjson(
        {"message": {"role": "assistant", "content": "", "thinking": "secret reasoning"}, "done": False},
        {"message": {"content": "Hel"}, "done": False},
        {"message": {"content": "lo"}, "done": False},
        FINAL,
    )
    chunks = asyncio.run(collect(provider(lambda r: httpx.Response(200, content=body))))
    assert "".join(c.text for c in chunks) == "Hello"
    assert "secret reasoning" not in "".join(c.text for c in chunks)
    u = chunks[-1].usage
    assert chunks[-1].done and chunks[-1].finish_reason == "stop" and chunks[-1].model == "m:1"
    assert (u.prompt_tokens, u.completion_tokens) == (5, 20)
    assert u.tokens_per_second == pytest.approx(10.0) and u.load_ms == pytest.approx(1500.0)
    assert u.ttft_ms is not None and u.total_ms >= u.ttft_ms


def test_request_body_options():
    seen = {}

    def handler(request):
        seen["path"], seen["body"] = request.url.path, json.loads(request.content)
        return httpx.Response(200, content=ndjson(FINAL))

    schema = {"type": "object"}
    asyncio.run(collect(provider(handler), chat_req(max_tokens=50, stop=["END"], json_schema=schema)))
    b = seen["body"]
    assert seen["path"] == "/api/chat" and b["model"] == "m:1" and b["stream"] is True
    assert b["options"] == {"num_ctx": 4096, "temperature": 0.5, "num_predict": 50, "stop": ["END"]}
    assert b["keep_alive"] == "7m" and b["format"] == schema
    assert "think" not in b  # only sent when configured
    assert b["messages"] == [{"role": "user", "content": "hi"}]


def test_think_option_sent_only_when_configured_and_request_overrides_temperature():
    seen = {}

    def handler(request):
        seen["body"] = json.loads(request.content)
        return httpx.Response(200, content=ndjson(FINAL))

    rm = ResolvedModel(role="chat", provider="ollama", model="q", think=False, temperature=0.9)
    asyncio.run(collect(provider(handler), chat_req(temperature=0.1), model=rm))
    assert seen["body"]["think"] is False and seen["body"]["options"]["temperature"] == 0.1


def test_404_is_model_not_found_with_pull_hint():
    p = provider(lambda r: httpx.Response(404, json={"error": "model 'm:1' not found"}))
    with pytest.raises(ModelNotFound, match="ollama pull m:1"):
        asyncio.run(collect(p))


def test_other_4xx_is_request_error_and_5xx_protocol_error():
    with pytest.raises(ProviderRequestError):
        asyncio.run(collect(provider(lambda r: httpx.Response(400, json={"error": "bad option"}))))
    with pytest.raises(ProviderProtocolError):
        asyncio.run(collect(provider(lambda r: httpx.Response(500, json={"error": "boom"}))))


def test_connection_refused_is_unavailable_and_timeout_is_timeout():
    def refuse(request):
        raise httpx.ConnectError("refused")

    def slow(request):
        raise httpx.ReadTimeout("slow")

    with pytest.raises(ProviderUnavailable, match="Start Ollama"):
        asyncio.run(collect(provider(refuse)))
    with pytest.raises(ProviderTimeout):
        asyncio.run(collect(provider(slow)))


def test_error_line_mid_stream_malformed_line_and_truncation():
    mid = ndjson({"message": {"content": "a"}, "done": False}, {"error": "out of memory"})
    got = []

    async def go(body):
        async for c in provider(lambda r: httpx.Response(200, content=body)).chat_stream(RM, chat_req()):
            got.append(c.text)

    with pytest.raises(ProviderProtocolError, match="out of memory"):
        asyncio.run(go(mid))
    assert got == ["a"]
    with pytest.raises(ProviderProtocolError, match="malformed"):
        asyncio.run(go(b'{"message": {"content": "a"}, "done": false}\nnot json\n'))
    with pytest.raises(ProviderProtocolError, match="without a final"):
        asyncio.run(go(ndjson({"message": {"content": "a"}, "done": False})))
    with pytest.raises(ProviderProtocolError):
        asyncio.run(go(b"[1,2,3]\n"))


def test_error_text_never_echoes_prompt():
    marker = "PROMPT-MARKER-999"
    p = provider(lambda r: httpx.Response(400, json={"error": "bad"}))
    with pytest.raises(ProviderRequestError) as exc:
        asyncio.run(collect(p, ChatRequest(role="chat", messages=[ChatMessage("user", marker)])))
    assert marker not in str(exc.value)


def test_embed_ok_and_validation():
    def ok(request):
        assert json.loads(request.content)["input"] == ["a", "b"]
        return httpx.Response(200, json={"embeddings": [[0.1, 0.2], [0.3, 0.4]]})

    assert asyncio.run(provider(ok).embed(RM, ["a", "b"])) == [[0.1, 0.2], [0.3, 0.4]]
    assert asyncio.run(provider(ok).embed(RM, [])) == []
    for bad in [{"embeddings": [[0.1]]}, {"embeddings": [[0.1], [0.1, 0.2]]}, {"embeddings": [[], []]}, {"nope": 1}]:
        with pytest.raises(ProviderProtocolError):
            asyncio.run(provider(lambda r, b=bad: httpx.Response(200, json=b)).embed(RM, ["a", "b"]))
    with pytest.raises(ModelNotFound):
        asyncio.run(provider(lambda r: httpx.Response(404, json={"error": "not found"})).embed(RM, ["a"]))


def test_health_models_and_running():
    def handler(request):
        return {
            "/api/version": httpx.Response(200, json={"version": "0.9.9"}),
            "/api/tags": httpx.Response(200, json={"models": [
                {"name": "a:1", "size": 123, "details": {"parameter_size": "4B", "quantization_level": "Q4_K_M"}},
                {"name": "b:2"}]}),
            "/api/ps": httpx.Response(200, json={"models": [{"name": "a:1", "size": 999}]}),
        }[request.url.path]

    p = provider(handler)
    h = asyncio.run(p.health())
    assert h.ok and h.version == "0.9.9"
    models = asyncio.run(p.list_models())
    assert [(m.name, m.parameter_size, m.quantization) for m in models] == [("a:1", "4B", "Q4_K_M"), ("b:2", None, None)]
    assert asyncio.run(p.running_models())[0]["size"] == 999


def test_health_when_ollama_not_running():
    def refuse(request):
        raise httpx.ConnectError("refused")

    h = asyncio.run(provider(refuse).health())
    assert h.ok is False and "Start Ollama" in h.detail
    with pytest.raises(ProviderUnavailable):
        asyncio.run(provider(refuse).list_models())


@pytest.mark.parametrize("url", ["http://127.0.0.1:11434", "http://localhost:11434", "http://[::1]:11434"])
def test_loopback_addresses_allowed(url):
    OllamaProvider(url)


@pytest.mark.parametrize("url", ["http://192.168.1.20:11434", "https://api.example.com", "http://0.0.0.0:11434"])
def test_non_loopback_refused_unless_explicitly_allowed(url):
    with pytest.raises(ConfigError, match="offline-first"):
        OllamaProvider(url)
    OllamaProvider(url, allow_remote=True)
