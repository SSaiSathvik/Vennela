"""End-to-end check of the privacy-log test's FLOW (snapshot -> real chat over a socket -> scan -> verdict),
using a fake Ollama that writes (or leaks into) a log file. Proves the live test can detect a leak, can say
'clean' only when the request was really logged, and says 'inconclusive' otherwise."""
import uuid

import pytest

from app.modules.llm.ollama import OllamaProvider
from app.modules.llm.types import ChatMessage, ChatRequest, ResolvedModel
from tests.support import ollama_logs as ol
from tests.support.fake_ollama import FakeOllamaServer

pytestmark = pytest.mark.anyio
RM = ResolvedModel(role="fast", provider="ollama", model="m:1")


async def _verdict(tmp_path, **server_kwargs):
    log = tmp_path / "server.log"
    log.write_text("startup line\n")
    marker = f"PAI-LOG-MARKER-{uuid.uuid4().hex}"
    with FakeOllamaServer(log_path=log, **server_kwargs) as srv:
        before = ol.snapshot([log])
        p = OllamaProvider(srv.url)
        try:
            req = ChatRequest(role="fast", messages=[ChatMessage("user", f"Repeat: {marker}")])
            async for _ in p.chat_stream(RM, req):
                pass
        finally:
            await p.aclose()
    return ol.evaluate(ol.new_text_since(before, [log]), marker)


async def test_clean_when_server_logs_request_but_not_prompt(tmp_path):
    assert await _verdict(tmp_path) == "clean"


async def test_leak_is_detected_when_server_echoes_prompt(tmp_path):
    assert await _verdict(tmp_path, leak_prompts=True) == "leaked"


async def test_inconclusive_when_server_logs_nothing(tmp_path):
    log = tmp_path / "server.log"
    log.write_text("startup line\n")
    marker = f"PAI-LOG-MARKER-{uuid.uuid4().hex}"
    with FakeOllamaServer() as srv:  # no log_path: nothing is written
        before = ol.snapshot([log])
        p = OllamaProvider(srv.url)
        try:
            async for _ in p.chat_stream(RM, ChatRequest(role="fast", messages=[ChatMessage("user", marker)])):
                pass
        finally:
            await p.aclose()
    assert ol.evaluate(ol.new_text_since(before, [log]), marker) == "inconclusive"
