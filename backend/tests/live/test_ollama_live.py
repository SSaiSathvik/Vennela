"""Live checks against a real local Ollama. Skipped unless you run:  python -m pytest -m live

They use only fixed throwaway text (no personal data) and need the configured models pulled.

Lifecycle: each test gets its own function-scoped ASYNC fixture, so the httpx client is created, used and
closed in the same event loop as the test (anyio's pytest plugin runs both in one loop). Never share one
service across several asyncio.run() calls: its pooled connections belong to the first, already-closed loop.
"""
import time
import uuid

import anyio
import pytest

from app.modules.llm.factory import build_llm_service
from app.modules.llm.types import ChatMessage, ChatRequest
from tests.support import ollama_logs as ol

pytestmark = [pytest.mark.live, pytest.mark.anyio]


@pytest.fixture
async def svc(anyio_backend):
    service = build_llm_service()
    try:
        yield service
    finally:
        await service.aclose()


async def _require_installed(svc, role):
    status = await svc.status()
    if not status["providers"][0]["ok"]:
        pytest.skip(status["providers"][0]["detail"])
    row = next(r for r in status["roles"] if r["role"] == role)
    if not row["installed"]:
        pytest.skip(f"model for role '{role}' is not installed: run  ollama pull {row['model']}")


async def test_ollama_reachable(svc):
    health = await svc.providers["ollama"].health()
    assert health.ok, health.detail


async def test_chat_stream_produces_text(svc):
    await _require_installed(svc, "chat")
    req = ChatRequest(role="chat", max_tokens=30, messages=[ChatMessage("user", "Say hello in one short sentence.")])
    res = await svc.chat(req)
    assert res.text.strip() and res.usage and res.usage.completion_tokens


async def test_embeddings_have_consistent_dimension(svc):
    await _require_installed(svc, "embed")
    vecs = await svc.embed("embed", ["hello", "నమస్కారం"])
    assert len(vecs) == 2 and len(vecs[0]) == len(vecs[1]) > 0


async def test_prompt_text_is_not_written_to_ollama_logs(svc):
    """Sends a unique marker, then looks for it in Ollama's own log files.

    What this proves: with Ollama's CURRENT logging settings, this prompt text did not appear in the log
    files below within a few seconds of the request, AND Ollama did log the request itself (so the logs
    were demonstrably being written). If the request never shows up in the logs the result is
    INCONCLUSIVE and the test skips instead of passing.
    What it does not prove: behaviour with OLLAMA_DEBUG on, logs written elsewhere (e.g. a terminal if you
    run `ollama serve` by hand), other Ollama versions, or anything about prompts held in RAM."""
    await _require_installed(svc, "fast")
    files = ol.candidate_log_files()
    if not files:
        pytest.skip("No Ollama log files found (looked in %LOCALAPPDATA%\\Ollama and ~/.ollama/logs)")
    before = ol.snapshot(files)
    marker = f"PAI-LOG-MARKER-{uuid.uuid4().hex}"
    await svc.chat(ChatRequest(role="fast", max_tokens=5, messages=[ChatMessage("user", f"Repeat: {marker}")]))

    deadline = time.monotonic() + 8
    while True:
        files = ol.candidate_log_files()
        verdict = ol.evaluate(ol.new_text_since(before, files), marker)
        if verdict != "inconclusive" or time.monotonic() > deadline:
            break
        await anyio.sleep(0.5)

    if verdict == "inconclusive":
        pytest.skip("Inconclusive: the request never appeared in the Ollama log files, so absence proves nothing")
    assert verdict == "clean", f"prompt text was written to an Ollama log in {[f.name for f in files]}"
