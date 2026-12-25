"""Local chat service replay using an isolated, scripted Ollama endpoint."""
import asyncio
import logging
import os
import secrets
import tempfile

from tests.support.fake_ollama import FakeOllamaServer


async def demo():
    logging.getLogger("llm").setLevel(logging.ERROR)
    from app.modules.llm.factory import build_llm_service
    from app.modules.llm.types import ChatMessage, ChatRequest
    prompt = "What is the insertion cost in a binary heap?"
    reply = "O(log n). A new node can rise at most the height of the heap."
    print("Scripted Ollama replies | local test only")
    print("You:", prompt)
    for models in [("gemma3:4b", "gemma3:1b"), ("gemma3:1b",)]:
        with FakeOllamaServer(installed=models, reply=reply) as server:
            from app.core.config import get_settings
            os.environ["PAI_OLLAMA_BASE_URL"] = server.url
            get_settings.cache_clear()
            service = build_llm_service()
            try:
                print("Available:", ", ".join(models))
                request = ChatRequest(role="chat", messages=[ChatMessage("user", prompt)])
                print("Vennela: ", end="", flush=True)
                async for chunk in service.chat_stream(request):
                    print(chunk.text, end="", flush=True)
                    if chunk.text:
                        await asyncio.sleep(.09)  # Pace the replay for readability.
                    if chunk.done:
                        print()
                        assert chunk.model == models[0]
                route = [body["model"] for _, path, body in server.requests if path == "/api/chat"]
                print("Route:", " -> ".join(route))
                assert route == (["gemma3:4b"] if len(models) == 2 else ["gemma3:4b", "gemma3:1b"])
            finally:
                await service.aclose()


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as tmp:
        os.environ["PAI_SECRET_KEY"] = secrets.token_urlsafe(48)
        os.environ["PAI_DATABASE_URL"] = f"sqlite:///{tmp}/demo.db"
        asyncio.run(demo())
