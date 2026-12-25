"""Authenticated, stateless chat over newline-delimited JSON."""
import json
from contextlib import aclosing

from fastapi import APIRouter, Depends
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

from app.api.deps import CurrentAuth, get_current_auth
from app.modules.llm.errors import LLMError
from app.modules.llm.factory import get_llm_service
from app.modules.llm.service import LLMService
from app.modules.llm.types import ChatMessage, ChatRequest

router = APIRouter(tags=["chat"])


class Prompt(BaseModel):
    message: str = Field(min_length=1, max_length=8000, pattern=r"\S")


@router.post("/chat", response_class=StreamingResponse)
async def chat(body: Prompt, _: CurrentAuth = Depends(get_current_auth),
               service: LLMService = Depends(get_llm_service)):
    """Read through the terminal done event and check for an error field."""
    request = ChatRequest(role="chat", messages=[ChatMessage("user", body.message)])

    async def events():
        try:
            async with aclosing(service.chat_stream(request)) as stream:
                async for chunk in stream:
                    yield json.dumps({"text": chunk.text, "done": chunk.done,
                                      "model": chunk.model}, ensure_ascii=False) + "\n"
                    if chunk.done:
                        return
        except LLMError as exc:
            yield json.dumps({"error": type(exc).__name__, "done": True}) + "\n"
            return
        yield '{"error":"IncompleteStream","done":true}\n'

    return StreamingResponse(events(), media_type="application/x-ndjson")
