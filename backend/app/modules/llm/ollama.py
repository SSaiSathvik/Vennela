"""Ollama adapter (plain HTTP via httpx; no SDK). Loopback-only unless explicitly allowed."""
from __future__ import annotations

import json
import time
from collections.abc import AsyncIterator
from urllib.parse import urlparse

import httpx

from app.modules.llm.errors import (
    ConfigError,
    ModelNotFound,
    ProviderProtocolError,
    ProviderRequestError,
    ProviderTimeout,
    ProviderUnavailable,
)
from app.modules.llm.types import (
    ChatChunk,
    ChatRequest,
    ModelInfo,
    ProviderHealth,
    ResolvedModel,
    Usage,
)

LOOPBACK_HOSTS = {"127.0.0.1", "localhost", "::1"}


def require_loopback(base_url: str, allow_remote: bool = False) -> None:
    host = urlparse(base_url).hostname
    if host not in LOOPBACK_HOSTS and not allow_remote:
        raise ConfigError(
            f"Refusing non-local provider address '{host}'. This app is offline-first; "
            "set PAI_ALLOW_REMOTE_PROVIDER=true only if you really mean it."
        )


def _ms(ns: int | None) -> float | None:
    return ns / 1e6 if ns else None


class OllamaProvider:
    """Adapter for a local Ollama server.

    Event-loop lifecycle: the underlying httpx.AsyncClient keeps pooled keep-alive connections that belong
    to the event loop that first used them. A provider (and any LLMService holding it) must therefore be
    created, used and closed (`await aclose()`) inside ONE event loop. In the app that loop is uvicorn's;
    in tests use a function-scoped async fixture, never a shared object driven by several asyncio.run() calls.
    """

    name = "ollama"

    def __init__(
        self,
        base_url: str = "http://127.0.0.1:11434",
        *,
        connect_timeout: float = 3.0,
        read_timeout: float = 120.0,
        allow_remote: bool = False,
        transport: httpx.AsyncBaseTransport | None = None,
    ):
        require_loopback(base_url, allow_remote)
        self.base_url = base_url
        self._client = httpx.AsyncClient(
            trust_env=False,  # Keep local model requests independent of system proxy settings.
            base_url=base_url,
            transport=transport,
            timeout=httpx.Timeout(read_timeout, connect=connect_timeout),
        )

    async def aclose(self) -> None:
        await self._client.aclose()

    # ---- errors -------------------------------------------------------------------------
    def _not_running(self) -> ProviderUnavailable:
        return ProviderUnavailable(
            f"Ollama is not reachable at {self.base_url}. Start Ollama (on Windows, open the Ollama app) and retry."
        )

    def _http_error(self, status: int, body: str, model: ResolvedModel) -> Exception:
        message = body
        try:
            message = json.loads(body).get("error", body)
        except (json.JSONDecodeError, AttributeError):
            pass
        return self._error_from_message(message, model, status)

    def _error_from_message(self, message: str, model: ResolvedModel, status: int | None = None) -> Exception:
        low = str(message).lower()
        if status == 404 or "not found" in low:
            return ModelNotFound(
                f"Model '{model.model}' is not installed. Run: ollama pull {model.model}"
            )
        if status is not None and 400 <= status < 500:
            return ProviderRequestError(f"Ollama rejected the request: {str(message)[:300]}")
        return ProviderProtocolError(f"Ollama reported an error: {str(message)[:300]}")

    # ---- simple endpoints ---------------------------------------------------------------
    async def health(self) -> ProviderHealth:
        try:
            r = await self._client.get("/api/version")
            r.raise_for_status()
            return ProviderHealth(ok=True, version=r.json().get("version"))
        except httpx.ConnectError:
            return ProviderHealth(ok=False, detail=str(self._not_running()))
        except (httpx.HTTPError, ValueError) as exc:
            return ProviderHealth(ok=False, detail=f"Unexpected response from Ollama: {type(exc).__name__}")

    async def list_models(self) -> list[ModelInfo]:
        data = await self._get_json("/api/tags")
        out: list[ModelInfo] = []
        for m in data.get("models", []):
            d = m.get("details") or {}
            out.append(
                ModelInfo(
                    name=m["name"],
                    size_bytes=m.get("size"),
                    parameter_size=d.get("parameter_size"),
                    quantization=d.get("quantization_level"),
                )
            )
        return out

    async def running_models(self) -> list[dict]:
        """Models currently loaded in memory (used by the benchmark to read RAM use)."""
        return (await self._get_json("/api/ps")).get("models", [])

    async def _get_json(self, path: str) -> dict:
        try:
            r = await self._client.get(path)
            r.raise_for_status()
            return r.json()
        except httpx.ConnectError as exc:
            raise self._not_running() from exc
        except httpx.TimeoutException as exc:
            raise ProviderTimeout("Ollama did not answer in time") from exc
        except (httpx.HTTPError, ValueError) as exc:
            raise ProviderProtocolError(f"Unexpected response from Ollama ({type(exc).__name__})") from exc

    # ---- chat ---------------------------------------------------------------------------
    def _chat_body(self, model: ResolvedModel, req: ChatRequest) -> dict:
        options: dict = {"num_ctx": model.num_ctx}
        temperature = req.temperature if req.temperature is not None else model.temperature
        if temperature is not None:
            options["temperature"] = temperature
        max_tokens = req.max_tokens or model.max_tokens
        if max_tokens:
            options["num_predict"] = max_tokens
        if req.stop:
            options["stop"] = req.stop
        body: dict = {
            "model": model.model,
            "messages": [{"role": m.role, "content": m.content} for m in req.messages],
            "stream": True,
            "options": options,
            "keep_alive": model.keep_alive,
        }
        if req.json_schema is not None:
            body["format"] = req.json_schema
        if model.think is not None:
            body["think"] = model.think
        return body

    async def chat_stream(self, model: ResolvedModel, req: ChatRequest) -> AsyncIterator[ChatChunk]:
        body = self._chat_body(model, req)
        start = time.perf_counter()
        first_token_at: float | None = None
        final: dict | None = None
        try:
            async with self._client.stream("POST", "/api/chat", json=body) as resp:
                if resp.status_code != 200:
                    raw = (await resp.aread()).decode("utf-8", "replace")
                    raise self._http_error(resp.status_code, raw, model)
                async for line in resp.aiter_lines():
                    if not line.strip():
                        continue
                    try:
                        obj = json.loads(line)
                    except json.JSONDecodeError:
                        raise ProviderProtocolError("Received a malformed line from Ollama")
                    if not isinstance(obj, dict):
                        raise ProviderProtocolError("Received an unexpected message from Ollama")
                    if "error" in obj:
                        raise self._error_from_message(obj["error"], model)
                    # `message.thinking` (reasoning models) is intentionally ignored.
                    text = (obj.get("message") or {}).get("content") or ""
                    if text:
                        if first_token_at is None:
                            first_token_at = time.perf_counter()
                        yield ChatChunk(text=text)
                    if obj.get("done"):
                        final = obj
                        break
        except httpx.ConnectError as exc:
            raise self._not_running() from exc
        except httpx.TimeoutException as exc:
            raise ProviderTimeout("Ollama stopped responding (timeout)") from exc
        except httpx.RemoteProtocolError as exc:
            raise ProviderProtocolError("Connection to Ollama broke mid-response") from exc
        except httpx.HTTPError as exc:
            raise ProviderUnavailable(f"Could not talk to Ollama ({type(exc).__name__})") from exc

        if final is None:
            raise ProviderProtocolError("Ollama's response ended without a final message")
        end = time.perf_counter()
        eval_count, eval_duration = final.get("eval_count"), final.get("eval_duration")
        yield ChatChunk(
            done=True,
            finish_reason=final.get("done_reason") or "stop",
            model=model.model,
            usage=Usage(
                prompt_tokens=final.get("prompt_eval_count"),
                completion_tokens=eval_count,
                load_ms=_ms(final.get("load_duration")),
                ttft_ms=(first_token_at - start) * 1000 if first_token_at else None,
                total_ms=(end - start) * 1000,
                tokens_per_second=(eval_count / (eval_duration / 1e9)) if eval_count and eval_duration else None,
            ),
        )

    # ---- embeddings ---------------------------------------------------------------------
    async def embed(self, model: ResolvedModel, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        try:
            r = await self._client.post(
                "/api/embed",
                json={"model": model.model, "input": texts, "keep_alive": model.keep_alive},
            )
        except httpx.ConnectError as exc:
            raise self._not_running() from exc
        except httpx.TimeoutException as exc:
            raise ProviderTimeout("Ollama did not answer in time") from exc
        except httpx.HTTPError as exc:
            raise ProviderUnavailable(f"Could not talk to Ollama ({type(exc).__name__})") from exc
        if r.status_code != 200:
            raise self._http_error(r.status_code, r.text, model)
        try:
            vectors = r.json()["embeddings"]
        except (ValueError, KeyError, TypeError) as exc:
            raise ProviderProtocolError("Embedding response had an unexpected shape") from exc
        if (
            not isinstance(vectors, list)
            or len(vectors) != len(texts)
            or any(not isinstance(v, list) or not v for v in vectors)
            or len({len(v) for v in vectors}) != 1
        ):
            raise ProviderProtocolError("Embedding response did not match the request")
        return vectors
