# Vennela

[![Verification](https://github.com/SSaiSathvik/Vennela/actions/workflows/tests.yml/badge.svg)](https://github.com/SSaiSathvik/Vennela/actions/workflows/tests.yml) ![Stack](https://img.shields.io/badge/Python-FastAPI%20%C2%B7%20Ollama-494484) [![Try the chat simulation](https://img.shields.io/badge/Try%20the%20chat%20simulation-166564)](https://ssaisathvik.github.io/#vennela)

Vennela is a local AI chat assistant built with Python, FastAPI and Ollama. A terminal client streams replies from Gemma 3 4B. If the model times out before sending any text, Vennela retries the request with Gemma 3 1B.

**What happens if a timeout occurs halfway through an answer?** Vennela preserves the partial reply and reports the interruption. Switching models at that point could combine two incompatible answers. See the [fallback logic](backend/app/modules/llm/service.py) and [tests for both cases](backend/tests/test_chat_api.py).

## Watch the fallback

![Terminal replay with a simulated Ollama endpoint showing 4B alone and the 4B to 1B fallback](demo.gif)

Run `python demo.py` in `backend/` after installation. The real routing service calls a local test server with scripted responses. The first request succeeds on 4B. In the second scenario the server reports 4B missing, so the service retries on 1B. Playback is paced for readability. The [endpoint tests](backend/tests/test_chat_api.py) cover timeouts before and after the first text.

## Gemma 3 comparison

The saved December 10, 2026 Ollama run used Windows 11, 12 logical CPUs, a 4,096-token context and a 200-token generation limit. Both models received the same 11 prompts, including English, Telugu, mixed-language study questions and structured output. Each row below averages the [per-prompt timings](timing.csv).

| Model and role | First token | Generation |
|---|---:|---:|
| Gemma 3 4B · chat | 1,042 ms | 14.7 tokens/s |
| Gemma 3 1B · fast | 608 ms | 41.5 tokens/s |

**Response example — binary search.** Both models returned O(log n) when asked for the time complexity on a sorted array. On an ascending array, a target above the midpoint belongs in the right half. The 4B response followed that rule. The faster 1B response reversed the two directions. This single example illustrates why throughput alone cannot establish answer quality.

These are historical measurements from one machine, with different role settings. The demonstration above uses no model weights. For a fresh comparison under a common role, run the following from `backend/` with both models installed.

```sh
python scripts/benchmark_models.py --roles chat --models gemma3:4b,gemma3:1b
```

## How it works

1. The [terminal client](backend/scripts/chat.py) signs in to a single-user FastAPI server on localhost. Each prompt is independent. The client and API keep no conversation history.
2. The authenticated [chat endpoint](backend/app/api/v1/chat.py) sends the message to the model service. A semaphore limits generation to one request at a time.
3. The [Ollama adapter](backend/app/modules/llm/ollama.py) reads streaming responses. The API returns newline-delimited JSON with text chunks and a final event containing the model name or an error.
4. The service logs model identifiers, timing and token counts. The database stores account and session data. See [security notes](SECURITY.md) for storage and logging limits.

The [role configuration](backend/config/models.toml) maps chat to `gemma3:4b`, fallback to `gemma3:1b` and embeddings to `bge-m3`. A missing or unreachable primary model can also trigger fallback before output begins.

## Try it locally

Use Python 3.12 and a running local Ollama installation. From the repository root in Windows PowerShell, run the following first-time setup. The secret-generation command creates a new local file and refuses to overwrite an existing one.

```powershell
cd backend
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -e ".[dev]"
python -c "import secrets, pathlib; pathlib.Path('data').mkdir(exist_ok=True); open('.env','x').write('PAI_SECRET_KEY='+secrets.token_urlsafe(48))"
alembic upgrade head
ollama pull gemma3:4b
ollama pull gemma3:1b
python -m uvicorn app.main:app --host 127.0.0.1 --port 8000
```

In a second PowerShell window from the repository root, launch the client.

```powershell
cd backend
.\.venv\Scripts\python.exe scripts/chat.py
```

Create your local account on first use. Try asking “Why does a binary heap support insertion in logarithmic time?” The client prints the responding model after the answer. Send a blank line to exit. Restart the client to sign in again when the access token expires.

On Linux or macOS, activate the environment with `source .venv/bin/activate` in each terminal and run the client with `python scripts/chat.py` from the backend directory.

## Verification

Run these commands from `backend/` with the virtual environment active.

| Command | Coverage |
|---|---|
| `python -m pytest -q` | 159 original offline tests plus 4 HTTP chat tests. No model downloads required. |
| `python -m pytest -m live -v -rs` | Four checks for Ollama reachability, streamed output, consistent embedding dimensions and prompt logging. Install `bge-m3` with `ollama pull bge-m3` for embeddings. |

The [live log check](backend/tests/live/test_ollama_live.py) sends a unique disposable phrase. It checks for a request entry and searches the new Ollama log text for the phrase. If the request cannot be confirmed, the check skips. A pass only describes the logs observed during that run. Offline CI uses test doubles and local test servers.

## Project history

The original v0.2.2 backend includes model routing, streaming, fallback, authentication, migrations and the live-test suite. This portfolio version adds the chat route, terminal client, four endpoint tests and CI. It also keeps system proxy settings out of the Ollama client. Model weights, databases and personal settings are excluded.
