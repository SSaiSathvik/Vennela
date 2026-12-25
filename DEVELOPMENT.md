# Development

- Python 3.11+. Install: `pip install -e ".[dev]"` inside `backend/`.
- Tests: `python -m pytest` (uses a temp SQLite DB; includes a migration/model drift check).
- New schema change: edit `app/db/models.py`, then `alembic revision --autogenerate -m "msg"`, review the file, `alembic upgrade head`.
- Config via `PAI_*` environment variables or `backend/.env` (see `.env.example`). Never commit `.env`.

## Local models (Phase 3A)
- Install Ollama (https://ollama.com). It listens on 127.0.0.1:11434. Pull models only after checking tags in `config/models.toml` against the Ollama library, e.g. `ollama pull gemma3:4b`.
- `GET /v1/models` (log in first) shows whether Ollama is reachable and which configured models are installed.
- Benchmark (from `backend/`, venv active): `python scripts/benchmark_models.py --quick`, then the full run; open the `.md` in `benchmark_results/`, rate Telugu and Telugu-English replies 1-5 locally. `--provider fake` self-tests the script without Ollama.
- Live tests: `python -m pytest -m live`. Normal `python -m pytest` skips them.
- Model tags belong only in `config/models.toml`; a test fails if one appears in `app/` code.

## Async tests and the event-loop rule
- Async tests use anyio's pytest plugin (`pytestmark = pytest.mark.anyio`; the `anyio_backend` fixture is in `tests/conftest.py`).
- Create, use and close anything holding an `httpx.AsyncClient` (e.g. `OllamaProvider`, `LLMService`) inside ONE event loop: use a function-scoped async fixture that ends with `await service.aclose()`. Never share one across several `asyncio.run()` calls.
- `tests/support/fake_ollama.py` is a real-socket fake Ollama for offline tests.

## Live tests (Windows, from backend/ with the venv active)
    python -m pytest -m live -v -rs
`test_ollama_reachable` fails on purpose if Ollama is not running. Tests that need a model you have not pulled are skipped with the exact `ollama pull` command.

## Known warning: Starlette TestClient / httpx
Starlette 1.x prints `StarletteDeprecationWarning: Using httpx with starlette.testclient is deprecated; install httpx2 instead.` It comes only from the tests (`TestClient`), not from the app. Tried in a throwaway environment: adding `httpx2` makes the warning disappear and all tests pass. Not applied (it adds a dependency); add `httpx2` to the `dev` extra if Starlette turns the warning into an error.

## Benchmark (0.2.2)
Run from `backend/` with the venv active and Ollama running. Prompts are fixed; nothing personal is sent.

    ollama list                     # confirm the models you want are installed
    python scripts\benchmark_models.py --max-tokens-long 600

- Normal limit stays 200 tokens; `--max-tokens-long 600` applies to Telugu, Telugu-English and GATE prompts only.
- Right after the run (while models are still loaded) run `ollama ps` and keep the output; it is the independent check for the "Model memory" column.
- In the report: **Truncated** counts incomplete answers (never counted as correct); **Model memory** is Ollama's per-model size, not system RAM; the JSON column shows syntax / schema / semantic.
- `--models` replaces the candidate list for every role in `--roles`, so use it with a single role, e.g. `--roles chat --models gemma3:4b`.
- Model names are compared after normalization: `bge-m3` and `bge-m3:latest` are the same model.
