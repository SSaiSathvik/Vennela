# Changelog

## Model comparison and demo

Added a local service replay and aggregated Gemma 3 timing evidence. The demo uses scripted replies and the timing table comes from a separate Ollama benchmark.

## 0.2.2 - model discovery, benchmark accuracy (approved fixes; no change to Ollama request/response code or production limits)
- Root cause of "bge-m3 not installed": Ollama lists untagged models as `name:latest`; config said `name`; three places compared names exactly (service status, fake provider, benchmark). New shared helper `app/modules/llm/names.py` (`normalize_model_name`, `same_model`, `is_installed`) now used by all three. Explicit tags are untouched; a bare name never matches another tag.
- Benchmark: model memory now matched by full normalized identity (the old match on the name before ':' could attribute another model's size); the key is now `model_memory_mb` (Ollama's per-model size, not system RAM), the raw `/api/ps` entries are saved as `ps_entries`, and whole-machine RAM is recorded separately (best effort, standard library only).
- Benchmark: every reply records `finish_reason`, `token_limit` and `completion` (complete / truncated / unknown). Replies that hit the limit are flagged and never counted as complete.
- Benchmark: new `--max-tokens-long` (Telugu, Telugu-English and GATE prompts only). Default is the same as `--max-tokens` (200), so behaviour is unchanged unless you pass it.
- Benchmark: strict JSON memory schema built from the database's own allowed categories and kinds, and a three-level check (syntax / schema / semantic spot check). Schema validity is not extraction correctness. `json-1` results from before this version are not comparable (the schema sent to the model changed; the prompt text did not).
- Fixed prompts verified unchanged by fingerprint test.
- Config: `extract` role changed from gemma3:1b to gemma3:4b (approved). `fast` stays gemma3:1b.
- Tests: 113 -> 159 offline (+4 live, deselected by default). `fake.py` gained `running=` and a simulated token cap for tests.

## 0.2.1 - live-test lifecycle fix (no change to Ollama request/response behaviour)
- Root cause: the live tests shared one module-scoped service (one httpx.AsyncClient) across several `asyncio.run()` calls. Each call makes and closes its own event loop, so pooled keep-alive connections from the first loop broke the next call with `RuntimeError: Event loop is closed`. Test-design bug, not an adapter bug; reproduced against a real-socket fake Ollama.
- Live tests are now async (anyio plugin) with a function-scoped async fixture that creates, uses and closes the service in the test's own loop.
- Production hardening: the app now closes the cached LLM service at shutdown (FastAPI lifespan); `OllamaProvider` documents that it belongs to one event loop.
- Privacy log test: now takes a log snapshot, requires proof that Ollama logged the request (else it skips as inconclusive instead of passing), scans every `*.log` in the Ollama log folder, matches case-insensitively, and supports `PAI_OLLAMA_LOG_DIR`. Its logic is unit-tested and flow-tested offline, including a simulated leak.
- New: real-socket fake Ollama server (`tests/support/fake_ollama.py`), 20 new offline tests (93 -> 113).
- Investigated, not changed: Starlette's TestClient prints a deprecation warning asking for `httpx2`; see DEVELOPMENT.md.

## 0.2.0 - Phase 3A: local model layer (no personal data stored)
- `app/modules/llm`: provider protocol, Ollama adapter (httpx, loopback-only), deterministic fake provider, TOML role registry, LLMService (one generation at a time, fallback only before any text, metadata-only usage logging).
- `config/models.toml`: roles chat/fast/extract/embed; model tags live only here (tested). Default context 4096.
- `GET /v1/models` (auth required): runtime health, installed models, per-role installed status.
- `scripts/benchmark_models.py`: fixed English/Telugu/Telugu-English/GATE/JSON prompts, speed, RAM, embedding checks, markdown report with rating slots.
- `tests/live/` (opt-in, `pytest -m live`): real Ollama checks, including whether prompts appear in Ollama's logs.
- Dependency change: httpx is now a runtime dependency. Tests: 38 -> 93 (4 live tests deselected by default).
- Not in 3A: database persistence of usage (arrives with 3C), streaming HTTP endpoint (3C), vault (3B).

## 0.1.2 - singleton correction
- Migration 0003 adds CHECK (singleton = 1). UNIQUE alone did not prevent a second user with a different value (reported in review).
- New tests: direct insert with singleton 2/0/-1/3/1000/NULL rejected; second row with singleton 1 rejected; ORM override rejected; migration 0002->0003 keeps data and refuses to run if a row has singleton != 1.
- Ownership tests no longer insert a second user row (impossible now); they ask as a different user id.
- verify_windows.ps1 rewritten: runs from a clean temp copy and fresh venv, free port, exit codes, full cleanup. Tested under PowerShell 7 on Linux only.

## 0.1.1 - Phase 2 fix pass
- Fixed first-user setup race (DB-enforced single user, migration 0002, data-preserving; refuses to migrate if >1 user exists).
- Fixed non-atomic refresh-token rotation (atomic claim).
- Added ownership helpers, validation helpers, CHECK constraints for roles/categories/kinds/statuses.
- SQLite: WAL + busy_timeout. Migration env disposes its engine (matters for Windows file locking).
- Tests: 15 -> 26, including threaded race tests; mutation-checked (tests fail when fixes are removed).
- Added scripts/verify_windows.ps1 (untested on Windows until you run it).

## 0.1.0 - Phase 2 foundation
- FastAPI backend skeleton, settings, JSON logging, security headers.
- Schema + Alembic migration 0001: users, auth_sessions, audit_log, conversations, messages, memories (no vector column yet).
- Auth: setup, login, refresh (rotation + reuse detection), logout, me. 15 automated tests passing.
- Known gaps: see SECURITY.md.
