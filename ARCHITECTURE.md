# Architecture (offline-first, laptop-first)

Supersedes the cloud-leaning parts of the Phase 1 plan. Modular monolith: one FastAPI backend with strict module boundaries.

Implemented now: `core` (config, security, logging), `db` (models, session, ownership), `modules/identity`, `modules/llm` (provider protocol, Ollama adapter, fake provider, registry, service), `api/v1` (auth, health, models, streaming chat).
Planned modules (not built): `vault` (next, 3B), `memory`, `companion`, `mentor`, `rag`, `tools`, `device`, `voice`, `privacy`, `orchestrator`.

Targets: local LLM via Ollama/llama.cpp (CPU, 16 GB RAM), local embeddings, whisper.cpp, local TTS.
The production provider is Ollama. The terminal client talks to FastAPI over loopback.
Rules: routers hold no business logic; modules talk through service interfaces; schema changes only via Alembic migrations.
