# ADR 0004: LLM provider layer (Phase 3A)
Decision: application code talks only to `LLMService` using model roles from `config/models.toml`; backends implement the `LLMProvider` protocol. Ollama is the first adapter, over plain HTTP (httpx), loopback-only. Providers receive the already-resolved model (the protocol differs slightly from the Phase 1 sketch, which passed only a request).
Reasons: model independence, offline-first, no SDK dependency, testable with a fake provider and mocked HTTP.
Consequences: one generation at a time (CPU); fallback to another role happens only before any text is produced; usage is logged as metadata only until the 3C migration adds a table; httpx moved to runtime dependencies.
