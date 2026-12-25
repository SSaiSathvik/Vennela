# ADR 0001: Offline-first, free, local models
Decision: all inference (LLM, embeddings, STT, TTS) runs locally on the laptop; hosted providers are optional adapters, off by default.
Reason: user requirement (offline, no paid APIs). Consequence: weaker models than hosted ones; verify numerical GATE answers with code.
