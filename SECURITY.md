# Security

## Implemented and tested (Phase 2)
- Argon2id password hashing; minimum 12-character passwords.
- Short-lived JWT access tokens (15 min) bound to a session family; rotating refresh tokens stored only as SHA-256 hashes.
- Refresh-token reuse detection revokes the entire session family; logout revokes it too.
- Login lockout after 5 failures (15 min), identical error for unknown user vs wrong password.
- First-run setup endpoint is single-use. Audit log records auth events.
- Secret key is required from the environment (min 32 chars); none in source. Security headers and restricted CORS.

## Added in the Phase 2 fix pass (tested in the Linux sandbox; Windows verification pending)
- Single-user guarantee enforced by the database: `users.singleton` must be exactly 1 (CHECK) and is UNIQUE (migration 0002 added UNIQUE, 0003 added the CHECK; UNIQUE alone allowed any distinct value). Direct SQL inserts of a second user fail; concurrent setup requests cannot create two users.
- Refresh-token rotation uses an atomic compare-and-set, so concurrent use of one token cannot fork the session chain. A lost race is treated as reuse and revokes the chain (a legitimate double-submit will force re-login; this is deliberate).
- Ownership helpers (`app/db/ownership.py`): another user's record is indistinguishable from a missing one. Every future by-id lookup must use them.
- Edge validation helpers (UUID path ids, pagination bounds, size limits) and database CHECK constraints on enumerated columns.
- SQLite runs in WAL mode with a busy timeout.

## Phase 3A additions (tested with mocks; live behaviour verified only when you run `pytest -m live`)
- The model runtime address must be a loopback address; any other host is refused unless `PAI_ALLOW_REMOTE_PROVIDER=true`.
- LLM error messages and usage logs never contain prompt or reply text (tested).
- 3A stores no conversation or personal data. The benchmark sends only fixed built-in prompts.
- A live test checks whether Ollama writes prompt text to its own log files. Limits: it only proves that, with Ollama's current logging settings, one marker prompt did not appear in the `*.log` files it scans (`%LOCALAPPDATA%\Ollama`, `~/.ollama/logs`, or `PAI_OLLAMA_LOG_DIR`) within ~8 seconds of a request that Ollama demonstrably logged. It says nothing about `OLLAMA_DEBUG`, logs printed to a terminal, other Ollama versions, or prompts held in RAM. If the request never shows up in the logs the test skips as inconclusive.

## Not implemented yet (do not assume)
- **Encryption at rest:** data is stored unencrypted in the SQLite file. Until application-level encryption is added, turn on Windows BitLocker/Device Encryption and keep backups private.
- HTTPS (fine on localhost; required before exposing beyond your own machine), passkeys, rate limiting beyond account lockout.
- Prompt-injection defenses, tool permission system, document scanning (arrive with those features).
- The server is meant to listen on localhost only. Do not expose it to the internet.
