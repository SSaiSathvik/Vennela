# ADR 0002: SQLite default and synchronous SQLAlchemy for the laptop build
Decision: default database is SQLite (file), accessed with synchronous SQLAlchemy 2.x; the URL is configurable so PostgreSQL remains possible.
Reason: single user, offline laptop, 16 GB RAM, no Docker needed; fewer moving parts than PostgreSQL + async drivers.
Consequences: Phase 1 planned PostgreSQL + pgvector and async; vector search will need sqlite-vec (or switching to PostgreSQL) in Phase 3. This will be re-evaluated and tested then.
Status: proposed, pending user approval.
