# ADR 0003: Database-enforced single user
Decision: `users.singleton` is NOT NULL, must equal 1 (CHECK ck_users_singleton) and is UNIQUE (uq_users_singleton), so a second user row is impossible at the database level.
History: 0002 added only UNIQUE, which let any distinct value through (found in review); 0003 added the CHECK.
Reason: a count-then-insert check is racy. Consequence: supporting multiple users later requires a migration dropping both constraints; ownership helpers already scope data by user_id.
