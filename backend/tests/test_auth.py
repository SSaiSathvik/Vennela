from sqlalchemy import select

from app.core import security
from app.db.models import AuditLog, AuthSession
from app.db.session import get_session_factory
from tests.conftest import PASSWORD, bearer


def test_health(client):
    r = client.get("/v1/health")
    assert r.status_code == 200 and r.json()["status"] == "ok"


def test_security_headers(client):
    r = client.get("/v1/health")
    assert r.headers["x-content-type-options"] == "nosniff"
    assert r.headers["x-frame-options"] == "DENY"
    assert r.headers["cache-control"] == "no-store"


def test_setup_once_only(client, tokens):
    assert client.get("/v1/auth/setup-status").json() == {"setup_required": False}
    r = client.post("/v1/auth/setup", json={"username": "other", "password": PASSWORD})
    assert r.status_code == 403


def test_setup_status_initially_required(client):
    assert client.get("/v1/auth/setup-status").json() == {"setup_required": True}


def test_weak_password_and_bad_username_rejected(client):
    assert client.post("/v1/auth/setup", json={"username": "owner", "password": "short"}).status_code == 422
    assert client.post("/v1/auth/setup", json={"username": "a b", "password": PASSWORD}).status_code == 422


def test_password_and_refresh_token_not_stored_in_plaintext(client, tokens):
    with get_session_factory()() as db:
        rows = db.scalars(select(AuthSession)).all()
        assert all(r.token_hash != tokens["refresh_token"] for r in rows)
        from app.db.models import User
        u = db.scalar(select(User))
        assert PASSWORD not in u.password_hash and u.password_hash.startswith("$argon2")


def test_me_requires_auth(client, tokens):
    assert client.get("/v1/auth/me").status_code == 401
    assert client.get("/v1/auth/me", headers=bearer("garbage")).status_code == 401
    r = client.get("/v1/auth/me", headers=bearer(tokens["access_token"]))
    assert r.status_code == 200 and r.json()["username"] == "owner"


def test_expired_access_token_rejected(client, tokens):
    me = client.get("/v1/auth/me", headers=bearer(tokens["access_token"])).json()
    with get_session_factory()() as db:
        fam = db.scalar(select(AuthSession.family_id))
    expired = security.create_access_token(me["id"], fam, minutes=-1)
    assert client.get("/v1/auth/me", headers=bearer(expired)).status_code == 401


def test_login_success_and_failure(client, tokens):
    ok = client.post("/v1/auth/login", json={"username": "OWNER", "password": PASSWORD})
    assert ok.status_code == 200 and "refresh_token" in ok.json()
    bad = client.post("/v1/auth/login", json={"username": "owner", "password": "wrong-password-123"})
    assert bad.status_code == 401
    unknown = client.post("/v1/auth/login", json={"username": "nobody", "password": PASSWORD})
    assert unknown.status_code == 401
    assert bad.json()["detail"] == unknown.json()["detail"]  # no user enumeration


def test_lockout_after_repeated_failures(client, tokens):
    for _ in range(5):
        client.post("/v1/auth/login", json={"username": "owner", "password": "wrong-password-123"})
    r = client.post("/v1/auth/login", json={"username": "owner", "password": PASSWORD})
    assert r.status_code == 429


def test_refresh_rotates_and_detects_reuse(client, tokens):
    r1 = client.post("/v1/auth/refresh", json={"refresh_token": tokens["refresh_token"]})
    assert r1.status_code == 200
    new = r1.json()
    assert new["refresh_token"] != tokens["refresh_token"]
    assert client.get("/v1/auth/me", headers=bearer(new["access_token"])).status_code == 200

    # replaying the old (already used) token revokes the whole family
    replay = client.post("/v1/auth/refresh", json={"refresh_token": tokens["refresh_token"]})
    assert replay.status_code == 401
    assert client.post("/v1/auth/refresh", json={"refresh_token": new["refresh_token"]}).status_code == 401
    assert client.get("/v1/auth/me", headers=bearer(new["access_token"])).status_code == 401
    with get_session_factory()() as db:
        actions = {a.action for a in db.scalars(select(AuditLog))}
    assert "refresh_reuse_detected" in actions


def test_invalid_refresh_token(client, tokens):
    assert client.post("/v1/auth/refresh", json={"refresh_token": "nope"}).status_code == 401


def test_logout_revokes_session(client, tokens):
    h = bearer(tokens["access_token"])
    assert client.post("/v1/auth/logout", headers=h).status_code == 204
    assert client.get("/v1/auth/me", headers=h).status_code == 401
    assert client.post("/v1/auth/refresh", json={"refresh_token": tokens["refresh_token"]}).status_code == 401
