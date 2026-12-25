import threading

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import func, select

from app.db.models import AuthSession, User
from app.db.session import get_session_factory
from app.main import app
from app.modules.identity import service
from app.modules.identity.service import AuthError
from tests.conftest import PASSWORD

THREADS = 8


def _run_threads(fn):
    barrier = threading.Barrier(THREADS)
    results = [None] * THREADS

    def worker(i):
        client = TestClient(app)
        barrier.wait()
        results[i] = fn(client, i)

    ts = [threading.Thread(target=worker, args=(i,)) for i in range(THREADS)]
    [t.start() for t in ts]
    [t.join() for t in ts]
    return results


def test_setup_race_database_guarantee(monkeypatch):
    """Both requests pass the count check; the UNIQUE singleton must stop the second."""
    monkeypatch.setattr(service, "user_count", lambda db: 0)
    factory = get_session_factory()
    with factory() as db1, factory() as db2:
        service.create_first_user(db1, "first", PASSWORD, None)
        with pytest.raises(AuthError) as exc:
            service.create_first_user(db2, "second", PASSWORD, None)
        assert exc.value.status == 403
    with factory() as db:
        assert db.scalar(select(func.count()).select_from(User)) == 1


def test_setup_concurrent_requests_exactly_one_wins():
    results = _run_threads(
        lambda c, i: c.post(
            "/v1/auth/setup", json={"username": f"user{i}", "password": PASSWORD}
        ).status_code
    )
    assert results.count(201) == 1, results
    assert all(r in (201, 403, 503) for r in results), results
    with get_session_factory()() as db:
        assert db.scalar(select(func.count()).select_from(User)) == 1


def test_refresh_claim_is_atomic(client, tokens):
    factory = get_session_factory()
    with factory() as db1, factory() as db2:
        row_id = db1.scalar(select(AuthSession.id))
        assert service._claim_session(db1, row_id) is True
        db1.commit()
        assert service._claim_session(db2, row_id) is False


def test_refresh_concurrent_same_token_never_forks(client, tokens):
    old = tokens["refresh_token"]
    results = _run_threads(
        lambda c, i: c.post("/v1/auth/refresh", json={"refresh_token": old}).status_code
    )
    assert results.count(200) <= 1, results
    assert all(r in (200, 401, 503) for r in results), results
    with get_session_factory()() as db:
        live = db.scalars(select(AuthSession).where(AuthSession.revoked_at.is_(None))).all()
    # the chain must never have two simultaneously usable refresh tokens
    assert len(live) <= 1
