"""The database itself must refuse a second user row, whatever the application does."""
import pytest
from sqlalchemy import select, text
from sqlalchemy.exc import IntegrityError

from app.db.models import User
from app.db.session import get_session_factory

INSERT = (
    "INSERT INTO users (id, username, password_hash, is_active, failed_logins, created_at, singleton) "
    "VALUES (:id, :name, 'h', 1, 0, '2026-01-01 00:00:00', :s)"
)


def _first(db):
    db.add(User(username="first", password_hash="x"))
    db.commit()


def test_direct_insert_singleton_2_rejected_by_check():
    with get_session_factory()() as db:
        _first(db)
        with pytest.raises(IntegrityError, match="ck_users_singleton|CHECK"):
            db.execute(text(INSERT), {"id": "u2", "name": "second", "s": 2})
            db.commit()


def test_direct_insert_singleton_2_rejected_even_with_no_other_user():
    # CHECK alone blocks any value other than 1, independent of UNIQUE
    with get_session_factory()() as db:
        with pytest.raises(IntegrityError):
            db.execute(text(INSERT), {"id": "u1", "name": "only", "s": 2})
            db.commit()


def test_direct_insert_second_user_with_singleton_1_rejected_by_unique():
    with get_session_factory()() as db:
        _first(db)
        with pytest.raises(IntegrityError, match="UNIQUE|unique"):
            db.execute(text(INSERT), {"id": "u2", "name": "second", "s": 1})
            db.commit()


@pytest.mark.parametrize("value", [0, -1, 3, 1000])
def test_other_singleton_values_rejected(value):
    with get_session_factory()() as db:
        with pytest.raises(IntegrityError):
            db.execute(text(INSERT), {"id": "ux", "name": "x", "s": value})
            db.commit()


def test_null_singleton_rejected():
    with get_session_factory()() as db:
        with pytest.raises(IntegrityError):
            db.execute(text(INSERT.replace(":s", "NULL")), {"id": "un", "name": "n"})
            db.commit()


def test_orm_cannot_override_singleton_to_create_second_user():
    with get_session_factory()() as db:
        _first(db)
        db.add(User(username="second", password_hash="x", singleton=2))
        with pytest.raises(IntegrityError):
            db.commit()
        db.rollback()
        assert len(db.scalars(select(User)).all()) == 1


def test_setup_endpoint_behaviour_unchanged(client):
    r = client.post("/v1/auth/setup", json={"username": "owner", "password": "correct-horse-battery"})
    assert r.status_code == 201
    r2 = client.post("/v1/auth/setup", json={"username": "owner2", "password": "correct-horse-battery"})
    assert r2.status_code == 403
