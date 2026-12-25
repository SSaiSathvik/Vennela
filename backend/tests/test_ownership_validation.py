import pytest
from fastapi import Depends, FastAPI
from fastapi.testclient import TestClient
from sqlalchemy.exc import IntegrityError

from app.api.validation import Pagination, UUIDPath
from app.db.models import Conversation, Memory, Message, User
from app.db.ownership import (
    NotFoundError,
    get_owned_conversation,
    get_owned_memory,
    get_owned_message,
)
from app.db.session import get_session_factory


OTHER_USER_ID = "99999999-9999-9999-9999-999999999999"  # never exists as a row


@pytest.fixture
def owned():
    """The database can hold exactly one user (see test_single_user_db.py), so ownership is
    tested by asking as a *different user id*. The helpers only compare ids, so this exercises
    the same logic that would matter if multi-user support is ever added."""
    with get_session_factory()() as db:
        a = User(username="alice", password_hash="x")
        db.add(a)
        db.flush()
        conv = Conversation(user_id=a.id, title="t")
        db.add(conv)
        db.flush()
        msg = Message(conversation_id=conv.id, role="user", content="hi")
        mem = Memory(user_id=a.id, category="identity", kind="verified_fact", content="c")
        db.add_all([msg, mem])
        db.commit()
        yield {"a": a.id, "b": OTHER_USER_ID, "conv": conv.id, "msg": msg.id, "mem": mem.id}


def test_owner_can_fetch(owned):
    with get_session_factory()() as db:
        assert get_owned_conversation(db, owned["conv"], owned["a"]).id == owned["conv"]
        assert get_owned_memory(db, owned["mem"], owned["a"]).id == owned["mem"]
        assert get_owned_message(db, owned["msg"], owned["a"]).id == owned["msg"]


def test_other_user_and_missing_ids_look_identical(owned):
    with get_session_factory()() as db:
        for fn, key in [
            (get_owned_conversation, "conv"),
            (get_owned_memory, "mem"),
            (get_owned_message, "msg"),
        ]:
            with pytest.raises(NotFoundError):
                fn(db, owned[key], owned["b"])  # exists, not yours
            with pytest.raises(NotFoundError):
                fn(db, "00000000-0000-0000-0000-000000000000", owned["a"])  # missing


def test_db_rejects_invalid_enum_values(owned):
    for bad in [
        Memory(user_id=owned["a"], category="bogus", kind="verified_fact", content="c"),
        Memory(user_id=owned["a"], category="identity", kind="bogus", content="c"),
        Memory(user_id=owned["a"], category="identity", kind="opinion", content="c", status="bogus"),
        Message(conversation_id=owned["conv"], role="bogus", content="c"),
    ]:
        with get_session_factory()() as db:
            db.add(bad)
            with pytest.raises(IntegrityError):
                db.commit()


def test_cascade_delete_removes_owned_data(owned):
    with get_session_factory()() as db:
        db.delete(db.get(User, owned["a"]))
        db.commit()
        assert db.get(Conversation, owned["conv"]) is None
        assert db.get(Memory, owned["mem"]) is None
        assert db.get(Message, owned["msg"]) is None


def test_validation_helpers():
    app = FastAPI()

    @app.get("/x/{item_id}")
    def x(item_id: UUIDPath, p: Pagination = Depends()):
        return {"id": item_id, "limit": p.limit, "offset": p.offset}

    c = TestClient(app)
    good = "123e4567-e89b-12d3-a456-426614174000"
    assert c.get(f"/x/{good}").json() == {"id": good, "limit": 50, "offset": 0}
    assert c.get("/x/not-a-uuid").status_code == 422
    assert c.get(f"/x/{good}?limit=0").status_code == 422
    assert c.get(f"/x/{good}?limit=101").status_code == 422
    assert c.get(f"/x/{good}?offset=-1").status_code == 422
