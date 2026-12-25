import os
import tempfile

_tmp = tempfile.mkdtemp()
os.environ["PAI_SECRET_KEY"] = "test-secret-key-test-secret-key-0123456789"
os.environ["PAI_DATABASE_URL"] = f"sqlite:///{_tmp}/test.db"

import pytest  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402

from app.db import models  # noqa: E402,F401
from app.db.base import Base  # noqa: E402
from app.db.session import get_engine  # noqa: E402
from app.main import app  # noqa: E402

PASSWORD = "correct-horse-battery"


@pytest.fixture(autouse=True)
def fresh_db():
    engine = get_engine()
    Base.metadata.drop_all(engine)
    Base.metadata.create_all(engine)
    yield


@pytest.fixture
def client():
    return TestClient(app)


@pytest.fixture
def tokens(client):
    r = client.post("/v1/auth/setup", json={"username": "owner", "password": PASSWORD})
    assert r.status_code == 201
    return r.json()


def bearer(token: str) -> dict:
    return {"Authorization": f"Bearer {token}"}


@pytest.fixture(scope="session")
def anyio_backend():
    """Async tests (marked @pytest.mark.anyio) run on asyncio only."""
    return "asyncio"
