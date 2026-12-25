from app.main import app
from app.modules.llm.factory import get_llm_service
from app.modules.llm.fake import FakeProvider
from app.modules.llm.registry import ModelRegistry
from app.modules.llm.service import LLMService
from tests.conftest import bearer

REG = {
    "providers": {"p": {"type": "ollama"}},
    "roles": {"chat": {"provider": "p", "model": "big"}, "embed": {"provider": "p", "model": "emb"}},
}


def _override(provider):
    svc = LLMService(ModelRegistry.from_dict(REG), {"p": provider})
    app.dependency_overrides[get_llm_service] = lambda: svc


def teardown_function():
    app.dependency_overrides.pop(get_llm_service, None)


def test_models_requires_auth(client):
    _override(FakeProvider())
    assert client.get("/v1/models").status_code == 401


def test_models_status_ok(client, tokens):
    _override(FakeProvider(installed=["big"]))
    r = client.get("/v1/models", headers=bearer(tokens["access_token"]))
    assert r.status_code == 200
    body = r.json()
    assert body["providers"][0]["ok"] is True
    assert {x["role"]: x["installed"] for x in body["roles"]} == {"chat": True, "embed": False}


def test_models_status_when_runtime_down_is_200_not_500(client, tokens):
    _override(FakeProvider(healthy=False))
    r = client.get("/v1/models", headers=bearer(tokens["access_token"]))
    assert r.status_code == 200 and r.json()["providers"][0]["ok"] is False
