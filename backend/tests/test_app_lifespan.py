from functools import lru_cache

from fastapi.testclient import TestClient

from app.main import app
from app.modules.llm import factory


class _SpyService:
    closed = 0

    async def aclose(self):
        _SpyService.closed += 1


def test_shutdown_closes_the_cached_llm_service(monkeypatch):
    _SpyService.closed = 0

    @lru_cache
    def fake_get():
        return _SpyService()

    monkeypatch.setattr(factory, "get_llm_service", fake_get)
    with TestClient(app):
        fake_get()  # first use builds it, as an API request would
    assert _SpyService.closed == 1
    assert fake_get.cache_info().currsize == 0


def test_shutdown_does_not_build_a_service_that_was_never_used(monkeypatch):
    _SpyService.closed = 0
    built = []

    @lru_cache
    def fake_get():
        built.append(1)
        return _SpyService()

    monkeypatch.setattr(factory, "get_llm_service", fake_get)
    with TestClient(app):
        pass
    assert built == [] and _SpyService.closed == 0
