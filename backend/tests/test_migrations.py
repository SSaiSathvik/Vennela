from pathlib import Path

from alembic import command
from alembic.config import Config
import pytest
from sqlalchemy import create_engine, inspect, text
from sqlalchemy.exc import IntegrityError

BACKEND = Path(__file__).resolve().parents[1]


def _cfg(url: str) -> Config:
    cfg = Config(str(BACKEND / "alembic.ini"))
    cfg.set_main_option("script_location", str(BACKEND / "migrations"))
    cfg.set_main_option("sqlalchemy.url", url)
    return cfg


def test_upgrade_creates_tables_and_matches_models(tmp_path):
    url = f"sqlite:///{tmp_path}/m.db"
    cfg = _cfg(url)
    command.upgrade(cfg, "head")
    engine = create_engine(url)
    tables = set(inspect(engine).get_table_names())
    engine.dispose()
    assert {"users", "auth_sessions", "audit_log", "conversations", "messages", "memories"} <= tables
    command.check(cfg)  # raises if models and migrations have drifted


def test_downgrade_roundtrip(tmp_path):
    url = f"sqlite:///{tmp_path}/d.db"
    cfg = _cfg(url)
    command.upgrade(cfg, "head")
    command.downgrade(cfg, "base")
    engine = create_engine(url)
    assert "users" not in inspect(engine).get_table_names()
    engine.dispose()


def test_0001_to_0002_preserves_existing_data(tmp_path):
    url = f"sqlite:///{tmp_path}/p.db"
    cfg = _cfg(url)
    command.upgrade(cfg, "0001")
    engine = create_engine(url)
    with engine.begin() as c:
        c.execute(text(
            "INSERT INTO users (id, username, password_hash, is_active, failed_logins, created_at) "
            "VALUES ('u1','owner','hash',1,0,'2026-01-01 00:00:00')"
        ))
    command.upgrade(cfg, "head")
    with engine.begin() as c:
        row = c.execute(text("SELECT username, password_hash, singleton FROM users")).one()
        assert tuple(row) == ("owner", "hash", 1)
        with pytest.raises(IntegrityError):  # singleton now enforced by the database
            c.execute(text(
                "INSERT INTO users (id, username, password_hash, is_active, failed_logins, created_at, singleton) "
                "VALUES ('u2','second','h',1,0,'2026-01-01 00:00:00',1)"
            ))
    engine.dispose()


def test_0002_refuses_to_migrate_multiple_existing_users(tmp_path):
    url = f"sqlite:///{tmp_path}/multi.db"
    cfg = _cfg(url)
    command.upgrade(cfg, "0001")
    engine = create_engine(url)
    with engine.begin() as c:
        for i in (1, 2):
            c.execute(text(
                f"INSERT INTO users (id, username, password_hash, is_active, failed_logins, created_at) "
                f"VALUES ('u{i}','user{i}','h',1,0,'2026-01-01 00:00:00')"
            ))
    with pytest.raises(Exception, match="single-user"):
        command.upgrade(cfg, "head")
    engine.dispose()


def test_0002_to_0003_preserves_data_and_enforces_check(tmp_path):
    url = f"sqlite:///{tmp_path}/c.db"
    cfg = _cfg(url)
    command.upgrade(cfg, "0002")
    engine = create_engine(url)
    with engine.begin() as c:
        c.execute(text(
            "INSERT INTO users (id, username, password_hash, is_active, failed_logins, created_at) "
            "VALUES ('u1','owner','hash',1,0,'2026-01-01 00:00:00')"
        ))
    command.upgrade(cfg, "head")
    with engine.begin() as c:
        row = c.execute(text("SELECT username, password_hash, singleton FROM users")).one()
        assert tuple(row) == ("owner", "hash", 1)
    with pytest.raises(IntegrityError):
        with engine.begin() as c:
            c.execute(text("UPDATE users SET singleton = 2"))
    command.downgrade(cfg, "0002")
    with engine.begin() as c:
        c.execute(text("UPDATE users SET singleton = 2"))  # allowed again at 0002 (UNIQUE only)
    engine.dispose()


def test_0003_refuses_when_a_row_has_singleton_not_1(tmp_path):
    url = f"sqlite:///{tmp_path}/bad.db"
    cfg = _cfg(url)
    command.upgrade(cfg, "0002")
    engine = create_engine(url)
    with engine.begin() as c:
        c.execute(text(
            "INSERT INTO users (id, username, password_hash, is_active, failed_logins, created_at, singleton) "
            "VALUES ('u1','owner','hash',1,0,'2026-01-01 00:00:00', 2)"
        ))
    with pytest.raises(Exception, match="singleton"):
        command.upgrade(cfg, "head")
    engine.dispose()
