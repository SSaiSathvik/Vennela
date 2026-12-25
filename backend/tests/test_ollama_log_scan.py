"""Unit tests for the log-scanning logic used by the live privacy test, so that test can't pass vacuously."""
from pathlib import Path

from tests.support import ollama_logs as ol

MARKER = "PAI-LOG-MARKER-0123456789abcdef0123456789abcdef"
GIN = '[GIN] 2026/12/09 - 12:00:00 | 200 |  1.2s | 127.0.0.1 | POST     "/api/chat"\n'


def test_clean_when_request_logged_without_marker(tmp_path):
    f = tmp_path / "server.log"
    f.write_text("old line\n")
    before = ol.snapshot([f])
    f.write_text("old line\n" + GIN)
    assert ol.evaluate(ol.new_text_since(before, [f]), MARKER) == "clean"


def test_inconclusive_when_nothing_new_was_logged(tmp_path):
    f = tmp_path / "server.log"
    f.write_text("old line\n")
    before = ol.snapshot([f])
    assert ol.evaluate(ol.new_text_since(before, [f]), MARKER) == "inconclusive"


def test_inconclusive_when_logs_grew_but_without_our_request(tmp_path):
    f = tmp_path / "server.log"
    f.write_text("")
    before = ol.snapshot([f])
    f.write_text('[GIN] ... GET "/api/tags"\n')
    assert ol.evaluate(ol.new_text_since(before, [f]), MARKER) == "inconclusive"


def test_leak_detected_raw_uppercase_and_escaped(tmp_path):
    f = tmp_path / "server.log"
    f.write_text("")
    before = ol.snapshot([f])
    for leaked in [f'prompt="Repeat: {MARKER}"', f"PROMPT {MARKER.upper()}", 'json: "Repeat: PAI\\u002dLOG 0123456789abcdef0123456789abcdef"']:
        f.write_text(GIN + leaked + "\n")
        assert ol.evaluate(ol.new_text_since(before, [f]), MARKER) == "leaked", leaked


def test_rotation_new_file_and_utf16_nuls_handled(tmp_path):
    f = tmp_path / "server.log"
    f.write_text("x" * 500)
    before = ol.snapshot([f])
    f.write_text(GIN)  # file shrank: rotated, read from the start
    assert "/api/chat" in ol.new_text_since(before, [f])
    g = tmp_path / "server-1.log"  # a file that did not exist at snapshot time
    g.write_bytes(("\x00".join(GIN + MARKER)).encode("utf-8"))  # NUL-interleaved (UTF-16-like) text
    assert ol.evaluate(ol.new_text_since(before, [f, g]), MARKER) == "leaked"


def test_candidate_files_only_returns_existing_logs(tmp_path, monkeypatch):
    d = tmp_path / "Ollama"
    d.mkdir()
    (d / "server.log").write_text("a")
    (d / "app.log").write_text("b")
    (d / "notes.txt").write_text("c")
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path))
    monkeypatch.setattr(Path, "home", lambda: tmp_path / "nohome")
    assert [p.name for p in ol.candidate_log_files()] == ["app.log", "server.log"]


def test_log_dir_override(tmp_path, monkeypatch):
    d = tmp_path / "custom"
    d.mkdir()
    (d / "x.log").write_text("a")
    monkeypatch.setenv("PAI_OLLAMA_LOG_DIR", str(d))
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path / "ignored"))
    assert [p.name for p in ol.candidate_log_files()] == ["x.log"]
