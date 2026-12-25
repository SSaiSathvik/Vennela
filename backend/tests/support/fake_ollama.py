"""A tiny local HTTP server that speaks enough of Ollama's API for REAL socket tests.

Unlike httpx.MockTransport, requests here go through real httpx connection pooling over real TCP with
HTTP/1.1 keep-alive. That is exactly what exposed the event-loop lifecycle bug in the live tests.
It records each request body so tests can assert on what was sent. Test support only."""
from __future__ import annotations

import json
import threading
from pathlib import Path
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer


class _Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"  # keep-alive, like real Ollama

    def log_message(self, *args):  # silence
        pass

    def _json(self, status: int, obj: dict):
        body = json.dumps(obj).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):  # noqa: N802
        srv = self.server
        srv.requests.append(("GET", self.path, None))
        if self.path == "/api/version":
            return self._json(200, {"version": "0.0.0-fake"})
        if self.path == "/api/tags":
            return self._json(200, {"models": [{"name": n, "size": 1} for n in srv.installed]})
        if self.path == "/api/ps":
            return self._json(200, {"models": []})
        self._json(404, {"error": "not found"})

    def do_POST(self):  # noqa: N802
        srv = self.server
        n = int(self.headers.get("Content-Length", "0"))
        body = json.loads(self.rfile.read(n) or b"{}")
        srv.requests.append(("POST", self.path, body))
        if self.path == "/api/embed":
            return self._json(200, {"embeddings": [[0.1, 0.2, 0.3] for _ in body["input"]]})
        if self.path == "/api/chat":
            srv.log_request(body)
            if body["model"] not in srv.installed:
                return self._json(404, {"error": f"model '{body['model']}' not found"})
            self.send_response(200)
            self.send_header("Content-Type", "application/x-ndjson")
            self.send_header("Transfer-Encoding", "chunked")  # streaming over a kept-alive connection
            self.end_headers()
            lines = [{"message": {"role": "assistant", "content": w + " "}, "done": False} for w in srv.reply.split()]
            lines.append({"message": {"content": ""}, "done": True, "done_reason": "stop", "prompt_eval_count": 3,
                          "eval_count": len(srv.reply.split()), "eval_duration": 1_000_000_000,
                          "load_duration": 5_000_000})
            for obj in lines:
                data = (json.dumps(obj) + "\n").encode()
                self.wfile.write(f"{len(data):x}\r\n".encode() + data + b"\r\n")
                self.wfile.flush()
            self.wfile.write(b"0\r\n\r\n")
            return
        self._json(404, {"error": "not found"})


class _Server(ThreadingHTTPServer):
    log_path: Path | None = None
    leak_prompts = False

    def log_request(self, body: dict) -> None:
        """Mimic Ollama's access-log line; with leak_prompts also mimic a debug log that echoes the prompt."""
        if self.log_path is None:
            return
        with self.log_path.open("a", encoding="utf-8") as f:
            f.write('[GIN] 2026/12/09 - 12:00:00 | 200 | 1.2s | 127.0.0.1 | POST     "/api/chat"\n')
            if self.leak_prompts:
                for m in body.get("messages", []):
                    f.write(f'time=... level=DEBUG msg="chat request" prompt="{m.get("content")}"\n')


class FakeOllamaServer:
    def __init__(self, installed=("m:1",), reply="hello from the fake server", log_path=None, leak_prompts=False):
        self._srv = _Server(("127.0.0.1", 0), _Handler)
        self._srv.log_path = Path(log_path) if log_path else None
        self._srv.leak_prompts = leak_prompts
        self._srv.requests = []
        self._srv.installed = list(installed)
        self._srv.reply = reply
        self._thread = threading.Thread(target=self._srv.serve_forever, daemon=True)

    @property
    def url(self) -> str:
        return f"http://127.0.0.1:{self._srv.server_address[1]}"

    @property
    def requests(self):
        return self._srv.requests

    def __enter__(self):
        self._thread.start()
        return self

    def __exit__(self, *exc):
        self._srv.shutdown()
        self._srv.server_close()
