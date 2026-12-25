"""Helpers for the 'prompt text must not appear in Ollama's logs' check (kept separate so they are unit-testable)."""
from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path


def candidate_log_files() -> list[Path]:
    """Every *.log file in the places Ollama writes logs (override with PAI_OLLAMA_LOG_DIR)."""
    dirs: list[Path] = []
    override = os.environ.get("PAI_OLLAMA_LOG_DIR")
    if override:
        dirs.append(Path(override))
    else:
        if os.environ.get("LOCALAPPDATA"):
            dirs.append(Path(os.environ["LOCALAPPDATA"]) / "Ollama")  # Windows: server.log, app.log, rotated copies
        dirs.append(Path.home() / ".ollama" / "logs")  # macOS/Linux
    return sorted(f for d in dirs if d.is_dir() for f in d.glob("*.log"))


def snapshot(files: list[Path]) -> dict[Path, int]:
    return {f: f.stat().st_size for f in files}


def new_text(files: list[Path], before: dict[Path, int]) -> str:
    """Text appended since `before` (whole file if it is new, truncated or rotated)."""
    out = []
    for f in files:
        size = f.stat().st_size
        start = before.get(f, 0)
        if size < start:
            start = 0
        with f.open("rb") as fh:
            fh.seek(start)
            out.append(fh.read().decode("utf-8", "replace"))
    return "\n".join(out)


@dataclass(frozen=True)
class LogVerdict:
    request_seen: bool  # positive control: the log shows THIS chat request was processed
    leaked: bool        # the unique token appears anywhere in the scanned logs

    @property
    def conclusive(self) -> bool:
        return self.request_seen or self.leaked


def judge(appended: str, whole: str, token: str) -> LogVerdict:
    """`token` is the unique hex part of the marker; compared case-insensitively so escaping/casing can't hide it."""
    t = token.lower()
    return LogVerdict(request_seen="/api/chat" in appended, leaked=t in whole.lower())
