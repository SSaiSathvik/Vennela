"""Logic behind the 'prompts are not written to Ollama's logs' live test, kept here so it can be unit-tested offline."""
from __future__ import annotations

import os
from pathlib import Path


def candidate_log_files() -> list[Path]:
    """Every *.log file where Ollama writes logs. Set PAI_OLLAMA_LOG_DIR to point somewhere else."""
    dirs = []
    override = os.environ.get("PAI_OLLAMA_LOG_DIR")
    if override:
        dirs.append(Path(override))
    else:
        local = os.environ.get("LOCALAPPDATA")
        if local:
            dirs.append(Path(local) / "Ollama")
        dirs.append(Path.home() / ".ollama" / "logs")
    files: list[Path] = []
    for d in dirs:
        if d.is_dir():
            files += sorted(d.glob("*.log"))
    return files


def snapshot(files: list[Path]) -> dict[Path, int]:
    return {f: f.stat().st_size for f in files if f.exists()}


def new_text_since(before: dict[Path, int], files: list[Path]) -> str:
    """Text written after the snapshot. A new file, or a file that shrank (rotation), is read from the start."""
    parts = []
    for f in files:
        if not f.exists():
            continue
        size = f.stat().st_size
        start = before.get(f, 0)
        if size < start:
            start = 0
        if size == start:
            continue
        with open(f, "rb") as fh:
            fh.seek(start)
            parts.append(fh.read().decode("utf-8", errors="replace").replace("\x00", ""))
    return "\n".join(parts)


def evaluate(new_text: str, marker: str) -> str:
    """'inconclusive' = the request never showed up in the logs, so absence proves nothing.
    'leaked' = marker (or its unique hex part, case-insensitive) found. 'clean' = request logged, marker absent."""
    if "/api/chat" not in new_text:
        return "inconclusive"
    low = new_text.lower()
    hex_part = marker.rsplit("-", 1)[-1].lower()
    if marker.lower() in low or hex_part in low:
        return "leaked"
    return "clean"
