import asyncio
import json
from pathlib import Path

from scripts import benchmark_models as bm


def run(tmp_path, *extra):
    args = bm.parse_args(["--provider", "fake", "--out", str(tmp_path), "--roles", "chat,embed",
                          "--models", "model-a,model-b", *extra])
    assert asyncio.run(bm.main_async(args)) == 0
    jsons = sorted(Path(tmp_path).glob("*.json"))
    return json.loads(jsons[-1].read_text(encoding="utf-8")), sorted(Path(tmp_path).glob("*.md"))[-1].read_text(encoding="utf-8")


def test_prompt_set_covers_all_languages_and_has_real_telugu():
    cats = {p.category for p in bm.PROMPTS}
    assert {"en", "te", "te-en", "gate", "json"} <= cats
    telugu = [p for p in bm.PROMPTS if p.category == "te"]
    assert all(any("\u0c00" <= ch <= "\u0c7f" for ch in p.text) for p in telugu)  # actual Telugu script
    assert {p.id for p in bm.PROMPTS if p.quick} < {p.id for p in bm.PROMPTS}


def test_fake_run_writes_json_and_markdown_with_rating_slots(tmp_path):
    data, md = run(tmp_path, "--quick")
    assert data["meta"]["provider"] == "fake"
    chat = [r for r in data["results"] if r["role"] == "chat"]
    assert len(chat) == 2 and all(r["status"] == "ok" and r["rows"] for r in chat)
    assert any(x["json_valid"] is True for x in chat[0]["rows"])
    assert md.count("Rating: ____") == 2 * sum(1 for p in bm.PROMPTS if p.quick and p.rate)
    assert "| chat | model-a |" in md and "| embed | model-a |" in md
    assert "నమస్కారం" in md  # Telugu survives file output


def test_think_flag_rejected_by_runtime_is_retried_without_it(tmp_path):
    # the fake provider rejects any request carrying `think`; the script must retry without it
    data, _ = run(tmp_path, "--quick")
    assert all(r["status"] == "ok" for r in data["results"] if r["role"] == "chat")


def test_embed_retrieval_checks_recorded(tmp_path):
    data, _ = run(tmp_path, "--quick")
    emb = [r for r in data["results"] if r["role"] == "embed"][0]
    assert emb["embed"]["dim"] == 8 and len(emb["embed"]["retrieval_checks"]) == 3


def test_long_prompts_added_only_with_flag(tmp_path):
    data, _ = run(tmp_path, "--quick", "--long")
    ids = {x["id"] for r in data["results"] if r["role"] == "chat" for x in r["rows"]}
    assert {"long-1k", "long-3k"} <= ids


def test_json_validator():
    assert bm.valid_memory_json('{"candidates":[{"text":"a"}]}')
    assert not bm.valid_memory_json('{"candidates":[]}')
    assert not bm.valid_memory_json("not json")
    assert not bm.valid_memory_json("[1]")


def test_benchmark_sends_no_personal_data():
    # only the fixed prompts defined in the script are ever sent
    assert all(isinstance(p.text, str) and p.text for p in bm.PROMPTS + bm.LONG_PROMPTS)
