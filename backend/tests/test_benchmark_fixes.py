"""Regression tests for the 0.2.2 benchmark fixes (model discovery, memory attribution, truncation, strict JSON)."""
import asyncio
import hashlib
import json
from pathlib import Path

import pytest

from app.db import enums
from app.modules.llm.fake import FakeProvider
from scripts import benchmark_models as bm

# Fingerprint of every fixed prompt, embed text and the system prompt, taken BEFORE the 0.2.2 changes.
# If this fails, the prompts changed and results are no longer comparable with earlier runs.
PROMPT_FINGERPRINT = "f33b87688d07ba3fbfc8a137cf84fdc3b2d634a604e63022c59a8c4dea4730e2"

# The two real json-1 replies from the first Windows benchmark run (fixed benchmark text, no personal data).
REAL_4B = ('{"candidates": [\n    {"text": "I am preparing for GATE CS 2027", "category": "learning", "kind": "verified_fact"},\n'
           '    {"text": "I prefer studying at night", "category": "temporary_state", "kind": "opinion"}\n]}')
REAL_1B = ('{"candidates": [{"text": "preparing for GATE CS 2027", "category": "learning", "kind": "temporary_state"}, '
           '{"text": "studying at night", "category": "relationship", "kind": "relationship"}]}')
GOOD = ('{"candidates": [{"text": "Preparing for GATE CS 2027", "category": "learning", "kind": "verified_fact"}, '
        '{"text": "Prefers studying at night", "category": "identity", "kind": "opinion"}]}')


def args(*extra):
    return bm.parse_args(["--provider", "fake", *extra])


def run_bench(provider, model="m:1", prompts=None, *extra):
    a = args(*extra)
    return asyncio.run(bm.bench_chat(provider, "chat", model, prompts or [bm.PROMPTS[0]], a)), a


def prompt(pid):
    return next(p for p in bm.PROMPTS if p.id == pid)


# ---- fixed prompts ----------------------------------------------------------------------------------
def test_benchmark_prompts_are_unchanged():
    payload = json.dumps([[p.id, p.category, p.text, p.expected, p.rate, p.quick] for p in bm.PROMPTS + bm.LONG_PROMPTS]
                         + [bm.EMBED_TEXTS, bm.EMBED_PAIRS, bm.SYSTEM], ensure_ascii=False, sort_keys=True)
    assert hashlib.sha256(payload.encode("utf-8")).hexdigest() == PROMPT_FINGERPRINT


# ---- model discovery in the benchmark -----------------------------------------------------------------
def _run_main(tmp_path, *extra):
    a = bm.parse_args(["--provider", "fake", "--out", str(tmp_path), "--quick", *extra])
    assert asyncio.run(bm.main_async(a)) == 0
    data = json.loads(sorted(Path(tmp_path).glob("*.json"))[-1].read_text(encoding="utf-8"))
    return {r["model"]: r["status"] for r in data["results"]}


def test_benchmark_finds_bge_m3_when_ollama_lists_latest(tmp_path):
    st = _run_main(tmp_path, "--roles", "embed", "--models", "bge-m3", "--fake-installed", "bge-m3:latest,gemma3:4b")
    assert st == {"bge-m3": "ok"}


def test_benchmark_discovery_edge_cases(tmp_path):
    st = _run_main(tmp_path, "--roles", "chat", "--models", "gemma3:4b,gemma3,gemma3:12b",
                   "--fake-installed", "gemma3:4b")
    assert st == {"gemma3:4b": "ok", "gemma3": "not_installed", "gemma3:12b": "not_installed"}


# ---- memory attribution ---------------------------------------------------------------------------------
TWO = [{"name": "gemma3:1b", "model": "gemma3:1b", "size": 900_000_000, "size_vram": 0},
       {"name": "gemma3:4b", "model": "gemma3:4b", "size": 2_900_000_000, "size_vram": 0}]


def test_model_memory_matches_the_exact_model_when_two_same_family_models_are_loaded():
    for model, mb in (("gemma3:4b", 2900.0), ("gemma3:1b", 900.0)):
        res, _ = run_bench(FakeProvider("ok", running=TWO), model)
        assert res.model_memory_mb == pytest.approx(mb), model


def test_model_memory_bare_name_matches_latest_and_bare_does_not_match_other_tags():
    res, _ = run_bench(FakeProvider("ok", running=[{"name": "bge-m3:latest", "size": 1_200_000_000}]), "bge-m3")
    assert res.model_memory_mb == pytest.approx(1200.0)
    res, _ = run_bench(FakeProvider("ok", running=TWO), "gemma3")  # family name only: must NOT take 1b or 4b
    assert res.model_memory_mb is None


def test_raw_loaded_model_entries_are_preserved_in_the_json_and_memory_is_labelled(tmp_path):
    res, a = run_bench(FakeProvider("ok", running=TWO), "gemma3:4b")
    assert res.ps_entries == TWO
    jp, mp = bm.write_reports([res], a, tmp_path)
    saved = json.loads(jp.read_text(encoding="utf-8"))["results"][0]
    assert saved["ps_entries"] == TWO and saved["model_memory_mb"] == pytest.approx(2900.0)
    assert "ram_mb" not in saved and "system_ram" in saved  # old ambiguous key is gone
    md = mp.read_text(encoding="utf-8")
    assert "not** total system RAM" in md and "Model memory MB" in md and "Whole-machine RAM" in md


def test_system_memory_is_best_effort_and_consistent():
    m = bm.system_memory_mb()
    assert m is None or (m["total_mb"] >= m["available_mb"] > 0)


# ---- truncation -----------------------------------------------------------------------------------------
LONG_REPLY = " ".join(["word"] * 50)


def test_truncated_reply_is_flagged_not_counted_as_complete(tmp_path):
    res, a = run_bench(FakeProvider(LONG_REPLY), "m:1", [prompt("gate-1")], "--max-tokens", "10")
    row = res.rows[0]
    assert (row["completion"], row["finish_reason"], row["token_limit"], row["completion_tokens"]) == ("truncated", "length", 10, 10)
    _, mp = bm.write_reports([res], a, tmp_path)
    md = mp.read_text(encoding="utf-8")
    assert "TRUNCATED at the 10-token limit" in md and "| 1/1 |" in md


def test_short_reply_is_reported_complete():
    res, _ = run_bench(FakeProvider("short answer"), "m:1", [prompt("gate-1")], "--max-tokens", "10")
    assert res.rows[0]["completion"] == "complete" and res.rows[0]["finish_reason"] == "stop"


@pytest.mark.parametrize("reason,tokens,limit,expected", [
    ("length", 5, 200, "truncated"),   # runtime says so
    ("stop", 200, 200, "truncated"),   # runtime says 'stop' but the whole budget was used
    ("stop", 80, 200, "complete"),
    (None, 80, 200, "unknown"),        # no reason reported: never assume complete
    (None, None, 200, "unknown"),
    ("load", 10, 200, "unknown"),
])
def test_classify_completion(reason, tokens, limit, expected):
    assert bm.classify_completion(reason, tokens, limit) == expected


# ---- --max-tokens-long ------------------------------------------------------------------------------------
def test_defaults_unchanged_without_the_flag():
    a = args()
    assert (a.max_tokens, a.max_tokens_long) == (200, None)
    assert {bm.token_limit_for(p, a) for p in bm.PROMPTS + bm.LONG_PROMPTS} == {200}


def test_long_flag_applies_only_to_telugu_tenglish_and_gate():
    a = args("--max-tokens-long", "600")
    for p in bm.PROMPTS + bm.LONG_PROMPTS:
        expected = 600 if p.category in ("te", "te-en", "gate") else 200
        assert bm.token_limit_for(p, a) == expected, p.id


def test_long_flag_is_independent_of_the_normal_limit_and_recorded():
    a = args("--max-tokens", "300", "--max-tokens-long", "600")
    assert {bm.token_limit_for(p, a) for p in bm.PROMPTS if p.category == "en"} == {300}
    res, _ = run_bench(FakeProvider("x"), "m:1", [prompt("en-1"), prompt("te-2"), prompt("gate-2")], "--max-tokens", "300", "--max-tokens-long", "600")
    assert [r["token_limit"] for r in res.rows] == [300, 600, 600]


# ---- strict JSON --------------------------------------------------------------------------------------------
def test_schema_enums_are_the_databases_own():
    item = bm.MEMORY_SCHEMA["properties"]["candidates"]["items"]["properties"]
    assert item["category"]["enum"] == list(enums.MEMORY_CATEGORIES)
    assert item["kind"]["enum"] == list(enums.MEMORY_KINDS)
    assert bm.MEMORY_SCHEMA["additionalProperties"] is False


def test_real_first_run_replies_pass_the_old_check_but_fail_strict_schema():
    for reply, bad in ((REAL_4B, "category 'temporary_state'"), (REAL_1B, "kind 'relationship'")):
        assert bm.valid_memory_json(reply) is True  # the old check called these fine
        v = bm.validate_memory_json(reply, bm.JSON1_EXPECT)
        assert v["syntax_ok"] and not v["schema_ok"] and v["semantic_ok"] is None
        assert any(bad in e for e in v["errors"])


def test_schema_valid_but_semantically_wrong_output_is_caught():
    wrong = ('{"candidates": [{"text": "preparing for GATE CS 2027", "category": "learning", "kind": "temporary_state"}, '
             '{"text": "studying at night", "category": "relationship", "kind": "opinion"}]}')
    v = bm.validate_memory_json(wrong, bm.JSON1_EXPECT)
    assert v["syntax_ok"] and v["schema_ok"] and v["semantic_ok"] is False
    assert len(v["semantic_errors"]) == 2


def test_missing_expected_fact_is_a_semantic_failure():
    only_one = '{"candidates": [{"text": "Preparing for GATE", "category": "learning", "kind": "verified_fact"}]}'
    v = bm.validate_memory_json(only_one, bm.JSON1_EXPECT)
    assert v["schema_ok"] and v["semantic_ok"] is False and "night" in v["semantic_errors"][0]


def test_correct_output_passes_all_three_levels_and_schema_pass_is_not_correctness():
    v = bm.validate_memory_json(GOOD, bm.JSON1_EXPECT)
    assert (v["syntax_ok"], v["schema_ok"], v["semantic_ok"]) == (True, True, True)
    # a perfectly schema-valid answer about something else entirely still fails the semantic spot check
    other = '{"candidates": [{"text": "The sky is blue", "category": "identity", "kind": "verified_fact"}]}'
    v2 = bm.validate_memory_json(other, bm.JSON1_EXPECT)
    assert v2["schema_ok"] is True and v2["semantic_ok"] is False


@pytest.mark.parametrize("bad", [
    "not json", "[1, 2]", '{"candidates": []}', '{"candidates": "x"}', '{}',
    '{"candidates": [{"text": "a", "category": "identity"}]}',                                   # missing key
    '{"candidates": [{"text": "a", "category": "identity", "kind": "opinion", "extra": 1}]}',  # extra key
    '{"candidates": [{"text": "", "category": "identity", "kind": "opinion"}]}',               # empty text
    '{"candidates": [{"text": "a", "category": "identity", "kind": "opinion"}], "note": "x"}', # extra top-level
    '{"candidates": [5]}',
])
def test_schema_rejects_malformed_candidates(bad):
    assert bm.validate_memory_json(bad)["schema_ok"] is False


def test_benchmark_run_reports_the_three_json_levels(tmp_path):
    a = bm.parse_args(["--provider", "fake", "--out", str(tmp_path), "--quick", "--roles", "chat", "--models", "m:1"])
    assert asyncio.run(bm.main_async(a)) == 0
    md = sorted(Path(tmp_path).glob("*.md"))[-1].read_text(encoding="utf-8")
    assert "pass / pass / FAIL" in md  # the fake's reply is valid JSON, matches the schema, but misses the expected facts
    assert "schema validity does not mean the extraction is correct" in md
