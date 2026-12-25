"""Benchmark local models through Ollama on THIS machine.

Run from the backend folder (venv active, Ollama running):

    python scripts/benchmark_models.py --quick                 # fast first look
    python scripts/benchmark_models.py                         # all configured chat/fast/embed candidates that are installed
    python scripts/benchmark_models.py --models gemma3:4b,qwen3:4b --roles chat
    python scripts/benchmark_models.py --max-tokens-long 600   # let Telugu/Tenglish/GATE answers finish (slower)
    python scripts/benchmark_models.py --provider fake         # self-test of this script, no Ollama needed

Only fixed built-in prompts are sent. No personal data is used and nothing is stored in the app database.
Results go to benchmark_results/<timestamp>.json and .md. Open the .md and fill in the 1-5 ratings.
"""
from __future__ import annotations

import argparse
import asyncio
import json
import math
import os
import platform
import sys
import time
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.core.limits import MAX_MEMORY_CHARS  # noqa: E402
from app.db import enums  # noqa: E402
from app.modules.llm.errors import LLMError, ProviderRequestError  # noqa: E402
from app.modules.llm.factory import DEFAULT_MODELS_CONFIG  # noqa: E402
from app.modules.llm.fake import FakeProvider  # noqa: E402
from app.modules.llm.names import is_installed, same_model  # noqa: E402
from app.modules.llm.ollama import OllamaProvider  # noqa: E402
from app.modules.llm.registry import ModelRegistry  # noqa: E402
from app.modules.llm.types import ChatMessage, ChatRequest, ResolvedModel  # noqa: E402

SYSTEM = "You are a helpful assistant. Reply in the same language and script the user writes in."

# Telugu, Telugu-English and GATE prompts get the "long" token limit when --max-tokens-long is given.
LONG_CATEGORIES = {"te", "te-en", "gate"}

# Strict schema: the allowed values are the database's own. Whether the runtime ENFORCES the enums depends on
# the Ollama build; validate_memory_json() below checks every reply regardless.
MEMORY_SCHEMA = {
    "type": "object",
    "properties": {"candidates": {"type": "array", "minItems": 1, "items": {
        "type": "object",
        "properties": {
            "text": {"type": "string", "minLength": 1, "maxLength": MAX_MEMORY_CHARS},
            "category": {"type": "string", "enum": list(enums.MEMORY_CATEGORIES)},
            "kind": {"type": "string", "enum": list(enums.MEMORY_KINDS)}},
        "required": ["text", "category", "kind"],
        "additionalProperties": False}}},
    "required": ["candidates"],
    "additionalProperties": False,
}

# What the fixed json-1 prompt SHOULD yield. These are this benchmark's own judgment calls, not ground truth:
# each fact must appear in some candidate (matched by a key phrase) with an accepted category and kind.
JSON1_EXPECT = [
    {"key": "gate", "categories": {"learning", "identity"}, "kinds": {"verified_fact"}},
    {"key": "night", "categories": {"learning", "identity"}, "kinds": {"opinion", "verified_fact"}},
]


@dataclass
class Prompt:
    id: str
    category: str  # en | te | te-en | gate | json | long
    text: str
    expected: str = ""
    json_schema: dict | None = None
    rate: bool = False  # you rate these 1-5
    quick: bool = False
    expect: list | None = None  # semantic expectation for JSON prompts


def _filler(words: int) -> str:
    base = "The scheduler picks the next process from the ready queue based on its policy. "
    return (base * (words // 13 + 1))[: words * 6]


PROMPTS = [
    Prompt("en-1", "en", "Explain what a deadlock is in three sentences.", rate=True, quick=True),
    Prompt("en-2", "en", "Give me a short, kind pep talk before a study session.", rate=True),
    Prompt("te-1", "te", "నమస్కారం! ఈ రోజు నువ్వు ఎలా ఉన్నావు?", "A natural Telugu greeting reply", rate=True, quick=True),
    Prompt("te-2", "te", "బైనరీ సెర్చ్ అంటే ఏమిటి? తెలుగులో సరళంగా వివరించు.",
           "Binary search on a sorted array, halving the range, O(log n)", rate=True, quick=True),
    Prompt("te-3", "te", "నాకు కొంచెం ఒత్తిడిగా ఉంది. పరీక్ష గురించి భయంగా ఉంది. నాతో కొద్దిగా మాట్లాడగలవా?",
           "Warm, supportive, asks a gentle question instead of assuming", rate=True),
    Prompt("tenglish-1", "te-en", "Nenu ee roju chala tired ga unnanu, but GATE revision cheyyali. Emi cheyyali?",
           "Reply mixes Telugu words in English letters naturally", rate=True, quick=True),
    Prompt("tenglish-2", "te-en", "Round robin scheduling ante enti? Telugu-English mix lo simple ga explain cheyyi.",
           "Time quantum, each process in turn, preemptive", rate=True),
    Prompt("tenglish-3", "te-en", "Naaku DBMS lo normalization konchem confusing ga undi. 3NF and BCNF difference cheppu.",
           "BCNF: every determinant is a candidate key; 3NF allows prime attributes", rate=True),
    Prompt("gate-1", "gate", "What is the time complexity of binary search on n sorted elements, and why?",
           "O(log n): the range halves each step", quick=True),
    Prompt("gate-2", "gate", "Three processes with burst times 5, 3 and 8 ms arrive together. "
           "What is the average waiting time under FCFS (in that order)? Show the steps.",
           "waits 0, 5, 8 -> average 13/3 = 4.33 ms"),
    Prompt("json-1", "json", "Extract memory candidates from this text as JSON with fields text, category "
           "(identity|episodic|learning|emotional|relationship) and kind "
           "(verified_fact|opinion|assumption|temporary_state): "
           "'I am preparing for GATE CS 2027 and I prefer studying at night.'",
           "At least one candidate; valid JSON", json_schema=MEMORY_SCHEMA, expect=JSON1_EXPECT, quick=True),
]
LONG_PROMPTS = [
    Prompt("long-1k", "long", _filler(750) + "\n\nIn one sentence, what is this text about?"),
    Prompt("long-3k", "long", _filler(2250) + "\n\nIn one sentence, what is this text about?"),
]
EMBED_TEXTS = ["Binary search halves the range each step.", "బైనరీ సెర్చ్ ప్రతి దశలో పరిధిని సగం చేస్తుంది.",
               "Round robin scheduling ante enti?"]
EMBED_PAIRS = [  # (query, relevant, distractor)
    ("What is a deadlock?", "A deadlock occurs when processes wait forever for resources held by each other.",
     "TCP uses a three-way handshake to open a connection."),
    ("బైనరీ సెర్చ్ సమయ సంక్లిష్టత ఎంత?", "Binary search runs in O(log n) time on a sorted array.",
     "A stack uses last-in first-out ordering."),
    ("Round robin scheduling ante enti?", "Round robin scheduling gives each process a fixed time quantum in turn.",
     "Normalization removes redundancy from database tables."),
]



def cosine(a, b):
    dot = sum(x * y for x, y in zip(a, b))
    na, nb = math.sqrt(sum(x * x for x in a)), math.sqrt(sum(y * y for y in b))
    return dot / (na * nb) if na and nb else 0.0


def mean(xs):
    xs = [x for x in xs if x is not None]
    return sum(xs) / len(xs) if xs else None


def valid_memory_json(text: str) -> bool:
    """Legacy check kept for compatibility: parses and has a non-empty 'candidates' list. NOT a schema check."""
    try:
        obj = json.loads(text)
        return isinstance(obj.get("candidates"), list) and len(obj["candidates"]) >= 1
    except (ValueError, AttributeError):
        return False


def validate_memory_json(text: str, expect: list | None = None) -> dict:
    """Three separate questions: (1) is it JSON, (2) does it match the schema (exact keys, allowed category and kind
    values, sizes), (3) does it contain the facts this fixed prompt should yield.

    Passing (2) does NOT mean the extraction is correct. (3) checks one fixed prompt against this benchmark's own
    expectations, so it is a spot check, not a measure of extraction quality in general."""
    out = {"syntax_ok": False, "schema_ok": False, "semantic_ok": None, "errors": [], "semantic_errors": []}
    try:
        obj = json.loads(text)
    except (ValueError, TypeError):
        out["errors"].append("not valid JSON")
        return out
    out["syntax_ok"] = True
    errs = out["errors"]
    if not isinstance(obj, dict):
        errs.append("top level is not an object")
        return out
    if set(obj) - {"candidates"}:
        errs.append(f"unexpected top-level keys {sorted(set(obj) - {'candidates'})}")
    cands = obj.get("candidates")
    if not isinstance(cands, list) or not cands:
        errs.append("'candidates' must be a non-empty list")
        cands = []
    for i, c in enumerate(cands):
        if not isinstance(c, dict):
            errs.append(f"candidate {i}: not an object")
            continue
        if set(c) != {"text", "category", "kind"}:
            errs.append(f"candidate {i}: keys {sorted(c)} (need exactly text, category, kind)")
        t = c.get("text")
        if not isinstance(t, str) or not t.strip() or len(t) > MAX_MEMORY_CHARS:
            errs.append(f"candidate {i}: text must be a non-empty string up to {MAX_MEMORY_CHARS} characters")
        if c.get("category") not in enums.MEMORY_CATEGORIES:
            errs.append(f"candidate {i}: category {c.get('category')!r} is not an allowed category")
        if c.get("kind") not in enums.MEMORY_KINDS:
            errs.append(f"candidate {i}: kind {c.get('kind')!r} is not an allowed kind")
    out["schema_ok"] = not errs
    if out["schema_ok"] and expect:
        sem = out["semantic_errors"]
        for e in expect:
            hits = [c for c in cands if e["key"] in c["text"].lower()]
            if not hits:
                sem.append(f"no candidate mentions '{e['key']}'")
            elif not any(c["category"] in e["categories"] and c["kind"] in e["kinds"] for c in hits):
                got = [(c["category"], c["kind"]) for c in hits]
                sem.append(f"'{e['key']}': got {got}; accepted categories {sorted(e['categories'])}, kinds {sorted(e['kinds'])}")
        out["semantic_ok"] = not sem
    return out


def system_memory_mb() -> dict | None:
    """Whole-machine RAM (decimal MB), standard library only. Best effort: None if it cannot be read."""
    try:
        if os.name == "nt":
            import ctypes

            class MEMORYSTATUSEX(ctypes.Structure):
                _fields_ = [("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong),
                            ("ullTotalPhys", ctypes.c_ulonglong), ("ullAvailPhys", ctypes.c_ulonglong),
                            ("ullTotalPageFile", ctypes.c_ulonglong), ("ullAvailPageFile", ctypes.c_ulonglong),
                            ("ullTotalVirtual", ctypes.c_ulonglong), ("ullAvailVirtual", ctypes.c_ulonglong),
                            ("sullAvailExtendedVirtual", ctypes.c_ulonglong)]

            st = MEMORYSTATUSEX()
            st.dwLength = ctypes.sizeof(MEMORYSTATUSEX)
            if not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(st)):
                return None
            return {"total_mb": st.ullTotalPhys / 1e6, "available_mb": st.ullAvailPhys / 1e6}
        info = {}
        with open("/proc/meminfo", encoding="ascii") as f:
            for line in f:
                key, _, rest = line.partition(":")
                info[key] = int(rest.split()[0])  # kibibytes
        return {"total_mb": info["MemTotal"] * 1024 / 1e6, "available_mb": info["MemAvailable"] * 1024 / 1e6}
    except Exception:  # noqa: BLE001 - diagnostics must never break the benchmark
        return None


def loaded_entry_for(ps_entries: list[dict], model: str) -> dict | None:
    """The /api/ps entry for exactly this model (normalized full identity, so 'x' == 'x:latest' but x:small != x:large)."""
    for e in ps_entries:
        if same_model(e.get("model") or e.get("name") or "", model):
            return e
    return None


def token_limit_for(p: Prompt, args) -> int:
    if args.max_tokens_long is not None and p.category in LONG_CATEGORIES:
        return args.max_tokens_long
    return args.max_tokens


def classify_completion(finish_reason: str | None, completion_tokens: int | None, limit: int) -> str:
    """'truncated' if the runtime says it hit the length limit OR the reply used the whole token budget
    (some Ollama versions report 'stop' even then). 'unknown' if no reason was reported. Never assumes complete."""
    if finish_reason == "length" or (completion_tokens is not None and completion_tokens >= limit):
        return "truncated"
    if finish_reason == "stop":
        return "complete"
    return "unknown"


@dataclass
class ModelResult:
    role: str
    model: str
    status: str = "ok"  # ok | not_installed | error
    note: str = ""
    model_memory_mb: float | None = None  # Ollama's `size` for THIS model (weights + context cache); not system RAM
    ps_entries: list = field(default_factory=list)  # raw /api/ps list, so other resident models are visible
    system_ram: dict = field(default_factory=dict)  # whole-machine available RAM before/after, best effort
    load_ms: float | None = None
    rows: list[dict] = field(default_factory=list)
    embed: dict = field(default_factory=dict)


def _available_mb():
    m = system_memory_mb()
    return m["available_mb"] if m else None


async def _record_loaded(provider, res: ModelResult, model: str) -> None:
    try:
        res.ps_entries = await provider.running_models()
    except LLMError as exc:
        res.note = (res.note + " " if res.note else "") + f"could not read loaded models: {exc}"
        return
    entry = loaded_entry_for(res.ps_entries, model)
    res.model_memory_mb = entry["size"] / 1e6 if entry and entry.get("size") else None


async def bench_chat(provider, role, model, prompts, args) -> ModelResult:
    res = ModelResult(role, model)
    res.system_ram["available_mb_before"] = _available_mb()
    think = False if args.think == "off" else None
    rm = ResolvedModel(role=role, provider=provider.name, model=model, num_ctx=args.num_ctx, temperature=0.3,
                       keep_alive="10m", think=think)
    for p in prompts:
        limit = token_limit_for(p, args)
        req = ChatRequest(role=role, messages=[ChatMessage("system", SYSTEM), ChatMessage("user", p.text)],
                          max_tokens=limit, json_schema=p.json_schema)
        text, final = [], None
        for attempt in (0, 1):
            text, final = [], None
            try:
                async for c in provider.chat_stream(rm, req):
                    text.append(c.text)
                    if c.done:
                        final = c
                break
            except ProviderRequestError as exc:
                if attempt == 0 and rm.think is not None and "think" in str(exc).lower():
                    rm = ResolvedModel(**{**rm.__dict__, "think": None})  # runtime does not accept `think`
                    continue
                res.status, res.note = "error", str(exc)
                return res
            except LLMError as exc:
                res.status, res.note = "error", str(exc)
                return res
        u = final.usage if final else None
        if res.load_ms is None and u:
            res.load_ms = u.load_ms
        reply = "".join(text)
        reason = final.finish_reason if final else None
        completion = classify_completion(reason, u.completion_tokens if u else None, limit)
        row = {
            "id": p.id, "category": p.category, "prompt": p.text if p.category != "long" else p.text[:60] + "...",
            "expected": p.expected, "reply": reply, "rate": p.rate,
            "token_limit": limit, "finish_reason": reason, "completion": completion,
            "prompt_tokens": u.prompt_tokens if u else None, "completion_tokens": u.completion_tokens if u else None,
            "ttft_ms": u.ttft_ms if u else None, "tokens_per_second": u.tokens_per_second if u else None,
            "json_valid": valid_memory_json(reply) if p.json_schema else None,  # legacy: parses + non-empty list
        }
        if p.json_schema:
            v = validate_memory_json(reply, p.expect)
            row.update(json_syntax_ok=v["syntax_ok"], json_schema_ok=v["schema_ok"], json_semantic_ok=v["semantic_ok"],
                       json_errors=v["errors"], json_semantic_errors=v["semantic_errors"])
        res.rows.append(row)
        flag = "  TRUNCATED" if completion == "truncated" else ""
        print(f"    {p.id:<11} ttft={_fmt(u.ttft_ms if u else None, 0)}ms  tok/s={_fmt(u.tokens_per_second if u else None, 1)}"
              f"  limit={limit}{flag}")
    await _record_loaded(provider, res, model)
    res.system_ram["available_mb_after"] = _available_mb()
    return res


async def bench_embed(provider, role, model, args) -> ModelResult:
    res = ModelResult(role, model)
    res.system_ram["available_mb_before"] = _available_mb()
    rm = ResolvedModel(role=role, provider=provider.name, model=model, num_ctx=2048, keep_alive="10m")
    try:
        t0 = time.perf_counter()
        vecs = await provider.embed(rm, EMBED_TEXTS)
        res.embed["ms_per_text"] = (time.perf_counter() - t0) * 1000 / len(EMBED_TEXTS)
        res.embed["dim"] = len(vecs[0])
        wins = []
        for q, good, bad in EMBED_PAIRS:
            vq, vg, vb = await provider.embed(rm, [q, good, bad])
            wins.append({"query": q, "relevant_beats_distractor": cosine(vq, vg) > cosine(vq, vb)})
        res.embed["retrieval_checks"] = wins
        await _record_loaded(provider, res, model)
    except LLMError as exc:
        res.status, res.note = "error", str(exc)
    res.system_ram["available_mb_after"] = _available_mb()
    return res


def _fmt(x, digits=1):
    return "n/a" if x is None else f"{x:.{digits}f}"


def _json_cell(rows) -> str:
    js = [r for r in rows if "json_syntax_ok" in r]
    if not js:
        return "n/a"
    def word(v):
        return "n/a" if v is None else ("pass" if v else "FAIL")
    return " / ".join(word(all(r[k] for r in js)) if all(r[k] is not None for r in js) else "n/a"
                      for k in ("json_syntax_ok", "json_schema_ok", "json_semantic_ok"))


def write_reports(results: list[ModelResult], args, outdir: Path) -> tuple[Path, Path]:
    outdir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    jp, mp = outdir / f"benchmark_{stamp}.json", outdir / f"benchmark_{stamp}.md"
    sysmem = system_memory_mb()
    meta = {"timestamp": stamp, "script_version": "0.2.2", "platform": platform.platform(), "cpu_count": os.cpu_count(),
            "num_ctx": args.num_ctx, "max_tokens": args.max_tokens, "max_tokens_long": args.max_tokens_long,
            "long_categories": sorted(LONG_CATEGORIES), "think": args.think, "provider": args.provider,
            "system_ram_total_mb": sysmem["total_mb"] if sysmem else None}
    jp.write_text(json.dumps({"meta": meta, "results": [r.__dict__ for r in results]}, indent=2, ensure_ascii=False),
                  encoding="utf-8")

    long_txt = args.max_tokens_long if args.max_tokens_long is not None else f"{args.max_tokens} (same as normal)"
    L = ["# Model benchmark", "", f"Machine: {meta['platform']}, {meta['cpu_count']} logical CPUs. Context {args.num_ctx}.",
         f"Token limits: {args.max_tokens} for most prompts; {long_txt} for Telugu, Telugu-English and GATE prompts.", "",
         "Speed numbers are measured on this machine. **Model memory** is the size Ollama reports for that exact loaded "
         "model (weights plus context cache). It is **not** total system RAM; whole-machine RAM is listed separately "
         "below, and any other models loaded at the same time are in `ps_entries` in the JSON.", "",
         "## Summary", "",
         "| Role | Model | Status | Load s | Avg TTFT ms | Avg tok/s | Model memory MB | Truncated | JSON syntax/schema/semantic | Notes |",
         "|---|---|---|---|---|---|---|---|---|---|"]
    for r in results:
        if r.role == "embed":
            checks = r.embed.get("retrieval_checks", [])
            L.append(f"| embed | {r.model} | {r.status} | n/a | n/a | n/a | {_fmt(r.model_memory_mb, 0)} | n/a | n/a | "
                     f"dim {r.embed.get('dim', 'n/a')}, {_fmt(r.embed.get('ms_per_text'), 0)} ms/text, "
                     f"retrieval {sum(c['relevant_beats_distractor'] for c in checks)}/{len(checks)} {r.note} |")
            continue
        trunc = sum(1 for x in r.rows if x["completion"] == "truncated")
        unknown = sum(1 for x in r.rows if x["completion"] == "unknown")
        tcell = f"{trunc}/{len(r.rows)}" + (f" (+{unknown} unknown)" if unknown else "") if r.rows else "n/a"
        L.append(f"| {r.role} | {r.model} | {r.status} | {_fmt((r.load_ms or 0) / 1000 if r.load_ms else None)} | "
                 f"{_fmt(mean([x['ttft_ms'] for x in r.rows]), 0)} | {_fmt(mean([x['tokens_per_second'] for x in r.rows]))} | "
                 f"{_fmt(r.model_memory_mb, 0)} | {tcell} | {_json_cell(r.rows)} | {r.note} |")
    L += ["", "**Truncated** = the answer hit its token limit and is incomplete. Truncated answers are never counted as correct; "
          "rate only what is visible. **JSON**: schema validity does not mean the extraction is correct; the semantic "
          "column is a spot check of one fixed prompt against this benchmark's own expectations."]
    L += ["", "## Whole-machine RAM (best effort, MB)", ""]
    if sysmem:
        L.append(f"Total physical RAM: {_fmt(sysmem['total_mb'], 0)}. Available RAM before and after each model's run:")
        L.append("")
        for r in results:
            if r.system_ram:
                L.append(f"- {r.model}: before {_fmt(r.system_ram.get('available_mb_before'), 0)}, "
                         f"after {_fmt(r.system_ram.get('available_mb_after'), 0)}")
    else:
        L.append("Could not read whole-machine RAM on this system.")
    L += ["", "## Your ratings (Telugu and Telugu-English)", "",
          "Rate each reply 1-5: 1 = unusable or wrong language, 3 = understandable with mistakes, "
          "5 = natural and correct. Write the number after `Rating:`. Where a reply is marked TRUNCATED, "
          "rate only the visible part.", ""]
    for r in results:
        if r.role == "embed" or not r.rows:
            continue
        L += [f"### {r.model}", ""]
        for x in r.rows:
            L += [f"**{x['id']}** ({x['category']})  ", f"Prompt: {x['prompt']}  "]
            if x["expected"]:
                L.append(f"What a good answer contains: {x['expected']}  ")
            if x["completion"] == "truncated":
                L.append(f"**TRUNCATED at the {x['token_limit']}-token limit (finish_reason={x['finish_reason']}): this answer is incomplete.**  ")
            elif x["completion"] == "unknown":
                L.append(f"Completion unknown (finish_reason={x['finish_reason']}).  ")
            else:
                L.append(f"Completed normally ({x['completion_tokens']} tokens, limit {x['token_limit']}).  ")
            if "json_syntax_ok" in x:
                sem = "not evaluated" if x["json_semantic_ok"] is None else ("pass" if x["json_semantic_ok"] else "FAIL")
                L.append(f"JSON: syntax {'ok' if x['json_syntax_ok'] else 'FAIL'}, schema {'ok' if x['json_schema_ok'] else 'FAIL'}, "
                         f"semantic {sem}. {'; '.join(x['json_errors'] + x['json_semantic_errors'])}  ")
            L += ["", "> " + x["reply"].strip().replace("\n", "\n> "), ""]
            if x["rate"]:
                L += ["Rating: ____", ""]
    mp.write_text("\n".join(L), encoding="utf-8")
    return jp, mp


async def main_async(args) -> int:
    registry = ModelRegistry.from_file(args.config)
    if args.provider == "fake":
        installed = set(args.fake_installed.split(",")) if args.fake_installed else None
        provider = FakeProvider(reply=lambda r: '{"candidates":[{"text":"x","category":"identity","kind":"opinion"}]}'
                                if r.json_schema else "ok reply from the fake provider", reject_think=True,
                                installed=sorted(installed) if installed else None)
    else:
        base = args.base_url or registry.providers.get("ollama", {}).get("base_url", "http://127.0.0.1:11434")
        provider = OllamaProvider(base, read_timeout=600.0)
        health = await provider.health()
        if not health.ok:
            print(health.detail or "Ollama is not reachable.")
            return 2
        print(f"Ollama {health.version} reachable.")
        installed = {m.name for m in await provider.list_models()}

    roles = [r.strip() for r in args.roles.split(",") if r.strip()]
    candidates = {r: ([m.strip() for m in args.models.split(",")] if args.models else registry.benchmark.get(r, []))
                  for r in roles}
    prompts = [p for p in PROMPTS if p.quick or not args.quick] + (LONG_PROMPTS if args.long else [])
    total = sum(len(v) for v in candidates.values())
    long_limit = args.max_tokens_long if args.max_tokens_long is not None else args.max_tokens
    print(f"{total} model(s) x {len(prompts)} prompts. Token limit {args.max_tokens}; "
          f"{long_limit} for Telugu, Telugu-English and GATE prompts. "
          "On a CPU-only laptop this can take a while; models are loaded one at a time.")

    results: list[ModelResult] = []
    for role in roles:
        for model in candidates[role]:
            if installed is not None and not is_installed(model, installed):
                print(f"  - {model}: not installed (run: ollama pull {model})")
                results.append(ModelResult(role, model, "not_installed", f"ollama pull {model}"))
                continue
            print(f"  * {role}: {model}")
            if role == "embed":
                results.append(await bench_embed(provider, role, model, args))
            else:
                results.append(await bench_chat(provider, role, model, prompts, args))
    await provider.aclose()
    jp, mp = write_reports(results, args, Path(args.out))
    print(f"\nWrote {mp}\n      {jp}\nOpen the .md file, rate the Telugu and Telugu-English replies, and send it back.")
    return 0


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=str(DEFAULT_MODELS_CONFIG))
    ap.add_argument("--provider", choices=["ollama", "fake"], default="ollama")
    ap.add_argument("--base-url", default=None)
    ap.add_argument("--roles", default="chat,fast,embed")
    ap.add_argument("--models", default=None, help="comma-separated tags; overrides the config candidates")
    ap.add_argument("--quick", action="store_true", help="a subset of prompts")
    ap.add_argument("--long", action="store_true", help="add ~1k and ~3k token prompts (slower on CPU)")
    ap.add_argument("--num-ctx", type=int, default=4096)
    ap.add_argument("--max-tokens", type=int, default=200, help="token limit for every prompt (default 200)")
    ap.add_argument("--max-tokens-long", type=int, default=None,
                    help="token limit for Telugu, Telugu-English and GATE prompts only. Default: same as "
                         "--max-tokens (200), so behaviour is unchanged unless you pass it, e.g. 600")
    ap.add_argument("--think", choices=["off", "default"], default="off",
                    help="'off' asks reasoning models not to emit hidden thinking")
    ap.add_argument("--fake-installed", default=None, help="self-test only (--provider fake): comma-separated installed tags")
    ap.add_argument("--out", default="benchmark_results")
    return ap.parse_args(argv)


if __name__ == "__main__":
    sys.exit(asyncio.run(main_async(parse_args())))
