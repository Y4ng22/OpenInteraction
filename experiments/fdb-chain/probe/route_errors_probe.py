"""Probe-trigger variant: asr = streaming ASR (Kyutai) + probe v2, rows = Matthew mapper + probe v2, codes = our mapper + probe v2."""
"""Why do latent rows lose tool-call accuracy against the ASR handoff on FD-Bench v3? Paired error analysis.

Runs (same live loop, delegate-only frontend, Matthew's settings, trigger name):
  asr   token + Whisper transcript of all audio heard so far (results-vllm-asr-name-deleg)
  rows  latent rows through kd-r32-ftd-s1 (results-vllm-name-deleg)
Paired over items where both handed off. Pass: FDB-v3's strict scorer, exact argument match (score_chain).
Per expected call: matched to the run's first call of the same function; per argument: right (normalised exact) or
wrong / missing; argument kinds:
  code     letters+digits ids, spelled codes (K2, DELIV, ABC123)
  number   ints and floats
  date     dates and times
  text     everything else (names, cities, product words)
Also per item: turns in the dialogue, self-correction (state_rollback_test), spelled out (letter-by-letter in the
transcript), audio seconds.

    python route_errors.py --fdb-v3-dir ... --out route_errors.json
"""
import argparse
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

B = Path("/local/data/xy2764/fdb-latent")
sys.path.insert(0, str(B / "code/fdb-chain"))
from fdb_tools import FDB_TOOL_NAMES, load_scenarios  # noqa: E402
from score_chain import fdb_modules  # noqa: E402

RUNS = {"asr": B / "results-vllm-asrstream-probe2-deleg/latent-asr.jsonl", "rows": B / "results-vllm-probe2-deleg/latent-rows.jsonl", "new": B / "results-vllm-probe2-deleg-codes/latent-rows.jsonl", "codes": B / "results-vllm-probe2-deleg-codes/latent-rows.jsonl"}


def norm(v):
    return re.sub(r"[\s\-_.,'\"]", "", str(v).lower())


def kind(v):
    if isinstance(v, bool):
        return "enum"
    if isinstance(v, (int, float)):
        return "number"
    s = str(v)
    if re.search(r"\d{4}-\d{2}-\d{2}|\d{1,2}:\d{2}|\b(jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)", s.lower()):
        return "date"
    if re.fullmatch(r"[A-Z0-9\-]{2,}", s) or (re.search(r"\d", s) and re.search(r"[A-Za-z]", s)):
        return "code"
    if re.fullmatch(r"[\d.]+", s):
        return "number"
    return "text"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fdb-v3-dir", type=Path, required=True)
    ap.add_argument("--data-dir", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    epr, etc = fdb_modules(args.fdb_v3_dir, None)
    scen = load_scenarios(args.fdb_v3_dir / "benchmark_data_v2.json")
    runs = {}
    for name, p in RUNS.items():
        runs[name] = {r["id"]: r for r in map(json.loads, p.read_text().splitlines()) if r.get("handoffs")}
    common = sorted(set(runs["asr"]) & set(runs["rows"]) & set(runs["new"]))
    asr_text = {i: next((s["asr_text"] for s in runs["asr"][i].get("backend_steps", []) if s.get("asr_text")), "") for i in common}
    items, argtab, calltab = [], defaultdict(Counter), Counter()
    for i in common:
        s = scen[runs["asr"][i]["scenario_id"]]
        transcript = " ".join(t["user"] for t in s["dialogue"])
        rec = {"id": i, "difficulty": s["difficulty"], "rollback": s["state_rollback_test"], "turns": len(s["dialogue"]),
               "spelled": bool(re.search(r"\b([A-Za-z0-9]-){2,}[A-Za-z0-9]\b", transcript)),
               "rows_len": next((b.get("rows_len") for b in runs["rows"][i].get("backend_steps", []) if b.get("rows_len")), None),
               "transcript": transcript, "whisper": asr_text[i], "expected": s["expected_tool_calls"], "runs": {}}
        for name in RUNS:
            calls = [{"function": c["function"], "args": c["args"]} for c in runs[name][i].get("calls", []) if c["function"] in FDB_TOOL_NAMES]
            ok = epr.evaluate_scenario_pass(s, calls, use_llm=False)
            per = []
            for e in s["expected_tool_calls"]:
                got = next((c for c in calls if c["function"] == e["function"]), None)
                calltab[(name, "tool found" if got else "tool missing")] += 1
                for k, v in e["args"].items():
                    if isinstance(v, str) and v.startswith("$RESULT"):
                        continue
                    if got is None:
                        st = "no call"
                    elif k not in got["args"]:
                        st = "arg missing"
                    else:
                        st = "right" if norm(got["args"][k]) == norm(v) else "wrong"
                    argtab[(name, kind(v))][st] += 1
                    per.append({"fn": e["function"], "arg": k, "want": v, "got": None if got is None else got["args"].get(k),
                                "kind": kind(v), "status": st,
                                "in_whisper": norm(v) in norm(asr_text[i]) if not isinstance(v, (int, float)) else None})
            extra = Counter(c["function"] for c in calls) - Counter(e["function"] for e in s["expected_tool_calls"])
            rec["runs"][name] = {"passed": ok["passed"], "reason": ok["failure_reason"], "args": per,
                                 "calls": calls, "extra_calls": sum(extra.values())}
        items.append(rec)
    n = len(items)
    P = {name: sum(r["runs"][name]["passed"] for r in items) for name in RUNS}
    both = Counter((r["runs"]["asr"]["passed"], r["runs"]["rows"]["passed"]) for r in items)
    out = {"paired": n, "pass": P, "asr_only": both[(True, False)], "rows_only": both[(False, True)],
           "both": both[(True, True)], "neither": both[(False, False)],
           "args": {f"{a}/{k}": dict(c) for (a, k), c in sorted(argtab.items())},
           "calls": {f"{a}/{k}": c for (a, k), c in sorted(calltab.items())}}
    # by item feature: pass rates
    for feat in ("rollback", "spelled", "turns", "difficulty"):
        tab = defaultdict(lambda: [0, 0, 0])
        for r in items:
            t = tab[str(r[feat])]
            t[0] += 1; t[1] += r["runs"]["asr"]["passed"]; t[2] += r["runs"]["rows"]["passed"]
        out[f"by_{feat}"] = {k: f"n={v[0]} asr={v[1]} rows={v[2]}" for k, v in sorted(tab.items())}
    # extra calls
    out["extra_calls"] = {name: sum(r["runs"][name]["extra_calls"] > 0 for r in items) for name in RUNS}
    print(json.dumps(out, indent=1))
    args.out.write_text(json.dumps({"summary": out, "items": items}, indent=1))


if __name__ == "__main__":
    main()
