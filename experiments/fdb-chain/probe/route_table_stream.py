"""E1/E2 for the results page: latency and accuracy of the handoff routes on FD-Bench v3, paired over items where
every route handed off. Accuracy with FDB-v3's own scorer, exact argument match (no LLM judge)."""
import json, sys
from pathlib import Path
import numpy as np
B = Path("/local/data/xy2764/fdb-latent")
sys.path.insert(0, str(B / "code/fdb-chain"))
from fdb_tools import load_scenarios
from score_chain import fdb_modules, score_file
V = Path("/local/data/xy2764/data/Full-Duplex-Bench/v3")
RUNS = {"asr": B / "results-vllm-asr-name-deleg/latent-asr.jsonl",
        "rows-name": B / "results-vllm-name-deleg/latent-rows.jsonl",
        "rows-probe1": B / "results-vllm-probe-deleg/latent-rows.jsonl",
        "rows-probe2": B / "results-vllm-probe2-deleg/latent-rows.jsonl",
        "text-close": B / "results-vllm-close-deleg/latent-text.jsonl",
        "rows-name-ep1": B / "results-vllm-name-deleg-ep1/latent-rows.jsonl",
        "rows-name-codes": B / "results-vllm-name-deleg-codes/latent-rows.jsonl",
        "asr-stream": B / "results-vllm-asrstream-name-deleg/latent-asr.jsonl"}
epr, etc = fdb_modules(V, None)
scen = load_scenarios(V / "benchmark_data_v2.json")
lat, acc = {}, {}
for k, p in RUNS.items():
    recs = {r["id"]: r for r in map(json.loads, p.read_text().splitlines())}
    lat[k] = {}
    for i, r in recs.items():
        h = r.get("handoffs") or []
        if h and r.get("request_end_s") is not None:
            e = r["request_end_s"]; h = h[0]
            lat[k][i] = [None if h.get(f) is None else h[f] - e for f in ("start_s", "first_call_s", "delivered_s")]
    acc[k] = {row["id"]: row for row in score_file(p, scen, epr, etc, use_llm=False)}
common = sorted(set.intersection(*[set(v) for v in lat.values()]))
out = {"paired": len(common)}
for k in RUNS:
    L = np.array([[np.nan if x is None else x for x in lat[k][i]] for i in common])
    q = lambda c: [round(float(np.nanmedian(L[:, c])), 2), round(float(np.nanpercentile(L[:, c], 25)), 2), round(float(np.nanpercentile(L[:, c], 75)), 2)]
    A = [acc[k][i] for i in common]
    out[k] = {"start": q(0), "first_call": q(1), "delivered": q(2),
              "pass": f"{sum(a['passed'] for a in A)}/{len(A)}", "f1": round(float(np.mean([a['f1'] for a in A])), 3),
              "args": round(float(np.mean([a['args'] for a in A])), 3)}
    # also over all 100 items of the run
    allr = list(acc[k].values())
    out[k]["pass_all"] = f"{sum(a['passed'] for a in allr)}/{len(allr)}"
print(json.dumps(out, indent=1))

from math import comb
def sign(w, l):
    n = w + l
    return min(1.0, 2 * sum(comb(n, i) for i in range(min(w, l) + 1)) / 2 ** n) if n else 1.0
for a in ("text-close", "rows-name", "rows-name-ep1", "rows-probe2"):
    w = sum(acc[a][i]["passed"] and not acc["asr"][i]["passed"] for i in common)
    l = sum(acc["asr"][i]["passed"] and not acc[a][i]["passed"] for i in common)
    print(f"{a} vs asr: +{w} / -{l}, p = {sign(w, l):.3g}")
