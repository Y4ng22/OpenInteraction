"""FD-Bench v3 route table over the items every listed route handed off: median first-call time after request end,
strict pass, tool F1, argument accuracy, and sign tests. Usage: python score_all.py key=results.jsonl ... [--vs a,b ...]"""
import json, sys
from math import comb
from pathlib import Path

import numpy as np

B = Path("/local/data/xy2764/fdb-latent")
sys.path.insert(0, str(B / "code/fdb-chain"))
from fdb_tools import load_scenarios  # noqa: E402
from score_chain import fdb_modules, score_file  # noqa: E402

V = Path("/local/data/xy2764/data/Full-Duplex-Bench/v3")
epr, etc = fdb_modules(V, None)
scen = load_scenarios(V / "benchmark_data_v2.json")
R, vs = {}, []
for a in sys.argv[1:]:
    if "=" in a:
        k, p = a.split("=", 1)
        R[k] = p
    else:
        vs.append(a.split(","))
recs = {k: {r["id"]: r for r in map(json.loads, open(B / p))} for k, p in R.items()}
sc = {k: {r["id"]: r for r in score_file(B / p, scen, epr, etc, use_llm=False)} for k, p in R.items()}
ok = lambda k, i: bool(recs[k][i].get("handoffs")) and recs[k][i].get("request_end_s") is not None
first = next(iter(R))
common = [i for i in recs[first] if all(i in recs[k] and ok(k, i) for k in R)]
print("paired", len(common))
for k in R:
    fc = np.nanmedian([np.nan if recs[k][i]["handoffs"][0].get("first_call_s") is None
                       else recs[k][i]["handoffs"][0]["first_call_s"] - recs[k][i]["request_end_s"] for i in common])
    A = [sc[k][i] for i in common]
    print(f"{k:8s} first_call {fc:.2f}  pass {sum(a['passed'] for a in A)}/{len(A)}  f1 {np.mean([a['f1'] for a in A]):.3f}  args {np.mean([a['args'] for a in A]):.3f}")
for a, b in vs:
    p = sum(sc[a][i]["passed"] and not sc[b][i]["passed"] for i in common)
    m = sum(sc[b][i]["passed"] and not sc[a][i]["passed"] for i in common)
    n = p + m
    pv = min(1, 2 * sum(comb(n, j) for j in range(0, min(p, m) + 1)) / 2 ** n) if n else 1
    print(f"{a} vs {b}: +{p} / -{m}, p = {pv:.3f}")
