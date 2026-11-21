"""FD-Bench, frozen probe v2 vs the old probe, scored at the same checks of the same live runs (PROTOCOL-probe-v2.md).
    python score_probe2.py results-vllm-probe2-split2/latent-rows.jsonl split2
    python score_probe2.py results-vllm-probe2-deleg/latent-rows.jsonl deleg"""
import json, pickle, sys
from pathlib import Path
import numpy as np
from sklearn.metrics import roc_auc_score
FRONT = {"split2": {"add_to_cart", "modify_autopay", "search_apartments", "search_flights", "search_products"}, "deleg": set()}
V = Path("/local/data/xy2764/data/Full-Duplex-Bench/v3/fdb_v3_data_released")
P = Path("/local/data/xy2764/fdb-latent/probe")
new = pickle.load(open(P / "probe_v2.pkl", "rb"))
rows = [json.loads(l) for l in Path(sys.argv[1]).read_text().splitlines() if l.strip()]
cfg = sys.argv[2]
rng = np.random.default_rng(0)
recs = []
for r in rows:
    exp = {u["function"] for u in json.loads((V / r["id"] / "metadata.json").read_text())["expected_tool_calls"]}
    names = [c["name"] for c in r.get("frontend_calls", [])]
    pr = r.get("probe") or []
    h = (r.get("handoffs") or [{}])[0]
    recs.append({"id": r["id"], "front": "spawn_thinking" in names, "gold": bool(exp - FRONT[cfg]), "checks": pr,
                 "name_s": h.get("decision_s"), "end_s": r.get("request_end_s")})
def ci(y, s):
    b = []
    for _ in range(2000):
        k = rng.integers(0, len(y), len(y))
        if y[k].all() or (~y[k]).all(): continue
        b.append(roc_auc_score(y[k], s[k]))
    return np.percentile(b, [2.5, 97.5]).round(3).tolist() if b else None
def report(name, key, t, first_only):
    s, fire_s = [], []
    for x in recs:
        cs = [c for c in x["checks"] if key in c] if key != "p" else x["checks"]
        if first_only: cs = cs[:1]
        ps = [c[key] for c in cs]
        s.append(max(ps) if ps else 0.0)
        fire_s.append(next((c["s"] for c in cs if c[key] >= t), None))
    s = np.array(s)
    print(f"  {name}  (threshold {t})")
    for lab in ("front", "gold"):
        y = np.array([x[lab] for x in recs])
        if 0 < y.sum() < len(y):
            f = s >= t
            print(f"    vs {'frontend decision' if lab == 'front' else 'rule':17s} pos {y.sum()}/{len(y)}  AUC {roc_auc_score(y, s):.3f} {ci(y, s)}  "
                  f"acc {int((f == y).sum())}/{len(y)}  recall {int((f & y).sum())}/{int(y.sum())}  false fires {int((f & ~y).sum())}/{int((~y).sum())}")
        else:
            f = s >= t
            print(f"    vs {'frontend decision' if lab == 'front' else 'rule':17s} pos {y.sum()}/{len(y)}  recall {int((f & y).sum())}/{int(y.sum())}")
    sav = [x["name_s"] - fs for x, fs in zip(recs, fire_s) if x["front"] and x["name_s"] is not None and fs is not None and fs < x["name_s"]]
    n_del = sum(1 for x in recs if x["front"] and x["name_s"] is not None)
    print(f"    time saved vs name trigger, frontend-delegated items: fired early on {len(sav)}/{n_del}, mean saved {np.mean(sav) if sav else 0:.2f} s "
          f"(over all {n_del}: {np.sum(sav) / max(n_del, 1):.2f} s)")
print(f"== {cfg}: {len(recs)} items, checks per item {np.mean([len(x['checks']) for x in recs]):.2f}")
report(f"probe v2 (layer {new['layer']}, K={new['checks']}), all checks [live trigger]", "p", new["threshold"], False)
report(f"probe v2, first check only", "p", new["threshold"], True)
report("old probe L27, first check only [as deployed before]", "p_probe_L27", 0.75, True)
report("old probe L27, all checks", "p_probe_L27", 0.75, False)
