import json, numpy as np
from sklearn.metrics import roc_auc_score
d = json.load(open("fdb_probe_errors.json"))
rng = np.random.default_rng(0)
for cfg, recs in d.items():
    y = np.array([x["label"] for x in recs]); p = np.array([x["p_first"] for x in recs])
    b = []
    for _ in range(2000):
        k = rng.integers(0, len(y), len(y))
        if y[k].all() or (~y[k]).all():
            continue
        b.append(roc_auc_score(y[k], p[k]))
    print(cfg, "AUC 95% CI", np.percentile(b, [2.5, 97.5]).round(3))
def row(x, n=200):
    return f'{x["p_first"]:.2f} {x["id"][:22]} {x["difficulty"]} calls={x["names"]} | U: {x["user"][:n]} | F: {x["first_text"][:90]!r}'
D, S = d["deleg"], d["split"]
print("\n== deleg: NOT delegated")
for x in sorted([x for x in D if not x["label"]], key=lambda x: -x["p_first"]): print(row(x, 230))
lo = sorted([x for x in D if x["label"] and x["p_first"] < 0.5], key=lambda x: x["p_first"])
print(f"\n== deleg: delegated but p<0.5 ({len(lo)})")
for x in lo: print(row(x))
print("\n== split: delegated")
for x in sorted([x for x in S if x["label"]], key=lambda x: -x["p_first"]): print(row(x))
print("\n== split: not delegated, p>=0.4")
for x in sorted([x for x in S if not x["label"] and x["p_first"] >= 0.4], key=lambda x: -x["p_first"]): print(row(x))
