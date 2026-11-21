"""Probe and frontend on the FD-Bench split run with the frontend holding FRONT (60 of 100 items need a tool it lacks)."""
import json, sys
from pathlib import Path
import numpy as np
from sklearn.metrics import roc_auc_score
FRONT = {"add_to_cart", "modify_autopay", "search_apartments", "search_flights", "search_products"}
V = Path("/local/data/xy2764/data/Full-Duplex-Bench/v3/fdb_v3_data_released")
rows = [json.loads(l) for l in Path(sys.argv[1]).read_text().splitlines() if l.strip()]
rec = []
for r in rows:
    exp = {u["function"] for u in json.loads((V / r["id"] / "metadata.json").read_text())["expected_tool_calls"]}
    names = [c["name"] for c in r.get("frontend_calls", [])]
    got = "spawn" if "spawn_thinking" in names else ("own" if names else "none")
    rec.append({"id": r["id"], "gold": bool(exp - FRONT), "front": got, "p": r["probe"][0]["p"] if r.get("probe") else None,
                "err": r.get("error")})
print("items", len(rec), "errors", sum(bool(x["err"]) for x in rec), "no probe check", sum(x["p"] is None for x in rec))
gold = np.array([x["gold"] for x in rec]); fr = np.array([x["front"] for x in rec])
print("gold delegate", gold.sum(), "/", len(rec))
print("frontend decision vs gold: correct", int(((fr == "spawn") == gold).sum()), "/", len(rec))
for g in (True, False):
    m = gold == g
    print(f"  gold {'delegate' if g else 'own'}: spawn {int((fr[m]=='spawn').sum())} own {int((fr[m]=='own').sum())} none {int((fr[m]=='none').sum())}")
ok = [x for x in rec if x["p"] is not None]
p = np.array([x["p"] for x in ok]); yf = np.array([x["front"] == "spawn" for x in ok]); yg = np.array([x["gold"] for x in ok])
rng = np.random.default_rng(0)
def ci(y, s):
    b = []
    for _ in range(2000):
        k = rng.integers(0, len(y), len(y))
        if y[k].all() or (~y[k]).all(): continue
        b.append(roc_auc_score(y[k], s[k]))
    return np.percentile(b, [2.5, 97.5]).round(3).tolist()
for name, y in (("frontend decision", yf), ("rule gold", yg)):
    print(f"probe vs {name}: positives {y.sum()}/{len(y)}  AUC {roc_auc_score(y, p):.3f} CI {ci(y, p)}  majority {max(y.mean(), 1-y.mean()):.2f}")
    for t in (0.75, 0.5):
        f = p >= t
        print(f"   t={t}: acc {int((f == y).sum())}/{len(y)}  recall {int((f & y).sum())}/{int(y.sum())}  false fires {int((f & ~y).sum())}/{int((~y).sum())}")
