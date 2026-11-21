"""Where the delegation probe goes wrong on FD-Bench v3 live runs: per item, label (frontend called spawn_thinking /
any tool), probe p at each check, timing of the first check against the end of the user's request, domain, text."""
import json, sys
from pathlib import Path
from sklearn.metrics import roc_auc_score
import numpy as np

B = Path("/local/data/xy2764/fdb-latent")
V = Path("/local/data/xy2764/data/Full-Duplex-Bench/v3/fdb_v3_data_released")
out = {}
for cfg in ("deleg", "split"):
    rows = [json.loads(l) for l in (B / f"results-vllm-probe-{cfg}/latent-rows.jsonl").read_text().splitlines() if l.strip()]
    recs = []
    for r in rows:
        meta = json.loads((V / r["id"] / "metadata.json").read_text())
        names = [c["name"] for c in r.get("frontend_calls", [])]
        spoken_units = [u for u in r["units"] if not u["listen"] and u["kind"] == "audio"]
        first_text = "".join(u["raw"] for u in spoken_units[:3])
        recs.append({
            "id": r["id"], "domain": meta["domain"], "difficulty": meta["difficulty"], "turns": len(meta["dialogue"]),
            "n_expected": meta["num_expected_calls"], "disfl": meta.get("disfluency_features", []),
            "rollback": meta.get("state_rollback_test"), "user": " || ".join(d["user"] for d in meta["dialogue"]),
            "label": "spawn_thinking" in names, "names": names,
            "probe": r["probe"], "p_first": r["probe"][0]["p"] if r["probe"] else None,
            "p_max": max((x["p"] for x in r["probe"]), default=None),
            "first_check_s": r["probe"][0]["s"] if r["probe"] else None,
            "request_end_s": r.get("request_end_s"), "speech_end_s": r.get("speech_end_s"),
            "first_text": first_text[:120]})
    out[cfg] = recs
    ok = [x for x in recs if x["p_first"] is not None]
    y = np.array([x["label"] for x in ok]); p1 = np.array([x["p_first"] for x in ok]); pm = np.array([x["p_max"] for x in ok])
    early = np.array([x["first_check_s"] < x["request_end_s"] - 0.3 for x in ok])
    print(f"== {cfg}: {len(recs)} items, {len(ok)} with a probe check, deleg {y.sum()}/{len(y)}")
    print(f"  AUC first-check {roc_auc_score(y, p1):.3f}  max {roc_auc_score(y, pm):.3f}")
    print(f"  first check before request end (-0.3s): {early.sum()}/{len(ok)}")
    for nm, m in (("early", early), ("after end", ~early)):
        if len(set(y[m])) == 2:
            print(f"   {nm}: n={m.sum()} deleg={y[m].sum()} AUC={roc_auc_score(y[m], p1[m]):.3f} mean p deleg={p1[m&y].mean():.2f} other={p1[m&~y].mean() if (m&~y).any() else float('nan'):.2f}")
        else:
            print(f"   {nm}: n={m.sum()} deleg={y[m].sum()} mean p={p1[m].mean() if m.any() else float('nan'):.2f}")
    for d in sorted({x["domain"] for x in ok}):
        m = np.array([x["domain"] == d for x in ok])
        print(f"   {d:22s} n={m.sum():3d} deleg={y[m].sum():3d} mean p | deleg {p1[m&y].mean() if (m&y).any() else float('nan'):.2f} | other {p1[m&~y].mean() if (m&~y).any() else float('nan'):.2f}")
    for d in sorted({x["difficulty"] for x in ok}):
        m = np.array([x["difficulty"] == d for x in ok])
        print(f"   diff {d:10s} n={m.sum():3d} deleg={y[m].sum():3d} mean p deleg {p1[m&y].mean() if (m&y).any() else float('nan'):.2f}")
    print(f"  no probe check: {[x['id'] for x in recs if x['p_first'] is None]}")
json.dump(out, open(sys.argv[1], "w"), indent=1)
