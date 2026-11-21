"""Delegation probe v2: trained on the frontend's states under deploy-style tool lists, checked at every unit of the
reply until a tool call opens. FD-Bench is never read here.

Data (DelegationSet, original Kokoro audio, the post-trained frontend ft_short): per item and tool list
  orig  the item's own tools (duplex/feat_0, feat_1)
  none  no tools of its own, spawn_thinking only (feat-none_*)
  flip  call items lose the tools their calls use; handoff and split items also get the backend's tools (feat-flip_*)
Label: the frontend's own decision under that list, delegate (handoff, split) vs not (call, ask, chat); malformed,
invalid and silent replies are left out.
Check positions: the prefill state of the reply's first unit, and of each following unit up to K in all, while no earlier
unit has opened a tool call (the state then holds none of the call's text). Each position is a training row with its
item's label; an item's score is the max over its positions.

Selection, on dev only (5 folds grouped by item id, so one audio clip's configs stay in one fold):
  layer in {18, 27, 36}, C in {0.003, 0.01, 0.03}, K in {1, 2, 3, 4}, training configs {orig} or {orig, none, flip}.
  Criterion: recall at an item-level false-fire rate <= 5% (threshold from the out-of-fold scores, all configs
  pooled); ties broken by AUC.
Report: the chosen setting fitted on all of dev, its dev threshold, on test (per config and pooled).
Final pickle: the chosen setting refitted on dev + test; threshold from out-of-fold scores over dev + test (grouped),
false fires <= 5%. Written as probe_fit.py's format plus "checks": K.

    python probe_v2.py --out probe_v2.pkl --report probe_v2.json
"""
import argparse
import itertools
import json
import pickle
from pathlib import Path

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

GROUP = {"handoff": "delegate", "split": "delegate", "call": "own", "ask": "talk", "chat": "talk"}
HID_LAYERS = [9, 18, 27, 36]
DUP = Path("/local/data/xy2764/delegation-train/duplex")
CFG_DIRS = {"orig": [DUP / "feat_0", DUP / "feat_1"], "none": sorted(DUP.glob("feat-none_*")),
            "flip": sorted(DUP.glob("feat-flip_*"))}
BUDGET = 0.05
MAXK = 4


def load():
    items = []
    for cfg, dirs in CFG_DIRS.items():
        for d in dirs:
            if not d.is_dir():
                continue
            for l in (d / "meta.jsonl").read_text().splitlines():
                m = json.loads(l)
                if m["pred"] not in GROUP or m["reply_unit"] is None:
                    continue
                h = torch.load(d / f"{m['id']}.pt")["hidden"].float().numpy()  # [units, 4, 4096]
                opened = next((i for i, u in enumerate(m["units"]) if "<tool_call>" in u["raw"]), None)
                r = m["reply_unit"]
                last = min(r + MAXK - 1, len(h) - 1, opened if opened is not None else 10 ** 9)
                items.append({"id": m["id"], "split": m["split"], "cfg": cfg, "y": GROUP[m["pred"]] == "delegate",
                              "h": h[r:max(r, last) + 1].astype(np.float32)})
    return items


def rows(items, li, K):
    X, y = [], []
    for x in items:
        for k in range(min(K, len(x["h"]))):
            X.append(x["h"][k, li]); y.append(x["y"])
    return np.stack(X), np.array(y)


def fit(items, li, K, C):
    X, y = rows(items, li, K)
    return make_pipeline(StandardScaler(), LogisticRegression(C=C, max_iter=3000)).fit(X, y)


def score(model, items, li, K):
    return np.array([model.predict_proba(x["h"][:K, li])[:, 1].max() for x in items])


def threshold(s, y):
    neg = np.sort(s[~y])
    return float(neg[int(np.ceil((1 - BUDGET) * len(neg))) - 1] + 1e-6)


def oof(items, li, K, C, train_cfgs):
    """Out-of-fold item scores; folds by item id; each fold trains on train_cfgs only, scores every config."""
    ids = np.array([x["id"] for x in items])
    s = np.zeros(len(items))
    for tr, te in GroupKFold(5).split(items, groups=ids):
        m = fit([items[i] for i in tr if items[i]["cfg"] in train_cfgs], li, K, C)
        s[te] = score(m, [items[i] for i in te], li, K)
    return s


def at(s, y, t):
    f = s >= t
    return {"recall": f"{int((f & y).sum())}/{int(y.sum())}", "false_fires": f"{int((f & ~y).sum())}/{int((~y).sum())}",
            "auc": round(float(roc_auc_score(y, s)), 4) if 0 < y.sum() < len(y) else None}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--report", type=Path, required=True)
    ap.add_argument("--quick", action="store_true", help="smoke test: one setting per axis")
    args = ap.parse_args()
    items = load()
    dev = [x for x in items if x["split"] == "dev"]
    test = [x for x in items if x["split"] == "test"]
    yd = np.array([x["y"] for x in dev])
    rep = {"n": {s: {c: sum(1 for x in items if x["split"] == s and x["cfg"] == c) for c in CFG_DIRS} for s in ("dev", "test")},
           "grid": []}
    best = None
    grid = ([27], [0.01], [1, 3], ["orig", "all"]) if args.quick else ([18, 27, 36], [0.003, 0.01, 0.03], [1, 2, 3, 4], ["orig", "all"])
    for L, C, K, tc in itertools.product(*grid):
        li = HID_LAYERS.index(L)
        cfgs = {"orig"} if tc == "orig" else set(CFG_DIRS)
        s = oof(dev, li, K, C, cfgs)
        t = threshold(s, yd)
        f = s >= t
        rec, auc = float(f[yd].mean()), float(roc_auc_score(yd, s))
        row = {"layer": L, "C": C, "K": K, "train": tc, "dev_oof_recall": round(rec, 4), "dev_oof_auc": round(auc, 4),
               "dev_oof_false_fire": round(float(f[~yd].mean()), 4)}
        rep["grid"].append(row)
        print(row, flush=True)
        if best is None or (rec, auc) > (best["dev_oof_recall"], best["dev_oof_auc"]):
            best = row
    rep["chosen"] = best
    li, K, C = HID_LAYERS.index(best["layer"]), best["K"], best["C"]
    cfgs = {"orig"} if best["train"] == "orig" else set(CFG_DIRS)
    # dev-fitted model, dev threshold (out-of-fold), reported on test
    t_dev = threshold(oof(dev, li, K, C, cfgs), yd)
    m_dev = fit([x for x in dev if x["cfg"] in cfgs], li, K, C)
    st = score(m_dev, test, li, K)
    yt = np.array([x["y"] for x in test])
    rep["test"] = {"threshold_from_dev": round(t_dev, 4), "pooled": at(st, yt, t_dev)}
    for c in CFG_DIRS:
        k = np.array([x["cfg"] == c for x in test])
        if k.any():
            rep["test"][c] = at(st[k], yt[k], t_dev)
    # the same comparison for the old setting (layer 27, C 0.01, K 1, orig only), as a reference on test
    m_old = fit([x for x in dev if x["cfg"] == "orig"], 2, 1, 0.01)
    t_old = threshold(oof(dev, 2, 1, 0.01, {"orig"}), yd)
    so = score(m_old, test, 2, 1)
    rep["test_old_setting"] = {"threshold_from_dev": round(t_old, 4), "pooled": at(so, yt, t_old)}
    for c in CFG_DIRS:
        k = np.array([x["cfg"] == c for x in test])
        if k.any():
            rep["test_old_setting"][c] = at(so[k], yt[k], t_old)
    # final: refit on dev + test, threshold from grouped out-of-fold scores over dev + test
    both = dev + test
    yb = np.array([x["y"] for x in both])
    t_fin = threshold(oof(both, li, K, C, cfgs), yb)
    m_fin = fit([x for x in both if x["cfg"] in cfgs], li, K, C)
    # binary model: classes [False, True] -> name them so fdb_latent_vllm finds "delegate"
    m_fin[-1].classes_ = np.array(["other", "delegate"])
    with open(args.out, "wb") as f:
        pickle.dump({"model": m_fin, "layer": best["layer"], "threshold": round(t_fin, 4), "checks": K,
                     "train_configs": sorted(cfgs), "C": C}, f)
    rep["final"] = {"layer": best["layer"], "C": C, "checks": K, "train_configs": sorted(cfgs), "threshold": round(t_fin, 4),
                    "n_items": len(both)}
    args.report.write_text(json.dumps(rep, indent=1))
    print(json.dumps({k: v for k, v in rep.items() if k != "grid"}, indent=1))


if __name__ == "__main__":
    main()
