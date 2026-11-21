"""Delegation probe: can the frontend's state tell, before it writes any tool call, that its reply will hand off?

Data from probe_collect.py (dev items train, test items evaluate). Label: the frontend's own decision on the item
(duplex_test.judge pred): delegate = handoff or split (it calls spawn_thinking), own = call (only its own tools),
talk = ask or chat; malformed / invalid / silent are left out. Features at unit reply_unit + offset (offset 0: the
state its first reply token is decoded from; -1, -2: earlier units, still listening), one family at a time:
  hidden L     last-position hidden state at layer L
  rows L       the unit's audio KV rows at layer L, mean-pooled, keys and values (the mapper is affine per row, so a
               linear probe on pooled sender rows equals one on pooled mapped rows up to the map's rank)
Logistic regression (standardized, C picked by 5-fold CV on dev). Reports delegate vs not (accuracy, precision,
recall, AUC) and the 3-way accuracy, with majority and "fire on every reply" baselines, and how far the name
"spawn_thinking" comes after the reply starts (tokens and units).
"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GridSearchCV
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

GROUP = {"handoff": "delegate", "split": "delegate", "call": "own", "ask": "talk", "chat": "talk"}
HID_LAYERS = [9, 18, 27, 36]
ROW_LAYERS = [0, 12, 24, 35]


def load(dirs):
    items = []
    for d in dirs:
        for l in (d / "meta.jsonl").read_text(encoding="utf-8").splitlines():
            m = json.loads(l)
            if m["pred"] in GROUP and m["reply_unit"] is not None:
                m["feat"] = d / f"{m['id']}.pt"
                items.append(m)
    return items


_CACHE = {}


def feats(items, offset, family, idx):
    X, keep = [], []
    for m in items:
        u = m["reply_unit"] + offset
        if u < 0:
            continue
        d = _CACHE.get(m["feat"]) or _CACHE.setdefault(m["feat"], torch.load(m["feat"]))
        if family == "hidden":
            x = d["hidden"][u, idx]
        else:
            x = d["rows"][u, idx].flatten()
        X.append(x.float().numpy())
        keep.append(m)
    return np.stack(X), keep


def name_lag(m, tok):
    """Tokens from the reply's first unit to the end of the name spawn_thinking, and units."""
    text = "".join(u["raw"] for u in m["units"][m["reply_unit"]:])
    i = text.find('"spawn_thinking"')
    if i < 0:
        return None
    upto = text[:i + len('"spawn_thinking"')]
    n_tok = len(tok.encode(upto, add_special_tokens=False))
    acc, n_units = 0, 0
    for u in m["units"][m["reply_unit"]:]:
        acc += len(u["raw"])
        if acc >= i:
            break
        n_units += 1
    return n_tok, n_units


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dirs", type=Path, nargs="+")
    ap.add_argument("--tokenizer", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    items = load(args.dirs)
    train = [m for m in items if m["split"] == "dev"]
    test = [m for m in items if m["split"] == "test"]
    print("items: dev", len(train), "test", len(test))
    for name, part in (("dev", train), ("test", test)):
        c = {}
        for m in part:
            c[GROUP[m["pred"]]] = c.get(GROUP[m["pred"]], 0) + 1
        print(name, c)

    rows = []
    fams = [("hidden", i, f"hidden L{l}") for i, l in enumerate(HID_LAYERS)] + \
           [("rows", i, f"rows L{l}") for i, l in enumerate(ROW_LAYERS)]
    for offset in (0, -1, -2):
        for family, idx, label in fams:
            Xtr, ktr = feats(train, offset, family, idx)
            Xte, kte = feats(test, offset, family, idx)
            ytr = np.array([GROUP[m["pred"]] for m in ktr])
            yte = np.array([GROUP[m["pred"]] for m in kte])
            clf = GridSearchCV(make_pipeline(StandardScaler(), LogisticRegression(max_iter=3000)),
                               {"logisticregression__C": [0.001, 0.01, 0.1, 1.0]}, cv=5, n_jobs=8)
            clf.fit(Xtr, ytr)
            pred = clf.predict(Xte)
            proba = clf.predict_proba(Xte)[:, list(clf.classes_).index("delegate")]
            isd, pd_ = yte == "delegate", pred == "delegate"
            r = {"offset": offset, "features": label, "n_test": len(yte),
                 "acc3": round(float((pred == yte).mean()), 3),
                 "deleg_acc": round(float((isd == pd_).mean()), 3),
                 "deleg_precision": round(float(isd[pd_].mean()), 3) if pd_.any() else None,
                 "deleg_recall": round(float(pd_[isd].mean()), 3),
                 "deleg_auc": round(float(roc_auc_score(isd, proba)), 3), "C": clf.best_params_["logisticregression__C"]}
            rows.append(r)
            print(r, flush=True)
    yte_all = np.array([GROUP[m["pred"]] for m in test])
    base = {"majority_acc3": round(float(max((yte_all == c).mean() for c in set(yte_all))), 3),
            "fire_every_reply_precision": round(float((yte_all == "delegate").mean()), 3)}
    print(base)

    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(args.tokenizer, trust_remote_code=True)
    lags = [name_lag(m, tok) for m in test if GROUP[m["pred"]] == "delegate"]
    lags = [x for x in lags if x]
    lag = {"n": len(lags), "tokens_median": float(np.median([a for a, _ in lags])),
           "units_median": float(np.median([b for _, b in lags])),
           "tokens_p90": float(np.percentile([a for a, _ in lags], 90))}
    print("reply start to the name spawn_thinking:", lag)
    args.out.write_text(json.dumps({"rows": rows, "baseline": base, "name_lag": lag}, indent=1))


if __name__ == "__main__":
    main()
