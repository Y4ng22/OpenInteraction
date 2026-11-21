"""Fit the delegation probe used live by fdb_latent_vllm.py --live probe.

Features: hidden state at one hidden_states index, at the reply's first unit (offset 0), from probe_collect.py dirs.
Threshold: from 5-fold out-of-fold probabilities on all items (dev + test of the delegation set; FDB-v3 is the
live test, so nothing here is held out), the lowest threshold whose precision for "delegate" reaches --precision.
A false fire costs one wasted speculative backend run; a miss falls back to the name trigger.
Writes a pickle {"model", "layer", "threshold", "cv": {...}}.
"""
import argparse
import json
import pickle
from pathlib import Path

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

GROUP = {"handoff": "delegate", "split": "delegate", "call": "own", "ask": "talk", "chat": "talk"}
HID_LAYERS = [9, 18, 27, 36]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dirs", type=Path, nargs="+")
    ap.add_argument("--layer", type=int, default=36, help="hidden_states index, one of HID_LAYERS")
    ap.add_argument("--C", type=float, default=0.01)
    ap.add_argument("--precision", type=float, default=0.95)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    idx = HID_LAYERS.index(args.layer)
    X, y = [], []
    for d in args.dirs:
        for l in (d / "meta.jsonl").read_text(encoding="utf-8").splitlines():
            m = json.loads(l)
            if m["pred"] in GROUP and m["reply_unit"] is not None:
                X.append(torch.load(d / f"{m['id']}.pt")["hidden"][m["reply_unit"], idx].float().numpy())
                y.append(GROUP[m["pred"]])
    X, y = np.stack(X), np.array(y)
    model = make_pipeline(StandardScaler(), LogisticRegression(C=args.C, max_iter=3000))
    proba = cross_val_predict(model, X, y, cv=5, method="predict_proba")
    classes = sorted(set(y))
    p = proba[:, classes.index("delegate")]
    isd = y == "delegate"
    table = []
    for t in np.arange(0.30, 0.99, 0.05):
        fire = p >= t
        prec = float(isd[fire].mean()) if fire.any() else 1.0
        table.append({"t": round(float(t), 2), "precision": round(prec, 3), "recall": round(float(fire[isd].mean()), 3),
                      "false_fires_per_100_replies": round(100 * float((fire & ~isd).mean()), 1)})
    ok = [r for r in table if r["precision"] >= args.precision]
    thr = ok[0]["t"] if ok else 0.95
    for r in table:
        print(r)
    model.fit(X, y)
    cv = {"n": len(y), "delegate": int(isd.sum()), "threshold": thr, "at_threshold": next(r for r in table if r["t"] == thr)}
    print(cv)
    with open(args.out, "wb") as f:
        pickle.dump({"model": model, "layer": args.layer, "threshold": thr, "cv": cv}, f)


if __name__ == "__main__":
    main()
