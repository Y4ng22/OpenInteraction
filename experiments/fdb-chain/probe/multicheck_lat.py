"""DelegationSet only (FD-Bench untouched). Does checking the probe again at later units, before the frontend's own
spawn_thinking call is complete, raise recall at the same false-fire budget? Train on dev, threshold on dev
(item-level false-fire rate <= BUDGET), report on test."""
import json, re
import numpy as np, torch
from pathlib import Path
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score
GROUP = {"handoff": "delegate", "split": "delegate", "call": "own", "ask": "talk", "chat": "talk"}
DUP = Path("/local/data/xy2764/delegation-train/duplex")
LAYERS = [9, 18, 27, 36]
USE = [18, 27, 36]
BUDGET = 0.05
MAXK = 4
def load(split):
    out = []
    for d in (DUP / "feat_0", DUP / "feat_1"):
        for l in open(d / "meta.jsonl"):
            m = json.loads(l)
            if m["split"] != split or m["pred"] not in GROUP or m["reply_unit"] is None:
                continue
            h = torch.load(d / f"{m['id']}.pt")["hidden"].float().numpy()  # [units, 4, 4096]
            # last unit allowed: the one before the unit in which spawn_thinking's call closes (else MAXK)
            # a unit's check sees every token decoded in earlier units: allowed only while none of them opened a tool call
            opened = next((i for i, u in enumerate(m["units"]) if "<tool_call>" in u["raw"]), None)
            r = m["reply_unit"]
            last = min(r + MAXK - 1, len(h) - 1, opened if opened is not None else 10**9)
            name = next((i for i, u in enumerate(m["units"]) if "spawn_thinking" in "".join(v["raw"] for v in m["units"][:i + 1])), None)
            out.append({"y": GROUP[m["pred"]] == "delegate", "h": h, "r": r, "last": max(r, last), "name": name})
    return out
dev, test = load("dev"), load("test")
for li, L in enumerate(LAYERS):
  if L not in USE: continue
  for mode in ("first", "multi"):
    def rows(data, train):
        X, y = [], []
        for x in data:
            ks = [x["r"]] if mode == "first" else range(x["r"], x["last"] + 1)
            for k in ks:
                X.append(x["h"][k, li]); y.append(x["y"])
        return np.array(X), np.array(y)
    X, y = rows(dev, True)
    pr = make_pipeline(StandardScaler(), LogisticRegression(C=0.01, max_iter=3000)).fit(X, y)
    def item_scores(data):
        s = []
        for x in data:
            ks = [x["r"]] if mode == "first" else range(x["r"], x["last"] + 1)
            s.append(max(pr.predict_proba(x["h"][list(ks), li])[:, 1]))
        return np.array(s), np.array([x["y"] for x in data])
    # threshold from out-of-fold dev scores (5 folds over dev items), so it is not chosen on the probe's own training data
    from sklearn.model_selection import KFold
    sd, yd = np.zeros(len(dev)), np.array([x["y"] for x in dev])
    for tr, te in KFold(5, shuffle=True, random_state=0).split(dev):
        Xf, yf = rows([dev[i] for i in tr], True)
        pf = make_pipeline(StandardScaler(), LogisticRegression(C=0.01, max_iter=3000)).fit(Xf, yf)
        for i in te:
            x = dev[i]; ks = [x["r"]] if mode == "first" else list(range(x["r"], x["last"] + 1))
            sd[i] = max(pf.predict_proba(x["h"][ks, li])[:, 1])
    neg = np.sort(sd[~yd]); t = neg[int(np.ceil((1 - BUDGET) * len(neg))) - 1] + 1e-9
    st, yt = item_scores(test)
    # time saved against the name trigger (the handoff starts when spawn_thinking's name is written): units of 1 s
    sav = []
    for x, yv in zip(test, yt):
        if not yv or x["name"] is None: continue
        ks = [x["r"]] if mode == "first" else list(range(x["r"], x["last"] + 1))
        ps = pr.predict_proba(x["h"][ks, li])[:, 1]
        fire = next((k for k, p in zip(ks, ps) if p >= t), None)
        sav.append(max(0, x["name"] - fire) + 0.5 if fire is not None else 0.0)  # fire at unit start, name ~mid-unit
    sav = np.array(sav)
    print(f"   saved vs name trigger (s, delegated items): mean {sav.mean():.2f}  median {np.median(sav):.1f}  share saved>0 {np.mean(sav>0):.2f}")
    f = st >= t
    nchk = np.mean([1 if mode == "first" else x["last"] - x["r"] + 1 for x in test])
    print(f"L{L} {mode:5s} checks/item {nchk:.2f} test AUC {roc_auc_score(yt, st):.3f}  t={t:.3f}  recall {int((f&yt).sum())}/{int(yt.sum())}  false fires {int((f&~yt).sum())}/{int((~yt).sum())}")
