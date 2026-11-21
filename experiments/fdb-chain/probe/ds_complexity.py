"""In DelegationSet: does the probe's P(delegate) depend on how simple the handed-off task is, and does training ever
show the frontend with no tools of its own (FD-Bench delegate-only setup)?"""
import json, collections, sys
import numpy as np, torch
from pathlib import Path
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
GROUP = {"handoff": "delegate", "split": "delegate", "call": "own", "ask": "talk", "chat": "talk"}
DUP = Path("/local/data/xy2764/delegation-train/duplex")
X = {x["id"]: x for x in map(json.loads, open("/local/data/xy2764/delegation-train/check/fixround4/merged/delegation_v4.jsonl"))}
def nfront(x): return len(x["frontend_tools"])
def nback(x): return sum(len(e.get("calls", [])) for e in x["events"] if e["role"] == "assistant")
print("frontend tool count by target (all splits):")
c = collections.Counter((x["target"], min(nfront(x), 3)) for x in X.values())
for t in ["handoff", "split", "call", "ask", "chat"]:
    print(f"  {t:8s}", {k: c[(t, k)] for k in range(4)})
print("handoff: backend call count:", collections.Counter(min(nback(x), 4) for x in X.values() if x["target"] == "handoff"))
def load(split):
    out = []
    for d in (DUP / "feat_0", DUP / "feat_1"):
        for l in open(d / "meta.jsonl"):
            m = json.loads(l)
            if m["split"] == split and m["pred"] in GROUP and m["reply_unit"] is not None:
                h = torch.load(d / f"{m['id']}.pt")["hidden"][m["reply_unit"], 2].float().numpy()
                out.append((m, h))
    return out
dev, test = load("dev"), load("test")
pr = make_pipeline(StandardScaler(), LogisticRegression(C=0.01, max_iter=3000)).fit(
    np.stack([h for _, h in dev]), [GROUP[m["pred"]] == "delegate" for m, _ in dev])
p = pr.predict_proba(np.stack([h for _, h in test]))[:, 1]
rows = [(m, X[m["id"]], pi) for (m, _), pi in zip(test, p)]
print("\ntest, frontend handed off (pred=handoff): mean p by backend calls")
for k in (0, 1, 2, 3, 4):
    s = [pi for m, x, pi in rows if m["pred"] == "handoff" and min(nback(x), 4) == k]
    if s: print(f"  {k}+ calls" if k == 4 else f"  {k} calls", len(s), round(float(np.mean(s)), 2), "share p<0.5:", round(float(np.mean(np.array(s) < .5)), 2))
print("test, pred=handoff by frontend tool count:")
for k in range(4):
    s = [pi for m, x, pi in rows if m["pred"] == "handoff" and min(nfront(x), 3) == k]
    if s: print(f"  {k} tools", len(s), round(float(np.mean(s)), 2))
print("test, mean p by pred:", {g: round(float(np.mean([pi for m, x, pi in rows if m["pred"] == g])), 2) for g in GROUP})
for st in ("plain","filler","self_correction"):
    s=[pi for m,x,pi in rows if m["pred"]=="handoff" and x.get("speech")==st]
    print("DS test handoff speech",st,len(s),round(float(np.mean(s)),2) if s else None)
