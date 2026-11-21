import json, re, numpy as np, sys
sys.argv = ["x"]
SC = re.compile(r"\b(wait|never mind|actually|instead|on second thought|no,|scratch that)\b", re.I)
d = json.load(open("fdb_probe_errors.json"))
for cfg in ("deleg", "split"):
    for lab in (True, False):
        g = [x for x in d[cfg] if x["label"] == lab]
        a = [x["p_first"] for x in g if SC.search(x["user"])]; b = [x["p_first"] for x in g if not SC.search(x["user"])]
        print(f"FDB {cfg} label={'deleg' if lab else 'other'}: self-correction n={len(a)} mean p={np.mean(a) if a else float('nan'):.2f} | none n={len(b)} mean p={np.mean(b) if b else float('nan'):.2f}")
print("FDB share with self-correction:", round(np.mean([bool(SC.search(x["user"])) for x in d["deleg"]]), 2))
