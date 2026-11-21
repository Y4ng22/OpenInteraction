"""Table M columns for one route on the items every listed route handed off: medians of back-end start, first call
and delivery after request end."""
import json, sys
import numpy as np
B = "/local/data/xy2764/fdb-latent/"
R = {k: {json.loads(l)["id"]: json.loads(l) for l in open(B + p)} for k, p in (a.split("=") for a in sys.argv[1:])}
ok = lambda r: bool(r.get("handoffs")) and r.get("request_end_s") is not None
first = next(iter(R))
common = [i for i in R[first] if all(i in R[k] and ok(R[k][i]) for k in R)]
print("paired", len(common))
for k in R:
    h = [(R[k][i]["handoffs"][0], R[k][i]["request_end_s"]) for i in common]
    f = lambda key: np.nanmedian([np.nan if x.get(key) is None else x[key] - e for x, e in h])
    print("%-8s start %.2f  first_call %.2f  delivered %.2f" % (k, f("start_s"), f("first_call_s"), f("delivered_s")))
