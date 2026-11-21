"""Latency of the handoff routes on FD-Bench v3, same live loop (delegate-only frontend, Matthew's settings), paired over
the items where every route handed off. Times in seconds from the end of the user's request (request_end_s):
  start      the backend job starts (the trigger)
  first_call the backend's first tool call is out (as fdb_latent_vllm records it: first_call_s)
  delivered  the backend's answer reaches the frontend (the unit it is fed in)
Routes: asr (token + Whisper transcript), rows (latent, started at the name), rows-probe (latent, started by the probe),
text (the frontend's objective, started when the call closes)."""
import json, sys
from pathlib import Path
import numpy as np
B = Path("/local/data/xy2764/fdb-latent")
RUNS = {"asr (token+ASR, name)": B / "results-vllm-asr-name-deleg/latent-asr.jsonl",
        "latent rows (name)": B / "results-vllm-name-deleg/latent-rows.jsonl",
        "latent rows (probe)": B / "results-vllm-probe-deleg/latent-rows.jsonl",
        "text objective (close)": B / "results-vllm-close-deleg/latent-text.jsonl"}
data = {}
for name, p in RUNS.items():
    if not p.exists():
        print("missing", p); continue
    d = {}
    for l in p.read_text().splitlines():
        r = json.loads(l)
        h = r.get("handoffs") or []
        if not h or r.get("request_end_s") is None:
            continue
        h = h[0]
        end = r["request_end_s"]
        rel = lambda v: None if v is None else v - end
        asr = [s.get("asr_s") for s in r.get("backend_steps", []) if s.get("asr_s") is not None]
        d[r["id"]] = {"start": rel(h.get("start_s")), "first_call": rel(h.get("first_call_s")),
                      "delivered": rel(h.get("delivered_s")), "asr_s": asr[0] if asr else None,
                      "first_token": next((s.get("first_token_s") for s in h.get("steps", []) if s.get("first_token_s") is not None), None)}
    data[name] = d
common = sorted(set.intersection(*[set(d) for d in data.values()]))
print("paired items (every route handed off):", len(common))
print(f"{'route':26s} {'start':>16s} {'first_call':>16s} {'delivered':>16s}   (median [IQR], s after request end)")
def fmt(v):
    v = np.array([x for x in v if x is not None])
    return f"{np.median(v):6.2f} [{np.percentile(v,25):.2f},{np.percentile(v,75):.2f}]" if len(v) else "     -"
for name, d in data.items():
    print(f"{name:26s} {fmt([d[i]['start'] for i in common]):>16s} {fmt([d[i]['first_call'] for i in common]):>16s} {fmt([d[i]['delivered'] for i in common]):>16s}")
a = data.get("asr (token+ASR, name)")
if a:
    print("ASR time inside the asr route: median", round(float(np.median([a[i]["asr_s"] for i in common if a[i]["asr_s"]])), 3), "s")
    r = data["latent rows (name)"]
    dfc = np.array([a[i]["first_call"] - r[i]["first_call"] for i in common if a[i]["first_call"] is not None and r[i]["first_call"] is not None])
    ddl = np.array([a[i]["delivered"] - r[i]["delivered"] for i in common if a[i]["delivered"] is not None and r[i]["delivered"] is not None])
    rng = np.random.default_rng(0)
    for nm, x in (("first_call", dfc), ("delivered", ddl)):
        bs = [np.median(rng.choice(x, len(x))) for _ in range(2000)]
        print(f"asr minus latent rows (name), {nm}: median {np.median(x):.2f} s, 95% CI {np.percentile(bs,[2.5,97.5]).round(2).tolist()}, n={len(x)}, latent faster on {np.mean(x>0):.2f}")
