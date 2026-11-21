"""Time from request end to the first tool call, split into: back end start, start -> first call, and the first
backend turn's first-token time, duration and prompt length. FD-Bench routes paired on the items all handed off."""
import json
import numpy as np
B = "/local/data/xy2764/fdb-latent/"
runs = {"codes(name)": "results-vllm-name-deleg-codes/latent-rows.jsonl", "matt(name)": "results-vllm-name-deleg/latent-rows.jsonl",
        "stream(name)": "results-vllm-asrstream-name-deleg/latent-asr.jsonl", "whisper(name)": "results-vllm-asr-name-deleg/latent-asr.jsonl",
        "stream(probe)": "results-vllm-asrstream-probe2-deleg/latent-asr.jsonl", "matt(probe)": "results-vllm-probe2-deleg/latent-rows.jsonl"}
R = {k: {json.loads(l)["id"]: json.loads(l) for l in open(B + p)} for k, p in runs.items()}
ok = lambda r: r.get("handoffs") and r.get("request_end_s") is not None and r["handoffs"][0].get("first_call_s") is not None
common = [i for i in R["codes(name)"] if all(i in R[k] and ok(R[k][i]) for k in R)]
print("paired", len(common))
md = lambda xs: "%.3f" % np.nanmedian(xs)
print("%-14s %7s %10s %9s %8s %10s %6s %10s" % ("route", "start", "call-start", "first_tok", "turn1_s", "prompt_tok", "asr_s", "first_call"))
for k in R:
    h = [R[k][i]["handoffs"][0] for i in common]; e = [R[k][i]["request_end_s"] for i in common]
    st = [x["steps"][0] for x in h]
    print("%-14s %7s %10s %9s %8s %10s %6s %10s" % (k, md([x["start_s"] - q for x, q in zip(h, e)]),
          md([x["first_call_s"] - x["start_s"] for x in h]), md([s.get("first_token_s", np.nan) for s in st]),
          md([s.get("seconds", np.nan) for s in st]), md([s.get("prompt_tokens", np.nan) for s in st]),
          md([s.get("asr_s", np.nan) or np.nan for s in st]), md([x["first_call_s"] - q for x, q in zip(h, e)])))
