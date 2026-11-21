"""Return-path timing from FD-Bench live records: per handoff, the backend's last (reply) turn, the wait for the next
1 s unit boundary, and when the frontend first speaks after the result. Usage: python return_split.py key=dir ..."""
import json, sys, glob
import numpy as np
from transformers import AutoTokenizer

B = "/local/data/xy2764/fdb-latent/"
tok = AutoTokenizer.from_pretrained("/local/data/shared/huggingface_cache/hub/models--Qwen--Qwen3-14B/snapshots/40c069824f4251a91eefaf281ebe4c544efd3e18")
q = lambda xs: f"{np.median(xs):.3f} [{np.percentile(xs,25):.3f}, {np.percentile(xs,75):.3f}]" if len(xs) else "-"
for a in sys.argv[1:]:
    k, d = a.split("=")
    R = [json.loads(l) for f in glob.glob(B + d + "/*.jsonl") for l in open(f)]
    rep, rep_first, rep_tok, rep_prompt, call_turn, wait, speak, json_tok, sum_tok, nturns = ([] for _ in range(10))
    for r in R:
        for h in r["handoffs"][:1]:
            if h.get("delivered_s") is None or h.get("done_s") is None or not h["turns"]:
                continue
            last, st = h["turns"][-1], h["steps"][-1]
            if "<tool_call>" in last["raw"]:
                continue
            nturns.append(len(h["turns"]))
            rep.append(last["latency_s"]); rep_first.append(st.get("first_token_s", np.nan))
            rep_tok.append(len(tok.encode(last["raw"]))); rep_prompt.append(st.get("prompt_tokens", np.nan))
            wait.append(h["delivered_s"] - h["done_s"])
            if r.get("answer_after_result_t") is not None:
                speak.append(r["answer_after_result_t"] - h["delivered_t"])
            res = [c["result"] for c in r["calls"] if c.get("by") == "backend"]
            if res:
                json_tok.append(len(tok.encode(json.dumps(res[-1], ensure_ascii=False))))
            sum_tok.append(len(tok.encode(h["summary"] or "")))
    print(f"== {k}: {len(rep)} handoffs with a reply turn (of {len(R)} items); turns per handoff {q(nturns)}")
    print(f"  backend reply turn s      {q(rep)}   first token s {q(rep_first)}")
    print(f"  reply tokens              {q(rep_tok)}   prompt tokens {q(rep_prompt)}")
    print(f"  reply s per token         {q([a/b for a,b in zip(rep,rep_tok) if b])}")
    print(f"  done -> delivered wait s  {q(wait)}")
    print(f"  delivered -> first speech units {q(speak)}  (n {len(speak)}; 0 = same unit)")
    print(f"  last tool result JSON tokens {q(json_tok)}   summary tokens {q(sum_tok)}")
