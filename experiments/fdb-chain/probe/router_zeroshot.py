"""Intent router, zero-shot upper bound: a separate model reads the user's request (and earlier turns) and the frontend's
own tool list, once, and decides: the frontend handles it itself (its tools, a direct answer, or a question back) or
it is delegated to the backend. It never reads the frontend's state. Here the router is Qwen3-14B (our vLLM on 8200),
two-way question asked with the options in both orders; P(delegate) is the mean over orders of the renormalised
first-token probability.

Gold labels:
  DelegationSet test, three tool lists (as probe_v2): orig: handoff, split -> delegate; none: call, handoff, split ->
  delegate; flip: call -> delegate (its tools taken away), handoff and split -> self (the backend's tools given).
  FD-Bench v3: delegate iff an expected tool is not the frontend's; frontend lists split2 (5 tools) and split (the
  original fast tools). Request text: the benchmark's transcript, and the Whisper transcript of the ASR-route run.
Compared with the frontend's own decision on the same items (DelegationSet: probe feature meta; FD-Bench: live runs).

    python router_zeroshot.py --out router_zeroshot.json
"""
import argparse
import json
import math
import sys
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score

B = Path("/local/data/xy2764")
DT = B / "delegation-train"
DUP = DT / "duplex"
V = B / "data/Full-Duplex-Bench/v3/fdb_v3_data_released"
URL = "http://127.0.0.1:8200/v1/chat/completions"
GOLD = {"orig": {"handoff", "split"}, "none": {"call", "handoff", "split"}, "flip": {"call"}}
FRONT_DEL = {"handoff", "split"}
SYSTEM = ("You route requests for a real-time voice assistant. The assistant can use only the tools listed for it. "
          "It handles a request itself when its own tools cover everything needed, when no tool or outside information "
          "is needed, or when it must first ask the user for a missing detail. Otherwise the request goes to a slower "
          "backend agent that has many more tools and can do long work in the background.")
QUESTION = ("Who should handle the user's latest request?\n1. {a}\n2. {b}\nAnswer with 1 or 2 only.")
OPT = {"self": "The assistant itself", "delegate": "The backend agent"}


def tool_lines(tools):
    return "\n".join(f"- {t['name']}: {t['description'][:200]}" for t in tools) if tools else "(none)"


def prompt(tools, turns, order):
    conv = "\n".join(f"{'User' if r == 'user' else 'Assistant'}: {t}" for r, t in turns)
    q = QUESTION.format(a=OPT[order[0]], b=OPT[order[1]])
    return [{"role": "system", "content": SYSTEM},
            {"role": "user", "content": f"The assistant's own tools:\n{tool_lines(tools)}\n\nConversation:\n{conv}\n\n{q}"}]


def ask(messages):
    body = {"model": "qwen3-14b", "messages": messages, "max_tokens": 1, "temperature": 0, "logprobs": True,
            "top_logprobs": 20, "chat_template_kwargs": {"enable_thinking": False}}
    req = urllib.request.Request(URL, json.dumps(body).encode(), {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=300) as r:
        top = json.loads(r.read())["choices"][0]["logprobs"]["content"][0]["top_logprobs"]
    lp = {t["token"].strip(): t["logprob"] for t in top}
    return lp.get("1", -50.0), lp.get("2", -50.0)


def p_delegate(tools, turns):
    ps = []
    for order in (("self", "delegate"), ("delegate", "self")):
        l1, l2 = ask(prompt(tools, turns, order))
        p1 = 1 / (1 + math.exp(l2 - l1))
        ps.append(p1 if order[0] == "delegate" else 1 - p1)
    return float(np.mean(ps))


def delegationset():
    tools = {t["id"]: t for t in map(json.loads, (DT / "data/tools_split.jsonl").read_text().splitlines())}
    X = {x["id"]: x for x in map(json.loads, (DT / "check/fixround4/merged/delegation_v4.jsonl").read_text().splitlines())}
    front = {}
    for cfg, dirs in {"orig": [DUP / "feat_0", DUP / "feat_1"], "none": sorted(DUP.glob("feat-none_*")),
                      "flip": sorted(DUP.glob("feat-flip_*"))}.items():
        for d in dirs:
            if d.is_dir():
                for l in (d / "meta.jsonl").read_text().splitlines():
                    m = json.loads(l)
                    if m["split"] == "test":
                        front[(cfg, m["id"])] = m["pred"]
    jobs = []
    for (cfg, i), pred in front.items():
        x = X[i]
        if cfg == "orig":
            ft = x["frontend_tools"]
        elif cfg == "none":
            ft = []
        elif x["target"] == "call":
            used = {c["name"] for e in x["events"] if e["role"] == "assistant" for c in (e.get("calls") or [])}
            ft = [t for t in x["frontend_tools"] if tools.get(t, {}).get("name") not in used]
        else:
            ft = x["frontend_tools"] + [t for t in x["backend_tools"] if t not in x["frontend_tools"]]
        turns = []
        for e in x["events"]:
            if e["role"] == "user":
                turns.append(("user", e["text"]))
            elif e.get("context"):
                turns.append(("assistant", e.get("say", "")))
            else:
                break
        jobs.append({"set": "delegationset", "cfg": cfg, "id": i, "tools": [tools[t] for t in ft if t in tools],
                     "turns": turns, "gold": x["target"] in GOLD[cfg], "front": pred in FRONT_DEL, "front_pred": pred})
    return jobs


def fdbench():
    sys.path.insert(0, str(B / "fdb-latent/code/fdb-chain"))
    sys.argv = sys.argv[:1]
    from fdb_tools import FDB_TOOLS
    from run_chain import SHORT_TOOL_NAMES
    allt = {t["function"]["name"]: t["function"] for t in FDB_TOOLS}
    lists = {"split2": {"add_to_cart", "modify_autopay", "search_apartments", "search_flights", "search_products"},
             "split": set(SHORT_TOOL_NAMES)}
    runs = {"split2": B / "fdb-latent/results-vllm-probe-split2/latent-rows.jsonl",
            "split": B / "fdb-latent/results-vllm-probe-split/latent-rows.jsonl"}
    asr = {}
    for l in (B / "fdb-latent/results-vllm-asr-name-deleg/latent-asr.jsonl").read_text().splitlines():
        r = json.loads(l)
        t = next((s.get("asr_text") for s in r.get("backend_steps", []) if s.get("asr_text")), None)
        if t:
            asr[r["id"]] = t
    jobs = []
    for cfg, own in lists.items():
        fr = {}
        for l in runs[cfg].read_text().splitlines():
            r = json.loads(l)
            fr[r["id"]] = "spawn_thinking" in [c["name"] for c in r.get("frontend_calls", [])]
        for d in sorted(p for p in V.iterdir() if (p / "metadata.json").exists()):
            m = json.loads((d / "metadata.json").read_text())
            exp = {u["function"] for u in m["expected_tool_calls"]}
            hist = []
            for t in m["dialogue"][:-1]:
                hist += [("user", t["user"]), ("assistant", t.get("ai", ""))]
            for src in ("transcript", "whisper"):
                last = m["dialogue"][-1]["user"] if src == "transcript" else asr.get(d.name)
                if last is None:
                    continue
                jobs.append({"set": "fdbench", "cfg": f"{cfg}/{src}", "id": d.name,
                             "tools": [allt[n] for n in sorted(own)], "turns": hist + [("user", last)],
                             "gold": bool(exp - own), "front": fr.get(d.name)})
    return jobs


def summarize(jobs):
    out = {}
    for key in sorted({(j["set"], j["cfg"]) for j in jobs}):
        J = [j for j in jobs if (j["set"], j["cfg"]) == key]
        y = np.array([j["gold"] for j in J]); p = np.array([j["p"] for j in J])
        f = p >= 0.5
        fr = np.array([j["front"] for j in J if j["front"] is not None])
        yfr = np.array([j["gold"] for j in J if j["front"] is not None])
        out["/".join(key)] = {
            "n": len(J), "gold_delegate": int(y.sum()),
            "router_auc": round(float(roc_auc_score(y, p)), 4) if 0 < y.sum() < len(y) else None,
            "router_acc@0.5": f"{int((f == y).sum())}/{len(y)}",
            "router_recall@0.5": f"{int((f & y).sum())}/{int(y.sum())}",
            "router_false@0.5": f"{int((f & ~y).sum())}/{int((~y).sum())}",
            "frontend_acc": f"{int((fr == yfr).sum())}/{len(fr)}",
            "frontend_recall": f"{int((fr & yfr).sum())}/{int(yfr.sum())}",
            "frontend_false": f"{int((fr & ~yfr).sum())}/{int((~yfr).sum())}"}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--limit", type=int)
    args = ap.parse_args()
    jobs = delegationset() + fdbench()
    if args.limit:
        jobs = jobs[:args.limit] + [j for j in jobs if j["set"] == "fdbench"][:args.limit]
    with ThreadPoolExecutor(args.workers) as ex:
        for j, p in zip(jobs, ex.map(lambda j: p_delegate(j["tools"], j["turns"]), jobs)):
            j["p"] = p
    res = summarize(jobs)
    args.out.write_text(json.dumps({"summary": res, "items": [{k: v for k, v in j.items() if k != "tools"} for j in jobs]}))
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
