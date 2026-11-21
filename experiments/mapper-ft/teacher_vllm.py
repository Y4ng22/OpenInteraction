"""Teacher for continuing the kd-r32-ftd-s1 mapper on DelegationSet: Qwen3-14B acting on the correct text of the request.

Items: DelegationSet train (and dev, for validation) items of target call, handoff or split with a single user turn (no
earlier context), so the user turn is exactly the audio the rows come from, as in FD-Bench. Setup as the deployed
delegate-only route: the frontend holds no tool of its own, so the backend makes every call the item needs (its frontend
calls and its backend_calls).

Backend prompt: the --matt system prompt (TOOLS_PROMPT only, the FD-Bench backend layout) with the item's own tools
(frontend_tools + backend_tools) plus unrelated train-split tools up to 10-14 in all, shuffled (seeded by id). User turn:
the request text. Greedy, thinking off, Qwen3-14B on the running vLLM server, top-20 log-probs per response token.
Multi-step: after a step with tool calls, each call gets a simulated result (the same Qwen3-14B asked for a compact
plausible JSON result), appended as tool messages, and the backend continues; up to --max-steps steps. The step that
writes no call is kept only for its first --stop-tokens tokens (it carries the decision to stop).

An item is kept (ok) if every call parses and the set of called function names equals the set the item needs.

Writes <out>/<split>.jsonl: {id, split, target, ok, needed, called, steps: [{head, tail, tokens, top_ids, top_lp}]},
head/tail = the prompt text before and after the user's words (the rows go between them).

    python teacher_vllm.py --qwen <Qwen3-14B snapshot> --url http://localhost:8200 --out teacher/ --splits train dev
"""
import argparse
import json
import random
import re
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import requests
from transformers import AutoTokenizer

DT = Path("/local/data/xy2764/delegation-train")
SYSTEM_MATT = Path("/local/data/xy2764/fdb-latent/backend_system_matt.txt")
PLACEHOLDER = ""
CALL = re.compile(r"<tool_call>\s*(\{.*?\})\s*</tool_call>", re.S)


def needed_names(x):
    names = set()
    for e in x["events"]:
        if e["role"] == "assistant" and not e.get("context"):
            names |= {c["name"] for c in (e.get("calls") or [])}
            names |= {c["name"] for c in (e.get("backend_calls") or [])}
    return names


def fn(t):
    return {"type": "function", "function": {"name": t["name"], "description": t["description"][:400], "parameters": t["parameters"]}}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--qwen", required=True)
    ap.add_argument("--url", default="http://localhost:8200")
    ap.add_argument("--model", default="qwen3-14b")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--splits", nargs="+", default=["train", "dev"])
    ap.add_argument("--max-steps", type=int, default=4)
    ap.add_argument("--stop-tokens", type=int, default=8)
    ap.add_argument("--max-new", type=int, default=256)
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--limit", type=int)
    args = ap.parse_args()
    tok = AutoTokenizer.from_pretrained(args.qwen)
    tmpl = SYSTEM_MATT.read_text()
    a, b = tmpl.index("<tools>\n") + len("<tools>\n"), tmpl.index("\n</tools>")
    sys_head, sys_tail = tmpl[:a], tmpl[b:]
    tools = {t["id"]: t for t in map(json.loads, (DT / "data/tools_split.jsonl").read_text().splitlines())}
    train_pool = sorted(i for i, t in tools.items() if t["split"] == "train")
    X = [json.loads(l) for l in (DT / "check/fixround4/merged/delegation_v4.jsonl").read_text().splitlines()]
    X = [x for x in X if x["split"] in args.splits and x["target"] in ("call", "handoff", "split")
         and not any(e.get("context") for e in x["events"])]
    if args.limit:
        X = X[: args.limit]
    args.out.mkdir(parents=True, exist_ok=True)
    done = set()
    for s in args.splits:
        f = args.out / f"{s}.jsonl"
        if f.exists():
            done |= {json.loads(l)["id"] for l in f.read_text().splitlines()}
    X = [x for x in X if x["id"] not in done]
    print(f"{len(X)} items to do ({len(done)} done)", flush=True)
    stop_ids = {tok.convert_tokens_to_ids("<|im_end|>"), tok.eos_token_id}

    def complete(ids, max_new, logprobs=20):
        r = requests.post(f"{args.url}/v1/completions", json={
            "model": args.model, "prompt": ids, "max_tokens": max_new, "temperature": 0, "logprobs": logprobs,
            "return_tokens_as_token_ids": True, "skip_special_tokens": False, "include_stop_str_in_output": True}, timeout=600)
        r.raise_for_status()
        return r.json()["choices"][0]

    def simulate(call, tool):
        msgs = [{"role": "system", "content": "You simulate APIs."},
                {"role": "user", "content": f"Function: {call.get('name')}\nDescription: {(tool or {}).get('description', '')[:300]}\n"
                                            f"Arguments: {json.dumps(call.get('arguments', {}), ensure_ascii=False)}\n"
                                            "Reply with only a compact, plausible JSON object for a successful result "
                                            "(ids, names, prices, dates as needed). No explanation."}]
        ids = tok.apply_chat_template(msgs, tokenize=True, add_generation_prompt=True, enable_thinking=False)
        text = complete(ids, 160, logprobs=None)["text"]
        return text.replace("<|im_end|>", "").strip()

    def one(x):
        rng = random.Random(f"teacher-{x['id']}")
        own = list(dict.fromkeys(x["frontend_tools"] + x["backend_tools"]))
        own = [i for i in own if i in tools]
        extra = [i for i in rng.sample(train_pool, 40) if i not in own]
        listed = own + extra[: max(0, rng.randint(10, 14) - len(own))]
        rng.shuffle(listed)
        by_name = {tools[i]["name"]: tools[i] for i in listed}
        system = sys_head + "\n".join(json.dumps(fn(tools[i]), ensure_ascii=False) for i in listed) + sys_tail
        text = next(e["text"] for e in x["events"] if e["role"] == "user")
        msgs = [{"role": "system", "content": system}, {"role": "user", "content": PLACEHOLDER}]
        steps, called, parse_ok = [], [], True
        for k in range(args.max_steps):
            full = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
            head, tail = full.split(PLACEHOLDER)
            ids = tok.encode(head + text + tail, add_special_tokens=False)
            c = complete(ids, args.max_new)
            lp = c["logprobs"]
            toks = [int(t.split(":", 1)[1]) for t in lp["tokens"]]
            tops = [sorted(((int(t.split(":", 1)[1]), v) for t, v in d.items()), key=lambda z: -z[1])[:20] for d in lp["top_logprobs"]]
            resp = tok.decode(toks)
            calls = []
            for m in CALL.finditer(resp):
                try:
                    calls.append(json.loads(m.group(1)))
                except json.JSONDecodeError:
                    parse_ok = False
            n_keep = len(toks) if calls else min(len(toks), args.stop_tokens)
            steps.append({"head": head, "tail": tail, "tokens": toks[:n_keep],
                          "top_ids": [[i for i, _ in t] for t in tops[:n_keep]],
                          "top_lp": [[round(v, 4) for _, v in t] for t in tops[:n_keep]], "text": resp})
            if not calls or toks[-1] not in stop_ids and len(toks) >= args.max_new:
                break
            called += [cl.get("name") for cl in calls]
            msgs.append({"role": "assistant", "content": resp.replace("<|im_end|>", "").strip()})
            for cl in calls:
                msgs.append({"role": "tool", "content": simulate(cl, by_name.get(cl.get("name")))})
        need = needed_names(x)
        ok = parse_ok and set(called) == need and not (steps and CALL.search(steps[-1]["text"]))
        return {"id": x["id"], "split": x["split"], "target": x["target"], "ok": ok, "needed": sorted(need),
                "called": called, "user_text": text, "steps": steps}

    files = {s: (args.out / f"{s}.jsonl").open("a") for s in args.splits}
    n = n_ok = 0
    with ThreadPoolExecutor(args.workers) as ex:
        for r in ex.map(one, X):
            files[r["split"]].write(json.dumps(r, ensure_ascii=False) + "\n")
            files[r["split"]].flush()
            n, n_ok = n + 1, n_ok + r["ok"]
            if n % 200 == 0:
                print(f"{n}/{len(X)} done, ok {n_ok}", flush=True)
    print(f"done: {n} items, ok {n_ok}", flush=True)


if __name__ == "__main__":
    sys.exit(main())
