"""KD teacher for the mapper on SpeechFCEval-layout items (SFC_SET, e.g. ToolACEkd from prep_toolace.py), in the exact
back-end layout of the SpeechFCEval runs: system = speechfc_latent_vllm.backend_system(item) (Qwen3 tool template with
the item's tools), user turn = the request's correct text (the student gets the mapped rows there), one step, greedy,
thinking off, top-20 log-probs per response token (Qwen3-14B on a running vLLM server).

ok: every call parses and the calls equal the item's ground truth (same names, each gold call matched by one predicted
call with the same argument values, nothing extra), so the student is taught only replies that copy the request right.

Writes <out>/<split>.jsonl in train_mapper.py's teacher format: {id, split, target, ok, needed, called, user_text,
steps: [{head, tail, tokens, top_ids, top_lp, text}]}; ids are "<dataset_key>" (rows files <dataset_key>.pt).

    SFC_SET=ToolACEkd python teacher_sfc.py --qwen <Qwen3-14B> --url http://127.0.0.1:8203 --out teacher-toolace/
"""
import argparse
import json
import os
import re
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import requests
from transformers import AutoTokenizer

sys.path.insert(0, "/local/data/xy2764/fdb-latent/code/fdb-chain")
CALL = re.compile(r"<tool_call>\s*(\{.*?\})\s*</tool_call>", re.S)
PLACEHOLDER = "@@USER_TURN_SLOT@@"


def tools_prompt():
    src = Path("/local/data/xy2764/fdb-latent/code/fdb-chain/speechfc_latent_vllm.py").read_text()
    m = re.search(r'TOOLS_PROMPT = """(.*?)"""', src, re.S)
    return m.group(1)


def backend_system(item, tp):
    """= speechfc_latent_vllm.backend_system (copied, so this runs without the front end's imports)."""
    tools = "\n".join(json.dumps(t, ensure_ascii=False) for t in json.loads(item["function"]))
    system = tp.format(tools=tools)
    return system + ("\n\n" + item["time"] if item.get("time") else "")


def norm(v):
    if isinstance(v, bool):
        return str(v).lower()
    if isinstance(v, (int, float)):
        return f"{float(v):g}"
    if isinstance(v, str):
        s = v.strip().lower()
        try:
            return f"{float(s):g}"
        except ValueError:
            return s
    if isinstance(v, list):
        return "[" + ",".join(norm(x) for x in v) + "]"
    if isinstance(v, dict):
        return "{" + ",".join(f"{k}:{norm(v[k])}" for k in sorted(v)) + "}"
    return str(v)


def matches(pred, gold):
    """pred: [{"name", "arguments"}]; gold: [{name: {arg: [value]}}] -> every gold call matched once, nothing extra."""
    if len(pred) != len(gold):
        return False
    left = list(pred)
    for g in gold:
        (name, args), = g.items()
        hit = None
        for k, p in enumerate(left):
            a = p.get("arguments") or {}
            if p.get("name") == name and all(norm(a.get(x)) in {norm(v) for v in vs} for x, vs in args.items()) \
                    and set(a) <= set(args):
                hit = k
                break
        if hit is None:
            return False
        left.pop(hit)
    return True


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--qwen", required=True)
    ap.add_argument("--url", default="http://127.0.0.1:8203")
    ap.add_argument("--model", default="qwen3-14b")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--max-new", type=int, default=400)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--limit", type=int)
    args = ap.parse_args()
    sfc = os.environ.get("SFC_SET", "ToolACEkd")
    D = Path(f"/local/data/xy2764/data/SpeechFCEval/SpeechFC_BFCL_{sfc}")
    X = [json.loads(l) for l in (D / "metadata.jsonl").read_text().splitlines() if l.strip()]
    if args.limit:
        X = X[: args.limit]
    tok = AutoTokenizer.from_pretrained(args.qwen)
    tp = tools_prompt()
    args.out.mkdir(parents=True, exist_ok=True)
    done = set()
    for f in args.out.glob("*.jsonl"):
        done |= {json.loads(l)["id"] for l in f.read_text().splitlines() if l.strip()}
    X = [x for x in X if x["dataset_key"] not in done]
    print(f"{len(X)} items to do ({len(done)} done)", flush=True)

    def complete(ids):
        r = requests.post(f"{args.url}/v1/completions", json={
            "model": args.model, "prompt": ids, "max_tokens": args.max_new, "temperature": 0, "logprobs": 20,
            "return_tokens_as_token_ids": True, "skip_special_tokens": False, "include_stop_str_in_output": True},
            timeout=600)
        r.raise_for_status()
        return r.json()["choices"][0]

    def one(x):
        msgs = [{"role": "system", "content": backend_system(x, tp)}, {"role": "user", "content": PLACEHOLDER}]
        full = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
        head, tail = full.split(PLACEHOLDER)
        c = complete(tok.encode(head + x["utterance"] + tail, add_special_tokens=False))
        lp = c["logprobs"]
        toks = [int(t.split(":", 1)[1]) for t in lp["tokens"]]
        tops = [sorted(((int(t.split(":", 1)[1]), v) for t, v in d.items()), key=lambda z: -z[1])[:20]
                for d in lp["top_logprobs"]]
        resp = tok.decode(toks)
        calls, parse_ok = [], True
        for m in CALL.finditer(resp):
            try:
                calls.append(json.loads(m.group(1)))
            except json.JSONDecodeError:
                parse_ok = False
        gold = json.loads(x["ground_truth"])
        ok = parse_ok and bool(calls) and matches(calls, gold)
        return {"id": x["dataset_key"], "split": x["split"], "target": f"calls{len(gold)}", "ok": ok,
                "needed": [next(iter(g)) for g in gold], "called": [c.get("name") for c in calls],
                "user_text": x["utterance"],
                "steps": [{"head": head, "tail": tail, "tokens": toks, "top_ids": [[i for i, _ in t] for t in tops],
                           "top_lp": [[round(v, 4) for _, v in t] for t in tops], "text": resp}]}

    files = {}
    n = n_ok = 0
    with ThreadPoolExecutor(args.workers) as ex:
        for r in ex.map(one, X):
            f = files.setdefault(r["split"], (args.out / f"{r['split']}.jsonl").open("a"))
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
            f.flush()
            n, n_ok = n + 1, n_ok + r["ok"]
            if n % 100 == 0:
                print(f"{n}/{len(X)} done, ok {n_ok}", flush=True)
    print(f"done: {n} items, ok {n_ok}", flush=True)


if __name__ == "__main__":
    sys.exit(main())
