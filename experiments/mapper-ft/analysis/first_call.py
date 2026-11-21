"""Is the loss in what the rows carry, or in how Qwen3-14B acts on them? First backend step on FD-Bench v3.

Same backend prompt as the live runs with --matt (TOOLS_PROMPT with the FDB tools as the system prompt), Qwen3-14B in
transformers, greedy, one step (no tool results). The user turn is:
  rows      the mapped rows (kd-r32-ftd-s1), spliced as in the connector (the live latent route)
  repeat    Qwen3-14B's own word-for-word repeat of the same rows (qwen_repeat.py), as text
  whisper   the Whisper transcript of the same audio (the live ASR route), as text
Scored per item: the first call's function equals the first expected call's, and that call's arguments match
(normalised exact, "$RESULT" arguments skipped); also whether every expected function appears among the step's calls.

    python first_call.py --rows fdb-rows --mapper mapper --qwen Qwen/Qwen3-14B --system backend_system_matt.txt \
        --fdb-v3 benchmark_data_v2.json --asr latent-asr.jsonl --repeat repeat.json --out first_call.json
"""
import argparse
import json
import re
import sys
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, DynamicCache

PLACEHOLDER = ""
CALL = re.compile(r"<tool_call>\s*(\{.*?\})\s*</tool_call>", re.S)


def norm(v):
    return re.sub(r"[\s\-_.,'\"]", "", str(v).lower())


def main():
    ap = argparse.ArgumentParser()
    for a in ("rows", "mapper", "system", "fdb_v3", "asr", "repeat", "out"):
        ap.add_argument("--" + a.replace("_", "-"), type=Path, required=True)
    ap.add_argument("--qwen", required=True)
    ap.add_argument("--limit", type=int)
    args = ap.parse_args()
    sys.path.insert(0, str(args.mapper))
    from kv_mapper_standalone import KVMapper, rotate
    mapper = KVMapper(args.mapper, device="cuda:0")
    tok = AutoTokenizer.from_pretrained(args.qwen)
    model = AutoModelForCausalLM.from_pretrained(args.qwen, torch_dtype=torch.bfloat16).cuda().eval()
    system = args.system.read_text()
    scen = {s["id"]: s for s in json.loads(args.fdb_v3.read_text())["scenarios"]}
    asr = {}
    for l in args.asr.read_text().splitlines():
        r = json.loads(l)
        t = next((s.get("asr_text") for s in r.get("backend_steps", []) if s.get("asr_text")), None)
        if t:
            asr[r["id"]] = t
    rep = {r["id"]: r["repeat"] for r in json.loads(args.repeat.read_text())["items"]}
    eos = {tok.eos_token_id, tok.convert_tokens_to_ids("<|im_end|>")}

    def ids_of(user):
        msgs = [{"role": "system", "content": system}, {"role": "user", "content": user}]
        return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)

    @torch.no_grad()
    def generate(pre, rows, suf, max_new=300):
        cache = DynamicCache()
        model(torch.tensor([pre], device="cuda"), past_key_values=cache, use_cache=True)
        pos = len(pre)
        if rows is not None:
            k, v = rows
            n = k.shape[2]
            kr = rotate(k.cuda(), torch.arange(pos, pos + n)).to(torch.bfloat16)
            for l in range(k.shape[0]):
                cache.update(kr[l][None], v[l].cuda()[None], l)
            pos += n
        ids, out = list(suf), []
        for _ in range(max_new):
            o = model(torch.tensor([ids], device="cuda"), past_key_values=cache,
                      position_ids=torch.arange(pos, pos + len(ids), device="cuda")[None],
                      attention_mask=torch.ones(1, pos + len(ids), device="cuda", dtype=torch.long), use_cache=True)
            pos += len(ids)
            nxt = int(o.logits[0, -1].argmax())
            if nxt in eos:
                break
            out.append(nxt)
            ids = [nxt]
        return tok.decode(out)

    def score(reply, expected):
        calls = []
        for m in CALL.finditer(reply):
            try:
                c = json.loads(m.group(1))
                calls.append({"function": c.get("name"), "args": c.get("arguments", {})})
            except json.JSONDecodeError:
                calls.append({"function": None, "args": {}})
        e0 = expected[0]
        first = calls[0] if calls else None
        fn_ok = first is not None and first["function"] == e0["function"]
        args_ok = fn_ok and all(norm(first["args"].get(k)) == norm(v) for k, v in e0["args"].items()
                                if not (isinstance(v, str) and v.startswith("$RESULT")))
        return {"calls": calls, "first_fn_ok": fn_ok, "first_call_ok": args_ok}

    files = sorted(args.rows.glob("*-0.pt"))
    files = files[:args.limit] if args.limit else files
    items = []
    for f in files:
        iid = f.stem.rsplit("-", 1)[0]
        s = scen.get(iid.rsplit("_", 1)[0])
        if s is None or iid not in asr or iid not in rep:
            continue
        r = torch.load(f, weights_only=False)
        rows = mapper(r["keys"], r["values"])
        a, b = ids_of(PLACEHOLDER).split(PLACEHOLDER)
        rec = {"id": iid, "expected": s["expected_tool_calls"], "conds": {}}
        rec["conds"]["rows"] = generate(tok.encode(a, add_special_tokens=False), rows, tok.encode(b, add_special_tokens=False))
        for name, text in (("repeat", rep[iid]), ("whisper", asr[iid])):
            t = tok.encode(ids_of(text), add_special_tokens=False)
            rec["conds"][name] = generate(t[:-1], None, t[-1:])
        rec["score"] = {k: score(v, s["expected_tool_calls"]) for k, v in rec["conds"].items()}
        items.append(rec)
        print(iid, {k: (v["calls"][0]["function"] if v["calls"] else None) for k, v in rec["score"].items()},
              "want", s["expected_tool_calls"][0]["function"], flush=True)
    summ = {"n": len(items)}
    for c in ("rows", "repeat", "whisper"):
        summ[c] = {"first_function_right": sum(r["score"][c]["first_fn_ok"] for r in items),
                   "first_call_right": sum(r["score"][c]["first_call_ok"] for r in items)}
    print(json.dumps(summ, indent=1))
    args.out.write_text(json.dumps({"summary": summ, "items": items}, indent=1))


if __name__ == "__main__":
    main()
