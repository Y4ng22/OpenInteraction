"""First-turn tool-call accuracy of Qwen3-14B on DelegationSet dev, reading either mapped rows or the text.

For every dev key that has rows (teacher ok or not: `needed` is the ground truth), the backend prompt is the
teacher's head + [rows | user text] + tail; Qwen decodes its first turn greedily. Scores:
  all   = Counter(called) == Counter(needed)
  first = the first call's name is one of the needed names
  any   = at least one call
"""
import argparse, collections, json, re, sys
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, DynamicCache

sys.path.insert(0, str(Path(__file__).parent))
from train_mapper import LAYERS, Mapper, flat, rotate  # noqa: E402

CALL = re.compile(r"<tool_call>\s*(\{.*?\})\s*</tool_call>", re.S)


def names(text):
    out = []
    for m in CALL.finditer(text):
        try:
            out.append(json.loads(m.group(1))["name"])
        except Exception:
            out.append("<bad>")
    return out


@torch.no_grad()
def decode(model, tok, prefix_cache, P, tail_ids, max_new):
    dev0 = next(model.model.layers[0].parameters()).device
    ids, pos, out = tail_ids, P, []
    stop = {tok.convert_tokens_to_ids("<|im_end|>"), tok.eos_token_id}
    cache = prefix_cache
    for _ in range(max_new):
        p = torch.arange(pos, pos + len(ids))
        lg = model(input_ids=torch.tensor([ids], device=dev0), past_key_values=cache, position_ids=p[None].to(dev0),
                   cache_position=p.to(dev0), use_cache=True, logits_to_keep=1).logits[0, -1]
        pos += len(ids)
        t = int(lg.argmax())
        if t in stop:
            break
        out.append(t)
        ids = [t]
    return tok.decode(out)


@torch.no_grad()
def prefix(model, tok, head, rows=None, mapper=None, text=None):
    dev0 = next(model.model.layers[0].parameters()).device
    ids = tok.encode(head + (text or ""), add_special_tokens=False)
    hc = DynamicCache()
    model(input_ids=torch.tensor([ids], device=dev0), past_key_values=hc, use_cache=True)
    if rows is None:
        return hc, len(ids)
    P = len(ids)
    kv = [(hc.layers[l].keys, hc.layers[l].values) if hasattr(hc, "layers") else (hc.key_cache[l], hc.value_cache[l]) for l in range(LAYERS)]
    x = {"keys": flat(rows["keys"]), "values": flat(rows["values"])}
    cache, n = DynamicCache(), 0
    for l in range(LAYERS):
        k, v = mapper.layer("keys", l, x["keys"]), mapper.layer("values", l, x["values"])
        n = k.shape[1]
        k = rotate(k, torch.arange(P, P + n)).to(torch.bfloat16)
        hk, hv = kv[l]
        cache.update(torch.cat([hk, k[None].to(hk.device)], 2), torch.cat([hv, v[None].to(torch.bfloat16).to(hv.device)], 2), l)
    return cache, P + n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--qwen", required=True)
    ap.add_argument("--teacher", type=Path, required=True)
    ap.add_argument("--rows", type=Path, required=True)
    ap.add_argument("--mapper", action="append", default=[], help="name=folder; repeatable")
    ap.add_argument("--text", action="store_true", help="also run the text reference")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--max-mem", type=float, default=12)
    ap.add_argument("--max-new", type=int, default=200)
    ap.add_argument("--limit", type=int)
    ap.add_argument("--final", type=Path, help="items with a `codes` field (gen_codes.py) are also scored on exact codes")
    ap.add_argument("--keys", type=Path, help="only these keys")
    ap.add_argument("--asr", type=Path, help="{id: transcript}: adds cond asr and, per mapper m, m+asr")
    args = ap.parse_args()

    tok = AutoTokenizer.from_pretrained(args.qwen)
    gpus = list(range(torch.cuda.device_count()))
    model = AutoModelForCausalLM.from_pretrained(args.qwen, torch_dtype=torch.bfloat16, attn_implementation="sdpa",
                                                 device_map="auto", max_memory={g: f"{args.max_mem}GiB" for g in gpus}).eval()
    devices = [next(model.model.layers[l].parameters()).device for l in range(LAYERS)]
    mappers = {}
    for spec in args.mapper:
        name, folder = spec.split("=", 1)
        mappers[name] = Mapper(folder, devices).eval()

    recs = {}
    for f in sorted(args.teacher.glob("teacher_*.jsonl")):
        for r in map(json.loads, f.read_text().splitlines()):
            if r["split"] == "dev" and (args.rows / f"{r['key']}.pt").exists():
                recs[r["key"]] = r
    if args.keys:
        want = set(args.keys.read_text().split())
        recs = {k: r for k, r in recs.items() if k in want}
    keys = sorted(recs)[: args.limit] if args.limit else sorted(recs)
    codes = {}
    if args.final:
        for x in map(json.loads, args.final.read_text().splitlines()):
            if x.get("codes"):
                codes[x["id"]] = [c["new"] for c in x["codes"]]
    conds = list(mappers) + (["text"] if args.text else [])
    asr = json.loads(args.asr.read_text()) if args.asr else None
    if asr:
        conds += ["asr"] + [m + "+asr" for m in mappers]
    done = set()
    if args.out.exists():
        done = {(r["key"], r["cond"]) for r in map(json.loads, args.out.read_text().splitlines())}
    print(f"{len(keys)} dev keys x {conds}", flush=True)
    with args.out.open("a") as fo:
        for i, k in enumerate(keys):
            r = recs[k]
            head, tail = r["steps"][0]["head"], r["steps"][0]["tail"]
            tail_ids = tok.encode(tail, add_special_tokens=False)
            rows = torch.load(args.rows / f"{k}.pt")
            for c in conds:
                if (k, c) in done:
                    continue
                t_ids = tail_ids
                if c == "text":
                    cache, P = prefix(model, tok, head, text=r["user_text"])
                elif c == "asr":
                    cache, P = prefix(model, tok, head, text=asr[r["id"]])
                elif c.endswith("+asr"):
                    cache, P = prefix(model, tok, head, rows=rows, mapper=mappers[c[:-4]])
                    t_ids = tok.encode("\n" + asr[r["id"]], add_special_tokens=False) + tail_ids
                else:
                    cache, P = prefix(model, tok, head, rows=rows, mapper=mappers[c])
                txt = decode(model, tok, cache, P, t_ids, args.max_new)
                called = names(txt)
                rec = {"key": k, "cond": c, "target": r["target"], "needed": r["needed"], "called": called,
                       "all": collections.Counter(called) == collections.Counter(r["needed"]),
                       "first": bool(called) and called[0] in r["needed"], "any": bool(called), "text": txt}
                cs = codes.get(r["id"])
                if cs:
                    args_txt = " ".join(m.group(1) for m in CALL.finditer(txt))
                    rec["codes"] = cs
                    rec["code_ok"] = all(re.search(r"(?<![A-Za-z0-9-])" + re.escape(c) + r"(?![A-Za-z0-9-])", args_txt) for c in cs)
                fo.write(json.dumps(rec) + "\n")
                fo.flush()
            if (i + 1) % 20 == 0:
                print(f"{i + 1}/{len(keys)}", flush=True)

    res = collections.defaultdict(lambda: collections.Counter())
    for r in map(json.loads, args.out.read_text().splitlines()):
        for g in ("all", r["target"]):
            res[r["cond"], g]["n"] += 1
            for m in ("all", "first", "any"):
                res[r["cond"], g][m] += r[m]
            if "code_ok" in r:
                res[r["cond"], g]["nc"] += 1
                res[r["cond"], g]["code"] += r["code_ok"]
    print(f"{'cond':10s} {'group':8s} {'n':>4s} {'all':>6s} {'first':>6s} {'any':>6s}  exact codes")
    for (c, g), v in sorted(res.items()):
        cc = f"  {v['code']}/{v['nc']}" if v["nc"] else ""
        print(f"{c:10s} {g:8s} {v['n']:4d} {v['all'] / v['n']:6.3f} {v['first'] / v['n']:6.3f} {v['any'] / v['n']:6.3f}{cc}")


if __name__ == "__main__":
    main()
