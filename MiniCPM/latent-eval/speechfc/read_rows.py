"""Read test for SpeechFCEval BFCL-Parallel: is what latent loses on Parallel already missing from the rows, or there but
not used? The same front-end rows the back end got (saved by speechfc_latent_vllm.py --save-rows, request units up to the
hand-off) go through mapper-div into Qwen3-14B, which is asked to write out the user's request word for word. For every
ground-truth call we check whether its spoken values (allowed values that occur in the utterance) are in that text.
  read   rows -> "write out what the user said"           (is it in the rows?)
  use    the live latent run's calls (results jsonl)      (did the back end use it?)
  read->use  the read-out as the user's text, Qwen3-14B with the same tools prompt writes the calls (is the loss in using
             rows rather than text?)
  whisper text / whisper use: the same for the Whisper transcript (reference)
    python read_rows.py --qwen <Qwen3-14B> --rows <dir> --mapper <mapper-div> --live <latent jsonl> --whisper <jsonl> --out res.jsonl
"""
import argparse
import json
import re
import sys
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, "/local/data/xy2764/mapper-ft")
sys.path.insert(0, "/local/data/xy2764/delegation-train/marker")
from eval_dev import decode  # noqa: E402
from train_mapper import LAYERS, Mapper  # noqa: E402
import test_result_rows as T  # noqa: E402
sys.path.insert(0, "/local/data/xy2764/fdb-latent/code/fdb-chain")
from speechfc_latent_vllm import backend_system  # noqa: E402

META = Path("/local/data/xy2764/data/SpeechFCEval/SpeechFC_BFCL_Parallel/metadata.jsonl")
ASK = ("\n\nAbove is what a user said to a voice assistant. Write out exactly what the user said, word for word, "
       "and nothing else.")
TAIL = ASK + "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
NUM = {str(i): w for i, w in enumerate("zero one two three four five six seven eight nine ten eleven twelve thirteen "
                                      "fourteen fifteen sixteen seventeen eighteen nineteen twenty".split())}


def norm(s):
    return " " + re.sub(r"[^a-z0-9.]+", " ", str(s).lower()).strip() + " "


def has(text, v):
    t, n = norm(text), norm(v)
    if n.strip() and n in t:
        return True
    s = str(v).rstrip("0").rstrip(".") if isinstance(v, float) else str(v)
    return s in NUM and f" {NUM[s]} " in t


def spoken_values(call, utt):
    (fn, params), = call.items()
    out = []
    for k, allowed in params.items():
        if not isinstance(allowed, list):
            continue
        for a in allowed:
            if isinstance(a, (str, int, float)) and not isinstance(a, bool) and str(a).strip() and has(utt, a):
                out.append(a)
                break
    return out


def call_found(call, preds):
    """the live run produced a call with this function and every spoken value of this call"""
    fn = next(k for k in call if k != "_spoken")
    for p in preds:
        if fn in p and all(has(json.dumps(p[fn]), v) for v in call["_spoken"]):
            return True
    return False


def parse_calls(raw):
    out = []
    for m in re.finditer(r"<tool_call>\s*(\{.*?\})\s*</tool_call>", raw, re.S):
        try:
            c = json.loads(m.group(1))
            out.append({c["name"]: c.get("arguments", {})})
        except (ValueError, KeyError):
            pass
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--qwen", required=True)
    ap.add_argument("--rows", type=Path, required=True)
    ap.add_argument("--mapper", required=True)
    ap.add_argument("--live", type=Path, required=True)
    ap.add_argument("--whisper", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--max-mem", type=float, default=12)
    ap.add_argument("--max-new", type=int, default=400)
    args = ap.parse_args()
    meta = {i: json.loads(l) for i, l in enumerate(META.read_text().splitlines())}
    live = {r["index"]: r for r in map(json.loads, args.live.read_text().splitlines())}
    whis = {r["index"]: r for r in map(json.loads, args.whisper.read_text().splitlines())}
    tok = AutoTokenizer.from_pretrained(args.qwen)
    gpus = list(range(torch.cuda.device_count()))
    model = AutoModelForCausalLM.from_pretrained(args.qwen, torch_dtype=torch.bfloat16, attn_implementation="sdpa",
                                                 device_map="auto", max_memory={g: f"{args.max_mem}GiB" for g in gpus}).eval()
    devices = [next(model.model.layers[l].parameters()).device for l in range(LAYERS)]
    mapper = Mapper(args.mapper, devices).eval()
    tail_ids = tok.encode(TAIL, add_special_tokens=False)
    done = {r["index"] for r in map(json.loads, args.out.read_text().splitlines())} if args.out.exists() else set()
    files = sorted(args.rows.glob("bfcl-*-0.pt"), key=lambda f: int(f.stem.split("-")[1]))
    print(len(files), "items", flush=True)
    with args.out.open("a") as fo:
        for f in files:
            i = int(f.stem.split("-")[1])
            if i in done:
                continue
            m = meta[i]
            gts = json.loads(m["ground_truth"]) if isinstance(m["ground_truth"], str) else m["ground_truth"]
            d = torch.load(f)
            cache, P = T.prefix(model, tok, {"keys": d["keys"], "values": d["values"]}, mapper)
            read = decode(model, tok, cache, P, tail_ids, args.max_new)
            del cache
            msgs = [{"role": "system", "content": backend_system(m)}, {"role": "user", "content": read}]
            ids = tok.apply_chat_template(msgs, tokenize=True, add_generation_prompt=True, enable_thinking=False, return_tensors="pt")
            dev0 = next(model.model.layers[0].parameters()).device
            gen = model.generate(ids.to(dev0), max_new_tokens=512, do_sample=False)
            read_calls_raw = tok.decode(gen[0, ids.shape[1]:], skip_special_tokens=False)
            rp = parse_calls(read_calls_raw)
            wtext = ((whis.get(i, {}).get("handoffs") or [{}])[0].get("steps") or [{}])[0].get("asr_text", "")
            lp = parse_calls(live.get(i, {}).get("predict", ""))
            wp = parse_calls(whis.get(i, {}).get("predict", ""))
            calls = []
            for g in gts:
                g = dict(g)
                g["_spoken"] = spoken_values(g, m["utterance"])
                if not g["_spoken"]:
                    continue
                calls.append({"spoken": g["_spoken"],
                              "read": all(has(read, v) for v in g["_spoken"]),
                              "use": call_found(g, lp),
                              "read_use": call_found(g, rp),
                              "whisper_text": all(has(wtext, v) for v in g["_spoken"]),
                              "whisper_use": call_found(g, wp)})
            rec = {"index": i, "utterance": m["utterance"], "read": read, "whisper_text": wtext, "rows": int(d["keys"].shape[-2]), "read_calls": read_calls_raw,
                   "calls": calls}
            fo.write(json.dumps(rec, ensure_ascii=False) + "\n")
            fo.flush()
            print(i, sum(c["read"] for c in calls), "/", len(calls), flush=True)
    rs = [json.loads(l) for l in args.out.read_text().splitlines()]
    cs = [c for r in rs for c in r["calls"]]
    print(f"{len(rs)} items, {len(cs)} calls with spoken values; share of calls whose spoken values are all present:")
    for k in ["read", "use", "read_use", "whisper_text", "whisper_use"]:
        print(f"  {k:13s} {sum(c[k] for c in cs) / max(1, len(cs)):.3f}")
    a = sum(c["read"] and not c["use"] for c in cs)
    b = sum(not c["read"] and not c["use"] for c in cs)
    print(f"  latent misses a call: value in the read-out {a}, not in the read-out {b}")


if __name__ == "__main__":
    main()
