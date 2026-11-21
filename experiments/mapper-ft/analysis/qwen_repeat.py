"""What does the mapper carry from the user's speech to Qwen3-14B? Repeat-back test on FD-Bench v3 rows.

Rows: the live run's sender rows at the handoff (rows-vllm-probe-deleg: ft_short duplex frontend, all request units),
mapped by kd-r32-ftd-s1 (Matthew's KVMapper), spliced into Qwen3-14B (transformers) as in the vLLM connector.
Prompt: [rows] + "Repeat exactly what the user said, word for word." Greedy, up to 256 tokens.
Scoring: word alignment (difflib) of the repeat against the benchmark transcript of the user's speech; a reference word
is recovered if it is in a matching block. Recovery reported
  by position: the word's relative position in the transcript (thirds)
  by kind:     filler (um, uh, hmm, well, like, ...), number (digits or number words), letter (single letters, as in
               spelled codes X-Y-Z), content (other words not in a stopword list), function (stopwords)
The same scoring on the Whisper transcript of the same audio (from the ASR run) gives the reference.

    python qwen_repeat.py --rows fdb-rows --mapper mapper --qwen Qwen/Qwen3-14B --fdb-v3 ... --asr latent-asr.jsonl --out repeat.json
"""
import argparse
import difflib
import json
import re
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, DynamicCache

PLACEHOLDER = ""
FILLER = {"um", "uh", "hmm", "well", "like", "so", "oh", "ah", "er", "you", "know", "okay", "alright", "yeah"}
STOP = set("""a an the i me my we our you your it its is are was were be been to of in on for at by with from and or but
if then that this these those do does did can could would should will have has had not no yes what how which who when
where there here just also too very please some any one""".split())
NUMW = set("zero one two three four five six seven eight nine ten eleven twelve twenty thirty forty fifty hundred thousand".split())


def words(s):
    s = s.lower().replace("$", "")
    s = re.sub(r"\b([a-z0-9])(?:-(?=[a-z0-9]\b))", r"\1", s)  # spelled codes: a-b-c-1-2-3 -> abc123
    s = re.sub(r"\ba hundred\b", "100", s)
    return re.findall(r"[a-z0-9']+", s.replace("-", " "))


def kind(w):
    if re.search(r"\d", w) and re.search(r"[a-z]", w):
        return "code"
    if re.fullmatch(r"\d+", w) or w in NUMW:
        return "number"
    if len(w) == 1 and w not in ("a", "i"):
        return "letter"
    if w in FILLER:
        return "filler"
    if w in STOP:
        return "function"
    return "content"


def recovered(ref, hyp):
    m = difflib.SequenceMatcher(a=ref, b=hyp, autojunk=False)
    got = np.zeros(len(ref), bool)
    for b in m.get_matching_blocks():
        got[b.a:b.a + b.size] = True
    return got


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rows", type=Path, required=True)
    ap.add_argument("--mapper", type=Path, required=True)
    ap.add_argument("--qwen", required=True)
    ap.add_argument("--fdb-v3", type=Path, required=True, help="benchmark_data_v2.json")
    ap.add_argument("--asr", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--limit", type=int)
    args = ap.parse_args()
    sys.path.insert(0, str(args.mapper))
    from kv_mapper_standalone import KVMapper, rotate
    mapper = KVMapper(args.mapper, device="cuda:0")
    tok = AutoTokenizer.from_pretrained(args.qwen)
    model = AutoModelForCausalLM.from_pretrained(args.qwen, torch_dtype=torch.bfloat16).cuda().eval()
    bench = json.loads(args.fdb_v3.read_text())
    scen = {s["id"]: s for s in bench["scenarios"]}
    asr = {}
    for l in args.asr.read_text().splitlines():
        r = json.loads(l)
        t = next((s.get("asr_text") for s in r.get("backend_steps", []) if s.get("asr_text")), None)
        if t:
            asr[r["id"]] = t
    msgs = [{"role": "system", "content": "You are a helpful assistant."},
            {"role": "user", "content": PLACEHOLDER + "\nRepeat exactly what the user said above, word for word."}]
    text = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
    pre, suf = (tok.encode(t, add_special_tokens=False) for t in text.split(PLACEHOLDER))
    files = sorted(args.rows.glob("*-0.pt"))[:args.limit] if args.limit else sorted(args.rows.glob("*-0.pt"))
    items = []
    for f in files:
        iid = f.stem.rsplit("-", 1)[0]
        sid = iid.rsplit("_", 1)[0]
        s = scen.get(sid)
        if s is None:
            continue
        r = torch.load(f, weights_only=False)
        k, v = mapper(r["keys"], r["values"])  # [40, 8, n, 128]
        n = k.shape[2]
        with torch.no_grad():
            cache = DynamicCache()
            model(torch.tensor([pre], device="cuda"), past_key_values=cache, use_cache=True)
            P = len(pre)
            kr = rotate(k.cuda(), torch.arange(P, P + n)).to(torch.bfloat16)
            for l in range(k.shape[0]):
                cache.update(kr[l][None], v[l].cuda()[None], l)
            ids = list(suf)
            out = []
            pos = P + n
            for step in range(256):
                o = model(torch.tensor([ids], device="cuda"), past_key_values=cache,
                          position_ids=torch.arange(pos, pos + len(ids), device="cuda")[None],
                          attention_mask=torch.ones(1, pos + len(ids), device="cuda", dtype=torch.long), use_cache=True)
                pos += len(ids)
                nxt = int(o.logits[0, -1].argmax())
                if nxt in (tok.eos_token_id, tok.convert_tokens_to_ids("<|im_end|>")):
                    break
                out.append(nxt)
                ids = [nxt]
        rep = tok.decode(out)
        ref_text = s["dialogue"][-1]["user"]  # the audio (and the rows) hold the last user turn
        ref = words(ref_text)
        rec = {"id": iid, "rows": n, "ref": ref_text, "repeat": rep, "whisper": asr.get(iid),
               "got_rows": recovered(ref, words(rep)).tolist()}
        if rec["whisper"]:
            rec["got_whisper"] = recovered(ref, words(rec["whisper"])).tolist()
        rec["ref_words"] = ref
        if rec["whisper"]:  # what the mapper loses beyond what ASR loses: the rows' repeat scored against Whisper
            rec["got_vs_whisper"] = recovered(words(rec["whisper"]), words(rep)).tolist()
        items.append(rec)
        print(iid, n, f"{np.mean(rec['got_rows']):.2f}", repr(rep[:120]), flush=True)
    summ = {}
    for src in ("rows", "whisper"):
        bypos, bykind = defaultdict(list), defaultdict(list)
        for r in items:
            g = r.get(f"got_{src}")
            if g is None:
                continue
            for j, (w, ok) in enumerate(zip(r["ref_words"], g)):
                bypos[min(2, int(3 * j / len(g)))].append(ok)
                bykind[kind(w)].append(ok)
        summ[src] = {"all": round(float(np.mean([x for v in bypos.values() for x in v])), 3),
                     "position": {["first third", "middle third", "last third"][k]: round(float(np.mean(v)), 3) for k, v in sorted(bypos.items())},
                     "kind": {k: f"{np.mean(v):.3f} (n={len(v)})" for k, v in sorted(bykind.items())}}
    vw = [x for r in items for x in r.get("got_vs_whisper", [])]
    summ["rows_repeat_vs_whisper_word_recall"] = round(float(np.mean(vw)), 3) if vw else None
    summ["items_rows_repeat_equals_whisper"] = sum(words(r["repeat"]) == words(r["whisper"] or "") for r in items)
    # by length (rows)
    L = np.array([r["rows"] for r in items])
    q = np.percentile(L, [33, 66])
    summ["rows_by_length"] = {}
    for lo, hi in ((0, q[0]), (q[0], q[1]), (q[1], 1e9)):
        S = [r for r in items if lo <= r["rows"] < hi]
        summ["rows_by_length"][f"[{lo:.0f},{hi:.0f})"] = round(float(np.mean([np.mean(r["got_rows"]) for r in S])), 3)
    print(json.dumps(summ, indent=1))
    args.out.write_text(json.dumps({"summary": summ, "items": items}, indent=1))


if __name__ == "__main__":
    main()
