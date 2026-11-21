"""Where does sentence stress get lost? Stage C: does Qwen3-14B read it from the mapped rows?

Rows: the full-duplex sender's mapped rows (stress_latent_vllm.py sender, kd-r32-ftd-s1), 10 rows per one-second unit,
so row i covers [0.1 i, 0.1 i + 0.1) s; words placed by probe_stress.py's MMS forced alignment (words.pt spans).
Qwen3-14B in transformers; rows spliced at the placeholder (RoPE applied at their positions, theta 1e6), as
run_receiver.splice / the vLLM connector do.

Test 1, "which word was stressed": user = [rows] + transcript + "Which word did the speaker stress?"; every transcript
word is scored by the log-probability of its tokens as the answer.
  text      no rows (the transcript alone: no stress, so only priors)
  rows      [own rows] + transcript
  swap      [rows of another stress pattern of the same sentence] + transcript, scored against that clip's stress
  marked    transcript with the stressed word in *asterisks* (ceiling)
  Reported: top-1 (the best-scored word is stressed), raw and after subtracting the text condition's score per word
  (PMI: what the rows add), chance = mean over clips of stressed / words.
Test 2, attention: in "rows", the attention of the last prompt token to each row, averaged over heads, per layer;
  per word, the mean over its rows; top-1 = the most-attended word is stressed (per layer, and averaged over layers).

    python qwen_stress_c.py --rows rows/ --items items.jsonl --words words.pt --qwen Qwen/Qwen3-14B --out c.json
"""
import argparse
import copy
import json
import re
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, DynamicCache

PLACEHOLDER = ""
SYSTEM = "You are a helpful assistant."
Q = "Which word in the transcript did the speaker stress the most? Answer with that word only."
THETA, HD = 1_000_000.0, 128


def rotate(keys, positions):
    inv = 1.0 / (THETA ** (torch.arange(0, HD, 2, dtype=torch.float64) / HD))
    ang = positions.double()[:, None] * inv[None]
    ang = torch.cat((ang, ang), -1)
    cos, sin = ang.cos().float().to(keys.device), ang.sin().float().to(keys.device)
    k = keys.float()
    h = HD // 2
    return k * cos + torch.cat((-k[..., h:], k[..., :h]), -1) * sin


def clean(w):
    return re.sub(r"[^A-Za-z0-9']", "", w)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rows", type=Path, required=True)
    ap.add_argument("--items", type=Path, required=True)
    ap.add_argument("--words", type=Path, required=True)
    ap.add_argument("--qwen", required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--limit", type=int)
    args = ap.parse_args()
    tok = AutoTokenizer.from_pretrained(args.qwen)
    model = AutoModelForCausalLM.from_pretrained(args.qwen, torch_dtype=torch.bfloat16, attn_implementation="eager").cuda().eval()
    X = [json.loads(l) for l in args.items.read_text().splitlines()]
    W = torch.load(args.words, weights_only=False)
    byi = {r["i"]: r for r in W}
    dev = model.device

    def ids_of(user):
        msgs = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": user}]
        t = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
        if PLACEHOLDER in t:
            a, b = t.split(PLACEHOLDER)
            return tok.encode(a, add_special_tokens=False), tok.encode(b, add_special_tokens=False)
        return tok.encode(t, add_special_tokens=False), None

    @torch.no_grad()
    def prompt_cache(pre, rows, suf, want_attn=False):
        """Run pre, splice rows, run suf; return the cache after suf, the last logits position, attention to rows."""
        cache = DynamicCache()
        out = model(torch.tensor([pre], device=dev), past_key_values=cache, use_cache=True)
        P = len(pre)
        n = 0
        if rows is not None:
            k, v = rows["keys"], rows["values"]  # [40, 8, n, 128], keys without RoPE
            n = k.shape[2]
            kr = rotate(k.to(dev), torch.arange(P, P + n)).to(torch.bfloat16)
            for l in range(k.shape[0]):
                cache.update(kr[l][None], v[l].to(dev, torch.bfloat16)[None], l)
        pos = torch.arange(P + n, P + n + len(suf), device=dev)[None]
        mask = torch.ones(1, P + n + len(suf), device=dev, dtype=torch.long)
        out = model(torch.tensor([suf], device=dev), past_key_values=cache, position_ids=pos, attention_mask=mask,
                    use_cache=True, output_attentions=want_attn)
        attn = None
        if want_attn and rows is not None:
            attn = torch.stack([a[0, :, -1, P:P + n].float().mean(0) for a in out.attentions]).cpu().numpy()  # [L, n]
        return cache, out.logits[0, -1].float(), P + n + len(suf), attn

    @torch.no_grad()
    def score_words(cache, last_logits, L, words):
        s = []
        for w in words:
            t = tok.encode(clean(w), add_special_tokens=False)
            lp = torch.log_softmax(last_logits, -1)[t[0]].item()
            if len(t) > 1:
                c = copy.deepcopy(cache)
                pos = torch.arange(L, L + len(t) - 1, device=dev)[None]
                o = model(torch.tensor([t[:-1]], device=dev), past_key_values=c, position_ids=pos,
                          attention_mask=torch.ones(1, L + len(t) - 1, device=dev, dtype=torch.long))
                lps = torch.log_softmax(o.logits[0].float(), -1)
                lp += sum(lps[j, t[j + 1]].item() for j in range(len(t) - 1))
            s.append(lp)
        return np.array(s)

    recs = []
    for x in X[:args.limit] if args.limit else X:
        i = int(x["id"])
        wr = byi.get(i)
        if wr is None or not (args.rows / f"{x['id']}.pt").exists():
            continue
        words = wr["words"]
        assert [clean(w).lower() for w in words] == [clean(w).lower() for w in x["text"].split()], (x["text"], words)
        stress = np.array(wr["stress"], bool)
        if not stress.any():
            continue
        spans = wr["spans"] if not isinstance(wr["spans"], str) else eval(wr["spans"])
        rows = torch.load(args.rows / f"{x['id']}.pt")
        partner = next((p for p in (x.get("partner") or []) if (args.rows / f"{p}.pt").exists() and int(p) in byi), None)
        marked = " ".join(f"*{w}*" if s else w for w, s in zip(words, stress))
        rec = {"id": x["id"], "n_words": len(words), "stress": stress.tolist(), "scores": {}}
        pre, suf = ids_of(PLACEHOLDER + f'\nTranscript: "{x["text"]}"\n' + Q)
        c, lg, L, attn = prompt_cache(pre, rows, suf, want_attn=True)
        rec["scores"]["rows"] = score_words(c, lg, L, words).tolist()
        t_pre, _ = ids_of(f'Transcript: "{x["text"]}"\n' + Q)
        c, lg, L, _ = prompt_cache(t_pre[:-1], None, t_pre[-1:])
        rec["scores"]["text"] = score_words(c, lg, L, words).tolist()
        m_pre, _ = ids_of(f'Transcript: "{marked}"\n' + Q)
        c, lg, L, _ = prompt_cache(m_pre[:-1], None, m_pre[-1:])
        rec["scores"]["marked"] = score_words(c, lg, L, words).tolist()
        if partner is not None:
            prow = torch.load(args.rows / f"{partner}.pt")
            c, lg, L, _ = prompt_cache(pre, prow, suf)
            rec["scores"]["swap"] = score_words(c, lg, L, words).tolist()
            rec["partner_stress"] = list(map(bool, byi[int(partner)]["stress"]))
        # attention per word: mean over the word's rows (row j covers [0.1 j, 0.1 j + 0.1) s)
        n = attn.shape[1]
        per = np.full((attn.shape[0], len(words)), np.nan)
        for wi, sp in enumerate(spans):
            if sp is None:
                continue
            a, b = int(np.floor(sp[0] * 10)), int(np.ceil(sp[1] * 10))
            a, b = min(a, n - 1), max(min(b, n), min(a, n - 1) + 1)
            per[:, wi] = attn[:, a:b].mean(1)
        rec["attn"] = np.round(per, 6).tolist()
        recs.append(rec)
        print(x["id"], {k: words[int(np.argmax(v))] for k, v in rec["scores"].items()}, "stressed:",
              [w for w, s in zip(words, stress) if s], flush=True)

    def top1(key, sub=None, against="stress"):
        hits = []
        for r in recs:
            if key not in r["scores"] or (against == "partner_stress" and "partner_stress" not in r):
                continue
            s = np.array(r["scores"][key]) - (np.array(r["scores"][sub]) if sub else 0)
            hits.append(r[against][int(np.argmax(s))])
        return {"top1": round(float(np.mean(hits)), 3), "n": len(hits)}

    res = {"chance": round(float(np.mean([np.mean(r["stress"]) for r in recs])), 3),
           "text": top1("text"), "marked": top1("marked"), "rows": top1("rows"), "rows_minus_text": top1("rows", "text"),
           "swap_vs_own_stress": top1("swap", "text"), "swap_vs_partner_stress": top1("swap", "text", "partner_stress")}
    A = [np.array(r["attn"]) for r in recs]
    nl = A[0].shape[0]
    att = []
    for l in range(nl):
        hits = [r["stress"][int(np.nanargmax(a[l]))] for r, a in zip(recs, A) if not np.all(np.isnan(a[l]))]
        att.append(round(float(np.mean(hits)), 3))
    res["attention_top1_per_layer"] = att
    res["attention_top1_mean_layers"] = round(float(np.mean([r["stress"][int(np.nanargmax(np.nanmean(a, 0)))]
                                                            for r, a in zip(recs, A)])), 3)
    print(json.dumps(res, indent=1))
    args.out.write_text(json.dumps({"summary": res, "items": recs}))


if __name__ == "__main__":
    main()
