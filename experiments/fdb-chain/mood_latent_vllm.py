"""Does Qwen3-14B hear the speaker's mood in the frontend's mapped rows? CREMA-D subset: 10 actors x 11 sentences x
6 moods (anger, disgust, fear, happy, neutral, sad), the same words in every mood. Same latent route as
stress_latent_vllm.py (its sender: full duplex, rows of every request unit, mapped per unit as they arrive).

receiver: one six-way question per clip and condition, asked with the options in two orders (as listed and reversed);
the score per mood is its first-token probability ("1".."6") renormalised over the six and averaged over the orders.
  text       the transcript (the words carry no mood: chance)
  rows       [mapped rows], the question
  rows+text  [mapped rows], the transcript, the question
  swap       the rows of the same actor saying the same sentence in another mood (the next mood in MOODS), scored
             against that mood
report: zero-shot accuracy (argmax) and balanced accuracy; and, as on 2026-11-03, a logistic readout on the six
probabilities, 5 folds grouped by actor.

    python mood_latent_vllm.py prep
    python mood_latent_vllm.py sender --out <dir> ...      (stress_latent_vllm.sender)
    python mood_latent_vllm.py receiver --out <dir> --url ... --receiver <Qwen3-14B>
    python mood_latent_vllm.py report --out <dir>
"""
import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np
import torch

import stress_latent_vllm as S

D = Path("/local/data/xy2764/data/cremad-sub")
ITEMS = D / "items.jsonl"
MOODS = ["ANG", "DIS", "FEA", "HAP", "NEU", "SAD"]
WORD = {"ANG": "angry", "DIS": "disgusted", "FEA": "fearful", "HAP": "happy", "NEU": "neutral", "SAD": "sad"}
SENT = {"TIE": "That is exactly what happened.", "IOM": "I'm on my way to the meeting.", "IWW": "I wonder what this is about.",
        "TAI": "The airplane is almost full.", "MTI": "Maybe tomorrow it will be cold.", "IWL": "I would like a new alarm clock.",
        "ITH": "I think I have a doctor's appointment.", "DFA": "Don't forget a jacket.", "ITS": "I think I've seen this before.",
        "TSI": "The surface is slick.", "WSI": "We'll stop in a couple of minutes."}
QUESTION = "How did the speaker sound?\n{opts}\nAnswer with the number only."
CONDS = ["text", "rows", "rows+text", "swap"]
S.ITEMS = ITEMS


def prep():
    out = []
    for p in sorted((D / "wav").glob("*.wav")):
        actor, sent, mood, _ = p.stem.split("_")
        if sent not in SENT:
            continue
        out.append({"id": p.stem, "wav": str(p), "actor": actor, "sentence": sent, "mood": mood, "text": SENT[sent]})
    have = {x["id"] for x in out}
    for x in out:
        nxt = MOODS[(MOODS.index(x["mood"]) + 1) % len(MOODS)]
        pid = f"{x['actor']}_{x['sentence']}_{nxt}_XX"
        x["partner"] = pid if pid in have else None
    ITEMS.write_text("".join(json.dumps(x) + "\n" for x in out))
    print(len(out), "clips;", sum(x["partner"] is not None for x in out), "with a partner")


def receiver(args):
    import urllib.request
    from transformers import AutoTokenizer
    sys.path.insert(0, str(args.client_dir))
    from kv_connector_client import RowsServer, new_key
    srv = RowsServer(args.url, seeded=True)
    tok = AutoTokenizer.from_pretrained(args.receiver)
    digit = []
    for d in "123456":
        t = tok.encode(d, add_special_tokens=False)
        assert len(t) == 1
        digit.append(t[0])
    X = {x["id"]: x for x in map(json.loads, ITEMS.read_text().splitlines())}

    def parts(user):
        msgs = [{"role": "system", "content": S.SYSTEM}, {"role": "user", "content": user}]
        text = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
        if S.PLACEHOLDER not in text:
            return tok.encode(text, add_special_tokens=False), None
        before, after = text.split(S.PLACEHOLDER)
        return tok.encode(before, add_special_tokens=False), tok.encode(after, add_special_tokens=False)

    def plain(ids):
        body = {"model": "qwen3-14b", "prompt": ids, "max_tokens": 1, "temperature": 0, "logprobs": 20,
                "return_tokens_as_token_ids": True}
        req = urllib.request.Request(f"{args.url}/v1/completions", json.dumps(body).encode(), {"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=300) as r:
            return json.loads(r.read())["choices"][0]["logprobs"]["top_logprobs"][0]

    pre_rows, _ = parts(S.PLACEHOLDER)
    res_file = args.out / "receiver.jsonl"
    done = {json.loads(l)["id"] for l in res_file.read_text().splitlines() if l.strip()} if res_file.exists() else set()
    for x in X.values():
        if x["id"] in done or not x["partner"]:
            continue
        keys, files = {}, []
        for who in (x["id"], x["partner"]):
            r = torch.load(args.out / "rows" / f"{who}.pt")
            key = new_key()
            srv.store(key, pre_rows)
            fw = [srv.write_rows(key, 0, r["keys"], r["values"])]
            keys[who] = (key, fw, r["keys"].shape[2])
            files += fw
        rec = {"id": x["id"], "actor": x["actor"], "mood": x["mood"], "partner_mood": X[x["partner"]]["mood"], "conds": {}}
        for cond in CONDS:
            probs = np.zeros(len(MOODS))
            for order in (MOODS, MOODS[::-1]):
                q = QUESTION.format(opts="\n".join(f"{i + 1}. {WORD[m]}" for i, m in enumerate(order)))
                if cond == "text":
                    user = f'The speaker said: "{x["text"]}"\n' + q
                elif cond in ("rows", "swap"):
                    user = S.PLACEHOLDER + "\n" + q
                else:
                    user = S.PLACEHOLDER + f'\nTranscript: "{x["text"]}"\n' + q
                pre, suf = parts(user)
                if suf is None:
                    top = plain(pre)
                else:
                    assert pre == pre_rows
                    key, fw, n = keys[x["partner"] if cond == "swap" else x["id"]]
                    top = srv.load(key, pre, n, suf, fw, max_tokens=1, logprobs=20)["first_logprobs"]
                lp = np.array([(top or {}).get(f"token_id:{t}", -50.0) for t in digit])
                p = np.exp(lp - lp.max())
                p /= p.sum()
                for i, m in enumerate(order):
                    probs[MOODS.index(m)] += p[i] / 2
            rec["conds"][cond] = [round(float(v), 4) for v in probs]
        srv.remove(files)
        for key, _, _ in keys.values():
            try:
                srv.forget(key)
            except Exception:
                pass
        with res_file.open("a") as f:
            f.write(json.dumps(rec) + "\n")
        print(x["id"], {c: MOODS[int(np.argmax(v))] for c, v in rec["conds"].items()}, flush=True)


def report(args):
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import balanced_accuracy_score
    from sklearn.model_selection import GroupKFold, cross_val_predict
    R = [json.loads(l) for l in (args.out / "receiver.jsonl").read_text().splitlines() if l.strip()]
    y = np.array([MOODS.index(r["mood"]) for r in R])
    yp = np.array([MOODS.index(r["partner_mood"]) for r in R])
    g = np.array([r["actor"] for r in R])
    tab = {"n": len(R), "chance": round(1 / len(MOODS), 3)}
    for c in CONDS:
        P = np.array([r["conds"][c] for r in R])
        t = yp if c == "swap" else y
        pred = P.argmax(1)
        ro = cross_val_predict(LogisticRegression(max_iter=2000), np.log(P + 1e-6), t, groups=g, cv=GroupKFold(5))
        tab[c] = {"zero_shot_acc": round(float((pred == t).mean()), 4),
                  "zero_shot_balanced": round(float(balanced_accuracy_score(t, pred)), 4),
                  "answer_share": {m: round(float((pred == i).mean()), 3) for i, m in enumerate(MOODS)},
                  "readout_balanced_by_actor": round(float(balanced_accuracy_score(t, ro)), 4),
                  "mean_p_true": round(float(P[np.arange(len(t)), t].mean()), 4)}
    own = np.array([r["conds"]["rows"][MOODS.index(r["mood"])] for r in R])
    other = np.array([r["conds"]["swap"][MOODS.index(r["mood"])] for r in R])
    tab["p_own_mood_own_rows_minus_partner_rows"] = round(float((own - other).mean()), 4)
    tab["share_own_rows_higher"] = round(float((own > other).mean()), 4)
    (args.out / "report.json").write_text(json.dumps(tab, indent=1))
    print(json.dumps(tab, indent=1))


def main():
    if sys.argv[1] in ("prep",):
        return prep()
    if sys.argv[1] == "sender":
        return S.main()
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["receiver", "report"])
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--url", default="http://127.0.0.1:8203")
    ap.add_argument("--client-dir", type=Path, default=Path("/local/data/xy2764/fdb-latent/connector"))
    ap.add_argument("--receiver", type=Path)
    args = ap.parse_args()
    {"receiver": receiver, "report": report}[args.stage](args)


if __name__ == "__main__":
    main()
