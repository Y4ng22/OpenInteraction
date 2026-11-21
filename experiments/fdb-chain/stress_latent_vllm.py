"""Does Qwen3-14B read sentence stress from the frontend's mapped rows? StressTest (218 real clips, 101 sentences said
with different stressed words; each clip has a two-way meaning question), latent route as in fdb_latent_vllm.py.

sender  The duplex frontend (MiniCPM-o 4.5 + ft_short, the frontend system prompt with spawn_thinking only) hears each
        clip in full duplex, 1 s units, with --matt's settings (encoder audio history cleared, rows of every request
        unit). Each unit's audio rows are mapped as soon as the unit is final (Matthew's streaming route) with the
        mapper (kd-r32-ftd-s1 by default) and saved: <out>/rows/<id>.pt. The frontend's own words are kept.
receiver Qwen3-14B on vLLM with latent_kv_connector2. One question per clip and condition, asked twice with the two
        options in both orders; the score is P(correct option) from the first token's log-probs ("1" vs "2"),
        renormalised over the two and averaged over the orders (removes position bias). Conditions (user turn):
          text       the transcript, then the question (stress is absent: chance by construction)
          marked     the transcript with the stressed words between asterisks (the text upper bound)
          rows       [mapped rows], then the question
          rows+text  [mapped rows], the transcript, the question
          swap       [the rows of the same sentence said with the other meaning's stress]: the answer should flip,
                     so it is scored against that clip's meaning
          swap+text  the same with the transcript

    python stress_latent_vllm.py sender --out <dir> --src ... --lora ... --allow ... --map ... --map-device cuda:1
    python stress_latent_vllm.py receiver --out <dir> --url http://127.0.0.1:8203 --client-dir ... --receiver <Qwen3-14B>
"""
import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch

ITEMS = Path("/local/data/xy2764/data/stresstest/items.jsonl")
SYSTEM = "You are a helpful assistant."
QUESTION = ("The speaker stressed some words. Based on how the sentence was said, which meaning did the speaker intend?\n"
            "1. {a}\n2. {b}\nAnswer with 1 or 2 only.")
CONDS = ["text", "marked", "rows", "rows+text", "swap", "swap+text"]
PLACEHOLDER = "\ue000"  # fdb_latent_vllm.PLACEHOLDER (private-use character marking where the rows go)


def items():
    return [json.loads(l) for l in ITEMS.read_text().splitlines() if l.strip()]


def sender(args):
    import librosa
    import fdb_duplex as fd
    from fdb_latent_vllm import AudioRows, load_mapper, parse_mem
    from transformers import AutoModel, AutoTokenizer
    model = AutoModel.from_pretrained(args.src, trust_remote_code=True, attn_implementation="sdpa", torch_dtype=torch.bfloat16,
                                      init_vision=False, init_audio=True, init_tts=True, device_map="sequential",
                                      max_memory=parse_mem(args.sender_mem)).eval()
    tok = AutoTokenizer.from_pretrained(args.src, trust_remote_code=True)
    fd.merge_lora(model.llm, args.lora)
    model.init_tts = lambda *a, **k: None
    duplex = model.as_duplex(generate_audio=False)
    allow = set(json.loads(args.allow.read_text()))
    duplex.decoder.forbidden_token_ids[:] = [i for i in duplex.decoder.forbidden_token_ids if i not in allow]
    rows = AudioRows(duplex, "request-end")
    mapper = load_mapper(args.map, args.map_device)
    mapped = []

    @torch.inference_mode()
    def on_unit(a, b):
        k, v = rows.read(args.map_device, [(a, b)])
        mk, mv = mapper(k, v)
        mapped.append((mk.cpu(), mv.cpu()))
    rows.on_unit = on_unit
    front_system = fd.system_for("duplex-delegate")
    out = args.out / "rows"
    out.mkdir(parents=True, exist_ok=True)
    meta = []
    for x in items():
        if (out / f"{x['id']}.pt").exists():
            continue
        audio, _ = librosa.load(x["wav"], sr=fd.SR, mono=True)
        n_req = int(math.ceil(len(audio) / fd.SR))
        rows.reset()
        rows.n_req = n_req
        mapped.clear()
        torch.manual_seed(0)
        fd.prepare(duplex, front_system)
        duplex.model.audio_past_key_values = None
        said = []
        for k in range(n_req + args.tail_units):
            chunk = audio[k * fd.SR:(k + 1) * fd.SR]
            chunk = np.pad(chunk, (0, fd.SR - len(chunk))).astype(np.float32)
            if not duplex.streaming_prefill(audio_waveform=chunk)["success"]:
                continue
            before = len(duplex.res_ids)
            duplex.streaming_generate(decode_mode="greedy")
            said.append(tok.decode(duplex.res_ids[before:], skip_special_tokens=False))
        keys = torch.cat([m[0] for m in mapped], dim=2)
        values = torch.cat([m[1] for m in mapped], dim=2)
        torch.save({"keys": keys, "values": values, "units": len(mapped)}, out / f"{x['id']}.pt")
        meta.append({"id": x["id"], "units": len(mapped), "rows": keys.shape[2], "said": "".join(said)})
        with (args.out / "sender.jsonl").open("a") as f:
            f.write(json.dumps(meta[-1]) + "\n")
        print(x["id"], len(mapped), keys.shape[2], repr("".join(said)[:80]), flush=True)


def receiver(args):
    import urllib.request
    from transformers import AutoTokenizer
    sys.path.insert(0, str(args.client_dir))
    from kv_connector_client import RowsServer, new_key
    srv = RowsServer(args.url, seeded=True)
    tok = AutoTokenizer.from_pretrained(args.receiver)
    one, two = tok.encode("1", add_special_tokens=False), tok.encode("2", add_special_tokens=False)
    assert len(one) == len(two) == 1
    one, two = one[0], two[0]
    X = {x["id"]: x for x in items()}

    def parts(user):
        msgs = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": user}]
        text = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
        if PLACEHOLDER not in text:
            return tok.encode(text, add_special_tokens=False), None
        before, after = text.split(PLACEHOLDER)
        return tok.encode(before, add_special_tokens=False), tok.encode(after, add_special_tokens=False)

    def two_lp(top):
        """log-probs of "1" and "2" from a top_logprobs dict keyed "token_id:<id>" (missing: -50)."""
        get = lambda i: top.get(f"token_id:{i}", -50.0) if top else -50.0
        return get(one), get(two)

    def plain(ids):
        body = {"model": "qwen3-14b", "prompt": ids, "max_tokens": 1, "temperature": 0, "logprobs": 20,
                "return_tokens_as_token_ids": True}
        req = urllib.request.Request(f"{args.url}/v1/completions", json.dumps(body).encode(), {"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=300) as r:
            return json.loads(r.read())["choices"][0]["logprobs"]["top_logprobs"][0]

    pre_rows, _ = parts(PLACEHOLDER)
    done = set()
    res_file = args.out / "receiver.jsonl"
    if res_file.exists():
        done = {json.loads(l)["id"] for l in res_file.read_text().splitlines() if l.strip()}
    for x in X.values():
        if x["id"] in done or not x["partner"]:
            continue
        partner = X[x["partner"][0]]
        keys = {}
        files = []
        for who in (x, partner):
            r = torch.load(args.out / "rows" / f"{who['id']}.pt")
            key = new_key()
            srv.store(key, pre_rows)
            files_w = [srv.write_rows(key, 0, r["keys"], r["values"])]
            keys[who["id"]] = (key, files_w, r["keys"].shape[2])
            files += files_w
        mine = x["options"][x["label"]]
        theirs = partner["options"][partner["label"]]
        rec = {"id": x["id"], "partner": partner["id"], "text": x["text"], "stressed": x["stressed"], "conds": {}}
        for cond in CONDS:
            target = theirs if cond.startswith("swap") else mine
            ps = []
            for order in (0, 1):
                opts = x["options"] if order == 0 else x["options"][::-1]
                q = QUESTION.format(a=opts[0], b=opts[1])
                if cond == "text":
                    user = f'The speaker said: "{x["text"]}"\n' + q
                elif cond == "marked":
                    user = f'The speaker said: "{x["marked"]}" (words between asterisks were stressed)\n' + q
                elif cond in ("rows", "swap"):
                    user = PLACEHOLDER + "\n" + q
                else:
                    user = PLACEHOLDER + f'\nTranscript: "{x["text"]}"\n' + q
                pre, suf = parts(user)
                if suf is None:
                    top = plain(pre)
                else:
                    assert pre == pre_rows
                    key, fw, n = keys[partner["id"] if cond.startswith("swap") else x["id"]]
                    top = srv.load(key, pre, n, suf, fw, max_tokens=1, logprobs=20)["first_logprobs"]
                l1, l2 = two_lp(top)
                p1 = 1 / (1 + math.exp(l2 - l1))
                ps.append(p1 if opts[0] == target else 1 - p1)
            rec["conds"][cond] = {"p_correct": round(float(np.mean(ps)), 4), "by_order": [round(p, 4) for p in ps]}
        srv.remove(files)
        for key, _, _ in keys.values():
            try:
                srv.forget(key)
            except Exception:
                pass
        with res_file.open("a") as f:
            f.write(json.dumps(rec) + "\n")
        print(x["id"], {c: v["p_correct"] for c, v in rec["conds"].items()}, flush=True)


def report(args):
    from scipy.stats import binomtest
    R = [json.loads(l) for l in (args.out / "receiver.jsonl").read_text().splitlines() if l.strip()]
    tab = {}
    for c in CONDS:
        p = np.array([r["conds"][c]["p_correct"] for r in R])
        k = int((p > 0.5).sum())
        tab[c] = {"n": len(p), "acc": round(k / len(p), 4), "mean_p_correct": round(float(p.mean()), 4),
                  "p_vs_chance": float(binomtest(k, len(p), 0.5, alternative="greater").pvalue)}
    # flip: does the answer follow the rows? own rows say meaning A, partner's rows say meaning B
    a = np.array([r["conds"]["rows"]["p_correct"] for r in R])
    b = np.array([r["conds"]["swap"]["p_correct"] for r in R])
    tab["flip_rows"] = {"both_right": int(((a > .5) & (b > .5)).sum()), "n": len(R)}
    a = np.array([r["conds"]["rows+text"]["p_correct"] for r in R])
    b = np.array([r["conds"]["swap+text"]["p_correct"] for r in R])
    tab["flip_rows+text"] = {"both_right": int(((a > .5) & (b > .5)).sum()), "n": len(R)}
    (args.out / "report.json").write_text(json.dumps(tab, indent=1))
    print(json.dumps(tab, indent=1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["sender", "receiver", "report"])
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--src", type=Path)
    ap.add_argument("--lora", type=Path)
    ap.add_argument("--allow", type=Path)
    ap.add_argument("--map", type=Path, default=Path("/local/data/shared/latent-kv-mapper-ms7280"))
    ap.add_argument("--map-device", default="cuda:1")
    ap.add_argument("--sender-mem", default="0:14,1:12")
    ap.add_argument("--tail-units", type=int, default=3, help="silent units heard after the clip (frontend reply only)")
    ap.add_argument("--url", default="http://127.0.0.1:8203")
    ap.add_argument("--client-dir", type=Path, default=Path("/local/data/xy2764/fdb-latent/connector"))
    ap.add_argument("--receiver", type=Path)
    args = ap.parse_args()
    {"sender": sender, "receiver": receiver, "report": report}[args.stage](args)


if __name__ == "__main__":
    main()
