"""Mapper KD data from ToolACE (Team-ACE/ToolACE, /local/data/xy2764/data/ToolACE/data.json), in SpeechFCEval's layout so
the live harness (speechfc_latent_vllm.py, SFC_SET=ToolACEkd) can save the front end's rows exactly as at evaluation.

ToolACE is a synthetic function-calling set, separate from BFCL (SpeechFCEval's source). Kept: a first user turn answered
directly by calls (1-5), short and speakable (6-70 words, plain ASCII, no URLs/code/emails), every call parses, every
argument value is said in the request (strings and numbers appear in the text; enum values allowed), and no function
name shared with any SpeechFCEval set (Single/Parallel), so nothing of the test data is seen. Function names are made
identifiers (non-word characters -> "_") in the tools and the calls alike.
Splits by a hash of the utterance: dev 120, train the rest; multi-call items preferred (--n-multi, --n-single).

    python prep_toolace.py select --out <SpeechFCEval>/SpeechFC_BFCL_ToolACEkd           (any python3)
    python prep_toolace.py tts --out <same> --shard 0/4                                   (tts env: Kokoro, 16 kHz)
"""
import argparse
import ast
import hashlib
import json
import random
import re
from pathlib import Path

SRC = Path("/local/data/xy2764/data/ToolACE/data.json")
SFC = Path("/local/data/xy2764/data/SpeechFCEval")
VOICES = ["af_heart", "af_bella", "af_nicole", "af_sarah", "af_sky", "af_aoede", "af_kore", "am_adam", "am_michael",
          "am_fenrir", "am_puck", "am_echo", "bf_emma", "bf_isabella", "bm_george", "bm_lewis", "bf_alice", "bm_daniel"]


def ident(name):
    return re.sub(r"\W+", "_", name).strip("_")


def split_calls(s):
    """'[F a(x=1), G(y="b")]' -> [("F a", "x=1"), ("G", 'y="b"')], or None."""
    s = s.strip()
    if not (s.startswith("[") and s.endswith("]")):
        return None
    s, out, i = s[1:-1], [], 0
    while i < len(s):
        m = re.compile(r"\s*,?\s*([A-Za-z][\w .\-/]*?)\(").match(s, i)
        if not m:
            return None if s[i:].strip(" ,") else out
        j, depth, q = m.end(), 1, None
        while j < len(s) and depth:
            c = s[j]
            if q:
                if c == "\\":
                    j += 1
                elif c == q:
                    q = None
            elif c in "\"'":
                q = c
            elif c in "([{":
                depth += 1
            elif c in ")]}":
                depth -= 1
            j += 1
        if depth:
            return None
        out.append((m.group(1).strip(), s[m.end():j - 1]))
        i = j
    return out


def parse_args(a):
    try:
        call = ast.parse(f"f({a})", mode="eval").body
        if call.args:
            return None
        return {k.arg: ast.literal_eval(k.value) for k in call.keywords}
    except Exception:
        return None


def said(v, text, enum):
    t = text.lower()
    if isinstance(v, bool):
        return True
    if isinstance(v, (int, float)):
        s = str(v)
        return s in t or (isinstance(v, float) and v.is_integer() and str(int(v)) in t)
    if isinstance(v, str):
        return (enum and v in enum) or (len(v) <= 40 and v.lower() in t)
    if isinstance(v, list):
        return 0 < len(v) <= 6 and all(not isinstance(x, (list, dict)) and said(x, text, enum) for x in v)
    return False


def sfc_names():
    names = set()
    for d in SFC.glob("SpeechFC_BFCL_*/metadata.jsonl"):
        if "ToolACE" in str(d):
            continue
        for l in d.read_text().splitlines():
            if l.strip():
                for f in json.loads(json.loads(l)["function"]):
                    names.add(ident(f["function"]["name"]).lower())
    return names


def select(args):
    banned = sfc_names()
    data = json.loads(SRC.read_text())
    seen, keep = set(), []
    for x in data:
        cv = x.get("conversations") or []
        if len(cv) < 2 or cv[0]["from"] != "user" or cv[1]["from"] != "assistant":
            continue
        u = cv[0]["value"].strip()
        if not (6 <= len(u.split()) <= 70) or not u.isascii() or re.search(r"https?:|www\.|@|[{}<>`\\_|#]|\n", u):
            continue
        if u.lower() in seen:
            continue
        m = re.search(r"\[\s*\{.*\}\s*\]", x["system"], re.S)
        if not m:
            continue
        try:
            tools = json.loads(m.group(0))
        except Exception:
            continue
        tmap = {t["name"]: t for t in tools if isinstance(t, dict) and "name" in t}
        calls = split_calls(cv[1]["value"])
        if not calls or not (1 <= len(calls) <= 5):
            continue
        gt, ok = [], True
        for name, a in calls:
            t, kw = tmap.get(name), parse_args(a)
            if t is None or kw is None or ident(name).lower() in banned:
                ok = False
                break
            props = (t.get("parameters") or {}).get("properties") or {}
            for k, v in kw.items():
                if k not in props or not said(v, u, props[k].get("enum")):
                    ok = False
            gt.append({ident(name): {k: [v] for k, v in kw.items()}})
        if not ok:
            continue
        funcs = []
        for t in tools:
            if not isinstance(t, dict) or "name" not in t:
                continue
            p = t.get("parameters") or {"type": "dict", "properties": {}}
            p = {k: v for k, v in p.items() if v is not None}
            funcs.append({"type": "function", "function": {"name": ident(t["name"]), "description": t.get("description", ""),
                                                           "parameters": p}})
        seen.add(u.lower())
        h = int(hashlib.md5(u.encode()).hexdigest(), 16)
        keep.append({"utterance": u, "function": json.dumps(funcs), "time": "", "ground_truth": json.dumps(gt),
                     "n_calls": len(gt), "h": h})
    rng = random.Random(0)
    rng.shuffle(keep)
    multi = [k for k in keep if k["n_calls"] >= 2]
    single = [k for k in keep if k["n_calls"] == 1]
    chosen = multi[: args.n_multi] + single[: args.n_single]
    chosen.sort(key=lambda k: k["h"])
    out = Path(args.out)
    (out / "wav").mkdir(parents=True, exist_ok=True)
    with open(out / "metadata.jsonl", "w") as f:
        for i, k in enumerate(chosen):
            k = {**k, "split": "dev" if i < args.n_dev else "train", "category": "SpeechFC_BFCL_ToolACEkd",
                 "dataset_key": f"toolace_{i}", "index": i, "file_name": f"wav/toolace_{i}.wav"}
            k.pop("h")
            f.write(json.dumps(k) + "\n")
    print(f"kept {len(keep)} ({len(multi)} multi-call, {len(single)} single); wrote {len(chosen)} "
          f"({min(len(multi), args.n_multi)} multi) to {out}, dev {args.n_dev}; banned names {len(banned)}")


def tts(args):
    import numpy as np
    import soundfile as sf
    from kokoro import KPipeline
    from scipy.signal import resample_poly
    out = Path(args.out)
    i, n = map(int, args.shard.split("/"))
    pipe = {"a": KPipeline(lang_code="a"), "b": KPipeline(lang_code="b")}
    items = [json.loads(l) for l in (out / "metadata.jsonl").read_text().splitlines() if l.strip()]
    done = 0
    for it in items:
        if it["index"] % n != i or (out / it["file_name"]).exists():
            continue
        voice = random.Random(it["dataset_key"]).choice(VOICES)
        audio = np.concatenate([r.audio.numpy() for r in pipe[voice[0]](it["utterance"], voice=voice)])
        sf.write(out / it["file_name"], resample_poly(audio, 2, 3).astype(np.float32), 16000)
        done += 1
        if done % 100 == 0:
            print(f"shard {i}/{n}: {done}", flush=True)
    print(f"shard {i}/{n} done: {done}", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["select", "tts"])
    ap.add_argument("--out", default=str(SFC / "SpeechFC_BFCL_ToolACEkd"))
    ap.add_argument("--n-multi", type=int, default=1500)
    ap.add_argument("--n-single", type=int, default=300)
    ap.add_argument("--n-dev", type=int, default=120)
    ap.add_argument("--shard", default="0/1")
    args = ap.parse_args()
    select(args) if args.cmd == "select" else tts(args)
