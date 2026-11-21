"""Robust-speech round: re-speak right teacher items as a person would say them (fillers, a repeated word, pauses,
another voice, another speed, background noise), so the mapper sees human-like requests instead of clean TTS only.

Nothing comes from FD-Bench: the fillers are a fixed generic list, and the items, gold calls and teacher records are
DelegationSet's (round 1 replay pool and the spelled-code round). Each new item <id>-rb keeps its base item's gold
calls, tools and teacher record (the teacher still reads the clean text), so only the speech changes.

Fillers go only between two plain words (no digit, no hyphen on either side), so codes, numbers and spelled ids are
spoken exactly as before.

Writes to --out: tts_rb.jsonl (id, text, voice, speed, seed), configs_rb.jsonl, keys_rb.txt, final_rb.jsonl,
teacher_rb.jsonl (records with key/id renamed), base_rb.json (new key -> base key).

    python gen_rb.py --train 2000 --dev 150 --out rb
"""
import argparse, json, random, re
from pathlib import Path

B = Path("/local/data/xy2764/mapper-ft")
DT = Path("/local/data/xy2764/delegation-train")
FILLERS = ["um,", "uh,", "like,", "you know,", "I mean,", "so,", "hmm,", "uh, well,"]
LEADS = ["Um,", "Uh,", "So, um,", "Okay, so", "Hmm,", "Yeah, so,", "Hi, um,"]
PLAIN = re.compile(r"^[A-Za-z']+[,.?!]?$")
VOICES = ["af_heart", "af_bella", "af_nicole", "af_sarah", "af_sky", "af_aoede", "af_kore", "am_adam", "am_michael",
          "am_fenrir", "am_puck", "am_echo", "bf_emma", "bf_isabella", "bf_alice", "bm_george", "bm_lewis", "bm_daniel"]


def disfluent(text, rng):
    w = text.split()
    out = []
    if rng.random() < 0.6:
        out.append(rng.choice(LEADS))
    n_ins = 0
    for i, x in enumerate(w):
        out.append(x)
        nxt = w[i + 1] if i + 1 < len(w) else None
        if nxt is None:
            break
        ok = PLAIN.match(x) and PLAIN.match(nxt) and not x.endswith((".", "?", "!"))
        if ok and rng.random() < 0.10:
            out.append(rng.choice(FILLERS)); n_ins += 1
        elif ok and rng.random() < 0.04 and nxt[-1].isalpha():
            out.append(nxt)  # "the the"
    if n_ins == 0 and len(out) < 4:
        out.insert(0, "Um,")
    return " ".join(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", type=int, default=2000)
    ap.add_argument("--dev", type=int, default=150)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    rng = random.Random(args.seed)

    teach = {}
    for f in [B / "teacher-mix/teacher_orig.jsonl", B / "teacher-mix/teacher_codes.jsonl"]:
        for r in map(json.loads, f.read_text().splitlines()):
            if r["ok"]:
                teach[r["key"]] = r
    cfg = {}
    for f in [B / "configs_all.jsonl", B / "codes/configs_codes.jsonl"]:
        for c in map(json.loads, f.read_text().splitlines()):
            cfg[c.get("key", c["id"])] = c
    man = {}
    for p in sorted((DT / "duplex_full").glob("manifest_*.jsonl")) + sorted((DT / "duplex_full/new").glob("manifest_*.jsonl")) + sorted((B / "codes").glob("manifest_codes_*.jsonl")):
        for m in map(json.loads, p.read_text().splitlines()):
            man[m["id"]] = m
    gold = {}
    for f in [DT / "check/fixround4/merged/delegation_v4.jsonl", B / "codes/final_with_codes.jsonl"]:
        for x in map(json.loads, f.read_text().splitlines()):
            gold[x["id"]] = x

    def usable(k):
        c = cfg.get(k)
        if not c or c["id"] not in man or c["id"] not in gold:
            return False
        m = man[c["id"]]
        return len(m["wavs"]) == 1 and not m["wavs"][0].get("context")

    by_split = {"train": [], "dev": []}
    for k, r in sorted(teach.items()):
        if r["split"] in by_split and usable(k):
            by_split[r["split"]].append(k)
    pick = sorted(rng.sample(by_split["train"], min(args.train, len(by_split["train"])))) + \
        sorted(rng.sample(by_split["dev"], min(args.dev, len(by_split["dev"]))))
    print(f"usable right records: train {len(by_split['train'])}, dev {len(by_split['dev'])}; picked {len(pick)}")

    args.out.mkdir(parents=True, exist_ok=True)
    tts, cfgs, finals, recs, base, seen = [], [], [], [], {}, set()
    for k in pick:
        c = cfg[k]; i = c["id"]; ni = i + "-rb"; nk = k.replace(i, ni, 1)
        r = random.Random(nk)
        if ni not in seen:
            seen.add(ni)
            tts.append({"id": ni, "text": disfluent(man[i]["wavs"][0]["text"], r), "voice": r.choice(VOICES),
                        "speed": round(r.uniform(0.85, 1.15), 2), "seed": r.randrange(1 << 30)})
            finals.append(dict(gold[i], id=ni))
        cfgs.append(dict(c, key=nk, id=ni))
        recs.append(dict(teach[k], key=nk, id=ni, base_key=k))
        base[nk] = k
    w = lambda name, rows: (args.out / name).write_text("".join(json.dumps(x, ensure_ascii=False) + "\n" for x in rows))
    w("tts_rb.jsonl", tts); w("configs_rb.jsonl", cfgs); w("final_rb.jsonl", finals); w("teacher_rb.jsonl", recs)
    (args.out / "keys_rb.txt").write_text("\n".join(x["key"] for x in cfgs) + "\n")
    (args.out / "base_rb.json").write_text(json.dumps(base))
    print(f"{len(tts)} speech items, {len(cfgs)} keys -> {args.out}")
    for x in tts[:5]:
        print(" ", x["voice"], x["speed"], x["text"])


if __name__ == "__main__":
    main()
