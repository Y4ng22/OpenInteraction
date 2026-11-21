"""Spelled-code variants of DelegationSet items, for the mapper (FD-Bench speaks IDs letter by letter: "D-L-5-5-5" -> DL555).

For every item in --ids whose user turn holds a code-like value (a token of letters and digits with at least one
uppercase letter and one digit, 2-14 characters, hyphens allowed) that also appears in a gold call argument, every such
code is replaced by a fresh random code in FD-Bench's style (V77, DL555, XYZ88, 123ABC, BOB, E772211; digit runs are
common), in the user text, the objective and the call arguments. Written form (teacher text, gold arguments): compact,
no hyphens. Spoken form (TTS input): one character per hyphen-joined piece, "V-7-7", as in FD-Bench's transcripts.

Outputs in --out: delegation_codes.jsonl (new items, id = <id>-code, same split/target/tools), tts_codes.jsonl
({id, text}: the spoken form), ids_codes.txt, final_with_codes.jsonl (--final plus the new items).
"""
import argparse, copy, json, random, re, string
from pathlib import Path

CODE = re.compile(r"(?<![A-Za-z0-9-])(?=[A-Za-z0-9-]*\d)(?=[A-Za-z0-9-]*[A-Z])[A-Za-z0-9]+(?:-[A-Za-z0-9]+)*(?![A-Za-z0-9-])")
ORDINAL = re.compile(r"^\d+(s|st|nd|rd|th|am|pm|AM|PM|K|M|B|GB|MB|TB|D|V|W|mm|cm|km|kg|ml|x)$")
L = [c for c in string.ascii_uppercase]
# real names that look like codes (genes, viruses, formats): keep them
KEEP = {"TP53", "BRCA1", "BRCA2", "H5N1", "H1N1", "H3N2", "PCSK9", "COVID", "COVID19", "CO2", "H2O", "MP3", "MP4", "A1C", "HbA1c", "PM2", "IL6", "IL-6", "CD4", "CD8", "HER2", "EGFR", "KRAS", "APOE4", "G7", "G20", "B12", "D3", "K9", "S3", "EC2", "R2", "Q1", "Q2", "Q3", "Q4", "F1", "4K", "8K", "5G", "4G", "3D", "2D", "TV", "PS5", "MRNA", "N95", "KN95"}


def digits(rng, n):
    """n digits; half the time built from runs (777, 55, 9090) as FD-Bench's IDs often are."""
    if rng.random() < 0.5:
        return "".join(rng.choice("0123456789") for _ in range(n))
    out = ""
    while len(out) < n:
        out += rng.choice("0123456789") * rng.randint(1, 3)
    return out[:n]


def new_code(rng):
    r = rng.random()
    letters = lambda a, b: "".join(rng.choice(L) for _ in range(rng.randint(a, b)))
    if r < 0.40:
        return letters(1, 3) + digits(rng, rng.randint(1, 4))      # V77, DL555, XYZ88, K2
    if r < 0.55:
        return letters(3, 5)                                        # BOB, CAT, DELIV
    if r < 0.65:
        return digits(rng, rng.randint(1, 3)) + letters(1, 3)       # 123ABC
    if r < 0.85:
        return letters(1, 2) + digits(rng, rng.randint(4, 8))       # E772211, P88990011
    return letters(3, 5) + digits(rng, rng.randint(1, 3))           # FAST99, BOB12


def replace_in(obj, table):
    if isinstance(obj, str):
        for a, b in table:
            obj = obj.replace(a, b)
        return obj
    if isinstance(obj, list):
        return [replace_in(v, table) for v in obj]
    if isinstance(obj, dict):
        return {k: replace_in(v, table) for k, v in obj.items()}
    return obj


def arg_strings(obj):
    if isinstance(obj, str):
        yield obj
    elif isinstance(obj, list):
        for v in obj:
            yield from arg_strings(v)
    elif isinstance(obj, dict):
        for v in obj.values():
            yield from arg_strings(v)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--final", type=Path, required=True)
    ap.add_argument("--ids", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--train-variants", type=int, default=2, help="variants per train item (different codes and voice)")
    args = ap.parse_args()
    gold = [json.loads(l) for l in args.final.read_text().splitlines()]
    by_id = {x["id"]: x for x in gold}
    ids = [i for i in args.ids.read_text().split() if i in by_id]
    new, tts, stats = [], [], {"items": 0, "codes": 0}
    for iid in ids:
        x = by_id[iid]
        users = [e for e in x["events"] if e["role"] == "user"]
        if len(users) != 1:
            continue
        ev = next(e for e in x["events"] if e["role"] == "assistant" and not e.get("context"))
        calls = (ev.get("calls") or []) + (ev.get("backend_calls") or [])
        argtext = list(arg_strings([c.get("arguments", {}) for c in calls]))
        text = users[0]["text"]
        codes = []
        for m in CODE.finditer(text):
            c = m.group(0)
            if 2 <= len(c) <= 14 and not ORDINAL.match(c) and c not in KEEP and c not in codes and any(c in s for s in argtext):
                codes.append(c)
        if not codes:
            continue
        for v in range(args.train_variants if x["split"] == "train" else 1):
            make(x, iid, text, codes, v, new, tts, stats)
    write(args, new, tts, stats)


def make(x, iid, text, codes, v, new, tts, stats):
    if True:
        rng = random.Random(f"code-{iid}-{v}")
        table, used = [], set()
        for c in sorted(codes, key=len, reverse=True):  # longer first, so a code inside another is not split
            n = new_code(rng)
            while n in used or n == c:
                n = new_code(rng)
            used.add(n)
            table.append((c, n))
        y = copy.deepcopy(x)
        y["id"] = iid + ("-code" if v == 0 else f"-code{v + 1}")
        y["code_from"] = iid
        y["codes"] = [{"old": a, "new": b} for a, b in table]
        y["events"] = replace_in(y["events"], table)
        spoken = text
        for a, b in table:
            spoken = spoken.replace(a, "-".join(b))
        new.append(y)
        tts.append({"id": y["id"], "text": spoken})
        stats["items"] += 1
        stats["codes"] += len(table)
        stats[x["split"]] = stats.get(x["split"], 0) + 1


def write(args, new, tts, stats):
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "delegation_codes.jsonl").write_text("".join(json.dumps(y, ensure_ascii=False) + "\n" for y in new))
    (args.out / "tts_codes.jsonl").write_text("".join(json.dumps(t, ensure_ascii=False) + "\n" for t in tts))
    (args.out / "ids_codes.txt").write_text("".join(y["id"] + "\n" for y in new))
    (args.out / "final_with_codes.jsonl").write_text(args.final.read_text() + "".join(json.dumps(y, ensure_ascii=False) + "\n" for y in new))
    print(stats)
    for y, t in list(zip(new, tts))[:8]:
        print(y["codes"], "|", t["text"][:140])


if __name__ == "__main__":
    main()
