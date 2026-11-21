"""Training mix for the spelled-code round: every right spelled-code teacher record plus a random sample of the first
round's right train records (replay), and all dev records of both (validation).

A spelled-code record counts as right only if, besides the teacher's own check (called names == needed names), every
new code appears as a whole token in the teacher's call arguments (so V77, not V-77 or V777).

    python mix_teacher.py --orig teacher --codes teacher-codes --final codes/final_with_codes.jsonl --replay 1500 --out teacher-mix
"""
import argparse, json, random, re
from pathlib import Path

CALL = re.compile(r"<tool_call>\s*(\{.*?\})\s*</tool_call>", re.S)


def load(d):
    recs = {}
    for f in sorted(Path(d).glob("teacher_*.jsonl")):
        for r in map(json.loads, f.read_text().splitlines()):
            recs[r["key"]] = r
    return recs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--orig", type=Path, required=True)
    ap.add_argument("--codes", type=Path, required=True)
    ap.add_argument("--final", type=Path, required=True)
    ap.add_argument("--replay", type=int, default=1500)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    codes = {x["id"]: [c["new"] for c in x["codes"]] for x in map(json.loads, args.final.read_text().splitlines()) if x.get("codes")}
    orig, cod = load(args.orig), load(args.codes)
    n_ok = n_code_bad = 0
    for r in cod.values():
        if not r["ok"]:
            continue
        n_ok += 1
        args_txt = " ".join(m.group(1) for s in r["steps"] for m in CALL.finditer(s["text"]))
        good = all(re.search(r"(?<![A-Za-z0-9-])" + re.escape(c) + r"(?![A-Za-z0-9-])", args_txt) for c in codes[r["id"]])
        if not good:
            r["ok"] = False
            r["code_check"] = False
            n_code_bad += 1
    train_orig = sorted(k for k, r in orig.items() if r["split"] == "train" and r["ok"])
    keep = set(random.Random(args.seed).sample(train_orig, min(args.replay, len(train_orig))))
    keep |= {k for k, r in orig.items() if r["split"] == "dev"}
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "teacher_orig.jsonl").write_text("".join(json.dumps(orig[k]) + "\n" for k in sorted(keep)))
    (args.out / "teacher_codes.jsonl").write_text("".join(json.dumps(r) + "\n" for r in cod.values()))
    ok = lambda R, s: sum(r["ok"] and r["split"] == s for r in R)
    print(f"codes: {len(cod)} records, {n_ok} names right, {n_code_bad} of those dropped by the code check; "
          f"right train {ok(cod.values(), 'train')}, dev {ok(cod.values(), 'dev')}")
    print(f"replay: {len([k for k in keep if orig[k]['split'] == 'train'])} of {len(train_orig)} right train records; dev {ok(orig.values(), 'dev')} right")


if __name__ == "__main__":
    main()
