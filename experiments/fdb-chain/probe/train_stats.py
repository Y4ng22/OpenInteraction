"""What the mappers were trained on, next to FD-Bench v3: per request, length, calls, codes, fillers, self-corrections.

mapper v1 (Matthew, kd-r32-ftd-s1): the request sets of latent-kv-transfer/audio_calib.py rebuilt with its own filters
(Hermes first user turn, 15-300 chars; Glaive-zh, 15-120 chars; no code or markup characters; deduplicated). His Whisper
WER filter on the spoken clips is not reproduced (it drops clips, not requests of a given kind). FineWeb sentences and
LibriSpeech read speech are not requests and are listed by count only.
mapper v2 (ours): the right teacher records of DelegationSet train (teacher/) and the spelled-code items (teacher-codes/).
FD-Bench v3: the 92 paired items of Table M (route_errors_codes.json), user turns of the scenario.
"""
import glob, json, re, statistics
from datasets import load_dataset

UNSPEAKABLE = re.compile(r"[{}\[\]<>\n|#*_=\\]")
CODE = re.compile(r"(?<![A-Za-z0-9-])(?=[A-Za-z0-9-]*\d)(?=[A-Za-z0-9-]*[A-Z])[A-Za-z0-9]+(?:-[A-Za-z0-9]+)*(?![A-Za-z0-9-])")
FILLER = re.compile(r"\b(um+|uh+|hmm+|erm|er|uh-huh|you know|i mean|like,)\b", re.I)
CORRECT = re.compile(r"\b(wait|actually|no,|sorry|scratch that|i meant|never mind|instead)\b", re.I)


def hermes():
    for config in ["glaive_func_calling", "func_calling_singleturn"]:
        for row in load_dataset("NousResearch/hermes-function-calling-v1", config, split="train"):
            turns = row["conversations"]
            if [t["from"] for t in turns[:3]] == ["system", "human", "gpt"] and json.loads(row["tools"] or "null"):
                yield turns[1]["value"], turns[2]["value"].count("<tool_call>")


def glaive_zh():
    import ast
    for row in load_dataset("llamafactory/glaive_toolcall_zh", split="train"):
        turns = row["conversations"]
        turns = ast.literal_eval(turns) if isinstance(turns, str) else turns
        if len(turns) < 2 or turns[0]["from"] != "human" or not json.loads(row["tools"] or "null"):
            continue
        yield turns[0]["value"], 1 if turns[1]["from"] == "function_call" else 0


def filt(gen, max_len):
    out, seen = [], set()
    for user, calls in gen:
        user = user.strip()
        if 15 <= len(user) <= max_len and not UNSPEAKABLE.search(user) and user not in seen:
            seen.add(user); out.append((user, calls))
    return out


def row(name, items, zh=False):
    n = len(items)
    length = [len(u) if zh else len(u.split()) for u, _ in items]
    calls = [c for _, c in items]
    pct = lambda k: f"{100 * k / n:.0f}%"
    return {"set": name, "n": n, "len_median": statistics.median(length), "len_p90": sorted(length)[int(0.9 * n)],
            "unit": "chars" if zh else "words",
            "calls0": pct(sum(c == 0 for c in calls)), "calls1": pct(sum(c == 1 for c in calls)), "calls2+": pct(sum(c >= 2 for c in calls)),
            "codes": pct(sum(bool(CODE.search(u)) for u, _ in items)), "fillers": pct(sum(bool(FILLER.search(u)) for u, _ in items)),
            "corrections": pct(sum(bool(CORRECT.search(u)) for u, _ in items))}


rows = [row("v1: audio-hermes", filt(hermes(), 300)), row("v1: audio-glaive-zh", filt(glaive_zh(), 120), zh=True)]

T = "/local/data/xy2764/mapper-ft/"
def teacher(d, split="train"):
    out = {}
    for f in glob.glob(T + d + "/teacher_*.jsonl"):
        for r in map(json.loads, open(f)):
            if r.get("ok") and r.get("split") == split:
                out[r["key"]] = (r["user_text"], len(r.get("needed") or []))
    return list(out.values())
rows.append(row("v2: DelegationSet train", teacher("teacher")))
rows.append(row("v2: spelled-code items", teacher("teacher-codes")))

it = json.load(open("/local/data/xy2764/fdb-latent/probe/route_errors_codes.json"))["items"]
fdb = [(r["transcript"], len(r["expected"])) for r in it]
r = row("FD-Bench v3 (92 paired)", fdb)
secs = sorted(x["rows_len"] / 10 for x in it)
r["seconds_median"] = statistics.median(secs); r["spelled_codes"] = f"{100 * sum(x['spelled'] for x in it) / len(it):.0f}%"
r["rollback"] = f"{100 * sum(x['rollback'] for x in it) / len(it):.0f}%"
rows.append(r)
for x in rows:
    print(json.dumps(x, ensure_ascii=False))
