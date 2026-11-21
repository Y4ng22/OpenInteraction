"""Per-item tool configuration for mapper retraining, in the deployed split setup (the frontend always holds tools).

  handoff / split items (orig): the frontend holds the item's own frontend tools (+ spawn_thinking); the backend's job is
      the item's backend_calls (a split item's own frontend calls are the frontend's).
  call items (flip, as probe_v2 / router): the frontend loses the tools the item's calls use, so those calls go to the
      backend.
  split items also as <id>~all: the frontend keeps its other tools but loses the ones its own calls use, so the backend
      does the whole request (2 calls): more multi-call backend jobs.
Backend tool list: the tools the backend's job needs, plus hard decoys up to 10-14 in all: train-split tools of the same
domain as a needed tool, ranked by TF-IDF similarity of name + description to it (near misses, as FD-Bench's
search_flights / book_flight / update_search_filter), sampled from each needed tool's 30 nearest; never a tool the frontend
holds. With --backend-all (the deployed choice) the backend also holds every tool the frontend holds: it is the full
agent, and only the frontend is limited. Seeded by item id.

Writes configs.jsonl: {key (id or id~all), id, split, target, frontend_tools: [ids], backend_tools: [ids, shuffled],
needed: [names, one per call]}.

    python build_configs.py --final delegation_v4.jsonl --tools tools_split.jsonl --ids ids.txt --out configs.jsonl
"""
import argparse
import json
import random
from collections import defaultdict
from pathlib import Path

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer


def main():
    ap = argparse.ArgumentParser()
    for a in ("final", "tools", "ids", "out"):
        ap.add_argument("--" + a, type=Path, required=True)
    ap.add_argument("--near", type=int, default=30)
    ap.add_argument("--backend-all", action="store_true", help="the backend also holds the frontend's tools")
    args = ap.parse_args()
    tools = {t["id"]: t for t in map(json.loads, args.tools.read_text().splitlines())}
    pool = sorted(i for i, t in tools.items() if t["split"] == "train")
    text = [f"{tools[i]['name']} {tools[i]['name']} {tools[i]['description'][:300]}" for i in pool]
    vec = TfidfVectorizer(token_pattern=r"[A-Za-z][a-z]+|[A-Z]+(?![a-z])", lowercase=True, sublinear_tf=True).fit(text)
    M = vec.transform(text)
    row = {i: k for k, i in enumerate(pool)}
    by_dom = defaultdict(list)
    for i in pool:
        by_dom[tools[i]["domain"]].append(i)
    dom_idx = {d: np.array([row[i] for i in v]) for d, v in by_dom.items()}
    gold = {x["id"]: x for x in map(json.loads, args.final.read_text().splitlines())}
    out, stats = [], defaultdict(int)
    keys = []
    for iid in args.ids.read_text().split():
        keys.append(iid)
        if gold[iid]["target"] == "split":
            keys.append(iid + "~all")
    for key in keys:
        iid = key.split("~")[0]
        x = gold[iid]
        rng = random.Random(f"cfg-{key}")
        ev = next(e for e in x["events"] if e["role"] == "assistant" and not e.get("context"))
        own = list(dict.fromkeys(x["frontend_tools"] + x["backend_tools"]))
        by_name = {tools[i]["name"]: i for i in own if i in tools}
        if x["target"] == "call" or key.endswith("~all"):
            calls = (ev.get("calls") or []) + ((ev.get("backend_calls") or []) if key.endswith("~all") else [])
            used = {c["name"] for c in ev.get("calls") or []}
            front = [i for i in x["frontend_tools"] if tools.get(i, {}).get("name") not in used]
        else:
            calls = ev.get("backend_calls") or []
            front = list(x["frontend_tools"])
        needed = sorted(c["name"] for c in calls)
        names = set(needed)
        need_ids = [by_name[n] for n in sorted(names) if n in by_name]
        if not names or len(need_ids) != len(names):
            stats["skipped"] += 1
            continue
        taken = set(front) | set(need_ids)
        target_n = rng.randint(10, 14)
        cands = []
        for i in need_ids:
            t = tools[i]
            q = vec.transform([f"{t['name']} {t['name']} {t['description'][:300]}"])
            idx = dom_idx.get(t["domain"], np.arange(len(pool)))  # a dev tool whose domain has no train tool: whole pool
            sim = (M[idx] @ q.T).toarray().ravel()
            near = [pool[idx[j]] for j in np.argsort(-sim)[: args.near + 5] if pool[idx[j]] not in taken][: args.near]
            cands.append(near)
        decoys = []
        while len(need_ids) + len(decoys) < target_n and any(cands):
            for c in cands:
                if c and len(need_ids) + len(decoys) < target_n:
                    d = c.pop(rng.randrange(len(c)))
                    if d not in decoys and d not in taken:
                        decoys.append(d)
        back = need_ids + decoys
        if args.backend_all:
            back += [i for i in front if i not in back]
        rng.shuffle(back)
        out.append({"key": key, "id": iid, "split": x["split"], "target": x["target"], "frontend_tools": front,
                    "backend_tools": back, "needed": needed})
        stats[x["split"] + "-" + x["target"] + ("~all" if key.endswith("~all") else "") + f"-{len(needed)}calls"] += 1
    args.out.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in out))
    print(dict(stats))


if __name__ == "__main__":
    main()
