"""Teacher for continuing the kd-r32-ftd-s1 mapper on DelegationSet (transformers, batched; same recipe as teacher_vllm.py).

Items: the configurations in --configs (build_configs.py; key = id or id~all), DelegationSet train and dev, a single user
turn, so the user turn is exactly the audio the rows come from. Deployed split setup: the frontend holds its own tools;
the backend's job is the config's `needed` calls (one name per call).

Backend prompt: the --matt system prompt (TOOLS_PROMPT only, FD-Bench's backend layout) with the config's backend tools
(the needed tools plus same-domain near-miss decoys, 10-14 in all), then FRONT_NOTE naming the frontend's own tools (the
harness knows them), so the backend does only its part of a mixed request. User turn: the request text. Qwen3-14B, greedy, thinking off; the 20 most likely tokens' log-probabilities at every response token.
Multi-step: each call of a step gets a simulated result (the same model asked for a compact plausible JSON result) as a
tool message, then the backend continues; up to --max-steps. The step with no call keeps only its first --stop-tokens
tokens (the decision to stop). ok = every call parses and the called function names, counted, equal the needed calls
(no call missing, none extra or repeated).

Writes <out>/teacher_<shard>.jsonl: {key, id, split, target, ok, needed, called, user_text, steps: [{head, tail, tokens,
top_ids, top_lp, text}]}; head/tail = the prompt text before and after the user's words (the rows go between them).

    HF_HOME=... python teacher_hf.py --qwen Qwen/Qwen3-14B --final delegation_v4.jsonl --tools tools_split.jsonl \
        --system backend_system_matt.txt --ids ids.txt --shard 0/2 --out teacher/
"""
import argparse
import json
import random
import re
from collections import Counter
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, LogitsProcessor, LogitsProcessorList

PLACEHOLDER = ""
CALL = re.compile(r"<tool_call>\s*(\{.*?\})\s*</tool_call>", re.S)
TOP = 20
FRONT_NOTE = ("\n\nThe voice assistant that talks to the user handles requests for these tools itself: {names}. "
              "Do only the parts of the user's request that need your tools, and ignore the parts it handles.")


def needed_names(x):
    names = set()
    for e in x["events"]:
        if e["role"] == "assistant" and not e.get("context"):
            names |= {c["name"] for c in (e.get("calls") or [])}
            names |= {c["name"] for c in (e.get("backend_calls") or [])}
    return names


def fn(t):
    return {"type": "function", "function": {"name": t["name"], "description": t["description"][:400], "parameters": t["parameters"]}}


class TopK(LogitsProcessor):
    def __init__(self):
        self.steps = []

    def __call__(self, input_ids, scores):
        t = scores.float().log_softmax(-1).topk(TOP, dim=-1)
        self.steps.append((t.values.cpu(), t.indices.cpu()))
        return scores


def main():
    ap = argparse.ArgumentParser()
    for a in ("final", "tools", "system", "configs", "ids", "out"):
        ap.add_argument("--" + a, type=Path, required=True)
    ap.add_argument("--qwen", required=True)
    ap.add_argument("--shard", default="0/1")
    ap.add_argument("--batch", type=int, default=24)
    ap.add_argument("--max-steps", type=int, default=4)
    ap.add_argument("--stop-tokens", type=int, default=8)
    ap.add_argument("--max-new", type=int, default=256)
    ap.add_argument("--limit", type=int)
    ap.add_argument("--reverse", action="store_true", help="take the ids from the end (a helper worker)")
    ap.add_argument("--tag", help="output file teacher_<tag>.jsonl (default: the shard index)")
    ap.add_argument("--chunk", type=int, default=192)
    ap.add_argument("--front-note", choices=["on", "off"], default="on", help="name the frontend's tools in the system prompt")
    ap.add_argument("--front-result", choices=["on", "off", "system", "user"], default="off",
                    help="split items: the frontend's own calls and their (simulated) results reach the backend. on: after the "
                         "user turn, as an assistant turn and tool messages; system: as a note at the end of the system prompt; "
                         "user: as a second user-side message after the request")
    args = ap.parse_args()
    tok = AutoTokenizer.from_pretrained(args.qwen)
    tok.padding_side = "left"
    model = AutoModelForCausalLM.from_pretrained(args.qwen, dtype=torch.bfloat16).cuda().eval()
    stop_ids = [tok.convert_tokens_to_ids("<|im_end|>"), tok.eos_token_id]
    tmpl = args.system.read_text()
    a, b = tmpl.index("<tools>\n") + len("<tools>\n"), tmpl.index("\n</tools>")
    sys_head, sys_tail = tmpl[:a], tmpl[b:]
    tools = {t["id"]: t for t in map(json.loads, args.tools.read_text().splitlines())}
    gold = {x["id"]: x for x in map(json.loads, args.final.read_text().splitlines())}
    cfgs = {c["key"]: c for c in map(json.loads, args.configs.read_text().splitlines())}
    ids = [i for i in args.ids.read_text().split() if i in cfgs]
    k, n = map(int, args.shard.split("/"))
    ids = ids[k::n][: args.limit]
    if args.reverse:
        ids = ids[::-1]
    args.out.mkdir(parents=True, exist_ok=True)
    out_file = args.out / f"teacher_{args.tag or k}.jsonl"

    def done_all():  # every worker's finished items, so workers sharing ids never redo each other's
        return {json.loads(l)["key"] for f in args.out.glob("teacher_*.jsonl") for l in f.read_text().splitlines() if l.strip()}
    done = done_all()
    ids = [i for i in ids if i not in done]
    print(f"{len(ids)} items to do ({len(done)} done)", flush=True)

    @torch.no_grad()
    def generate(prompts, max_new, top):
        """prompts: list of token-id lists. Returns per prompt (tokens incl. the stop token, top_ids, top_lp) or tokens."""
        res = [None] * len(prompts)
        order = sorted(range(len(prompts)), key=lambda i: len(prompts[i]))
        for s in range(0, len(order), args.batch):
            idx = order[s:s + args.batch]
            L = max(len(prompts[i]) for i in idx)
            inp = torch.full((len(idx), L), tok.pad_token_id, dtype=torch.long)
            att = torch.zeros((len(idx), L), dtype=torch.long)
            for r, i in enumerate(idx):
                inp[r, L - len(prompts[i]):] = torch.tensor(prompts[i])
                att[r, L - len(prompts[i]):] = 1
            proc = TopK()
            out = model.generate(input_ids=inp.cuda(), attention_mask=att.cuda(), max_new_tokens=max_new, do_sample=False,
                                 eos_token_id=stop_ids, pad_token_id=tok.pad_token_id,
                                 logits_processor=LogitsProcessorList([proc]) if top else None,
                                 temperature=None, top_p=None, top_k=None)
            gen = out[:, L:].cpu()
            for r, i in enumerate(idx):
                toks = gen[r].tolist()
                end = next((j for j, t in enumerate(toks) if t in stop_ids), None)
                toks = toks[: end + 1] if end is not None else toks
                if top:
                    tv = torch.stack([proc.steps[j][0][r] for j in range(len(toks))]) if toks else torch.zeros(0, TOP)
                    ti = torch.stack([proc.steps[j][1][r] for j in range(len(toks))]) if toks else torch.zeros(0, TOP, dtype=torch.long)
                    res[i] = (toks, ti.tolist(), [[round(v, 4) for v in row] for row in tv.tolist()])
                else:
                    res[i] = toks
        return res

    for c0 in range(0, len(ids), args.chunk):  # chunks, so partial results are saved
        done = done_all()
        chunk = [i for i in ids[c0:c0 + args.chunk] if i not in done]
        if not chunk:
            continue
        st = {}
        for iid in chunk:
            c = cfgs[iid]
            x = gold[c["id"]]
            listed = c["backend_tools"]
            front = [tools[i]["name"] for i in c["frontend_tools"] if i in tools]
            system = sys_head + "\n".join(json.dumps(fn(tools[i]), ensure_ascii=False) for i in listed) + sys_tail
            if front and args.front_note == "on":
                system += FRONT_NOTE.format(names=", ".join(front))
            text = next(e["text"] for e in x["events"] if e["role"] == "user")
            ev = next(e for e in x["events"] if e["role"] == "assistant" and not e.get("context"))
            fcalls = (ev.get("calls") or []) if x["target"] == "split" and "~" not in iid else []
            st[iid] = {"x": x, "cfg": c, "text": text, "fcalls": fcalls, "by_name": {tools[i]["name"]: tools[i] for i in listed}, "parse_ok": True,
                       "msgs": [{"role": "system", "content": system}, {"role": "user", "content": PLACEHOLDER}],
                       "steps": [], "called": [], "active": True}
        def sim_prompt(cl, tool):
            m = [{"role": "system", "content": "You simulate APIs."},
                 {"role": "user", "content": f"Function: {cl.get('name')}\nDescription: {(tool or {}).get('description', '')[:300]}\n"
                                             f"Arguments: {json.dumps(cl.get('arguments', {}), ensure_ascii=False)}\n"
                                             "Reply with only a compact, plausible JSON object for a successful result "
                                             "(ids, names, prices, dates as needed). No explanation."}]
            return tok.apply_chat_template(m, tokenize=True, add_generation_prompt=True, enable_thinking=False)
        if args.front_result != "off":
            pre = [(i, cl) for i in chunk for cl in st[i]["fcalls"]]
            if pre:
                res = generate([sim_prompt(cl, st[i]["by_name"].get(cl["name"])) for i, cl in pre], 160, False)
            if pre and args.front_result in ("system", "user"):
                done_text = {}
                for (i, cl), toks in zip(pre, res):
                    done_text.setdefault(i, []).append(f"{cl['name']}({json.dumps(cl['arguments'], ensure_ascii=False)}) returned "
                                                       + tok.decode(toks).replace("<|im_end|>", "").strip())
                for i, lines in done_text.items():
                    note = ("The voice assistant has already done this part of the request itself: " + "; ".join(lines)
                            + ". Do not repeat it; do the rest of the request.")
                    if args.front_result == "system":
                        st[i]["msgs"][0]["content"] += "\n\n" + note
                    else:
                        st[i]["msgs"].append({"role": "user", "content": "[Voice assistant] " + note})
                pre = []
            if pre:
                for i in chunk:
                    if st[i]["fcalls"]:
                        st[i]["msgs"].append({"role": "assistant", "content": "\n".join(
                            "<tool_call>\n" + json.dumps({"name": cl["name"], "arguments": cl["arguments"]}, ensure_ascii=False) + "\n</tool_call>"
                            for cl in st[i]["fcalls"])})
                for (i, cl), toks in zip(pre, res):
                    st[i]["msgs"].append({"role": "tool", "content": tok.decode(toks).replace("<|im_end|>", "").strip()})
        for step in range(args.max_steps):
            act = [i for i in chunk if st[i]["active"]]
            if not act:
                break
            parts, prompts = {}, []
            for i in act:
                full = tok.apply_chat_template(st[i]["msgs"], tokenize=False, add_generation_prompt=True, enable_thinking=False)
                head, tail = full.split(PLACEHOLDER)
                parts[i] = (head, tail)
                prompts.append(tok.encode(head + st[i]["text"] + tail, add_special_tokens=False))
            outs = generate(prompts, args.max_new, True)
            sims, sim_ref = [], []
            for i, (toks, ti, tv) in zip(act, outs):
                s = st[i]
                resp = tok.decode(toks)
                calls = []
                for m in CALL.finditer(resp):
                    try:
                        calls.append(json.loads(m.group(1)))
                    except json.JSONDecodeError:
                        s["parse_ok"] = False
                keep = len(toks) if calls else min(len(toks), args.stop_tokens)
                s["steps"].append({"head": parts[i][0], "tail": parts[i][1], "tokens": toks[:keep], "top_ids": ti[:keep],
                                   "top_lp": tv[:keep], "text": resp})
                if not calls or not toks or toks[-1] not in stop_ids:
                    s["active"] = False
                    continue
                s["called"] += [cl.get("name") for cl in calls]
                s["msgs"].append({"role": "assistant", "content": resp.replace("<|im_end|>", "").strip()})
                for cl in calls:
                    sims.append(sim_prompt(cl, s["by_name"].get(cl.get("name"))))
                    sim_ref.append(i)
            if sims:
                for i, toks in zip(sim_ref, generate(sims, 160, False)):
                    st[i]["msgs"].append({"role": "tool", "content": tok.decode(toks).replace("<|im_end|>", "").strip()})
        with out_file.open("a") as f:
            for i in chunk:
                s = st[i]
                need = s["cfg"]["needed"]
                last_has_call = bool(s["steps"]) and bool(CALL.search(s["steps"][-1]["text"]))
                ok = s["parse_ok"] and Counter(s["called"]) == Counter(need) and not last_has_call
                f.write(json.dumps({"key": i, "id": s["cfg"]["id"], "split": s["x"]["split"], "target": s["x"]["target"], "ok": ok,
                                    "needed": need, "called": s["called"], "user_text": s["text"],
                                    "front_calls": [cl["name"] for cl in s["fcalls"]],
                                    "recalled_front": sorted({cl["name"] for cl in s["fcalls"]} & set(s["called"])),
                                    "steps": [{k2: v for k2, v in stp.items()} for stp in s["steps"]]}, ensure_ascii=False) + "\n")
        print(f"{c0 + len(chunk)}/{len(ids)} done", flush=True)


if __name__ == "__main__":
    main()
