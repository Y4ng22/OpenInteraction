"""SpeechFCEval BFCL-Single through the FD-Bench live full-duplex latent loop (fdb_latent_vllm.run_item_live), unchanged.

Only the data and the backend's task change; the loop, the frontend, the mapper path, the vLLM connector backend and the ASR
route are fdb_latent_vllm.py's own code, imported, not copied:

  items       SpeechFC_BFCL_Single/metadata.jsonl; --split test = the 478 items Matthew holds out (latent-kv-transfer/
              common.dev_split: random.Random(0).sample(indices, 100) is dev, the rest test), dev = those 100, all = 578.
              speech_end_s = ceil(clip seconds) (sim_live.py's n_speech; the clip has no room-noise tail); after the clip the
              loop feeds zeros, as extract_duplex.py's silence.
  frontend    --frontend delegate (default): fd.system_for("duplex-delegate"), the training SYSTEM + spawn_thinking only, as
              the FD-Bench runs. --frontend forced: Matthew's/Xinzhuo's per-item prompt (SYSTEM + the item's decoys from
              text_handoff/forced.jsonl, descriptions cut to 200 chars, then spawn_thinking) = extract_duplex.forced_prompts.
  backend     system = Qwen3 tool template with the item's own tools (+ "time" if any) = latent-kv-transfer/common.system_prompt;
              user turn per cond, exactly as VllmLatentBackend builds it (rows: rows only; asr: Whisper transcript of all audio
              heard at the handoff; text: the objective). ONE backend step, no tool execution: its raw reply is the prediction
              (sim_live.py's reply). The frontend then gets a neutral <tool_response> so the stream can end.
  encoder     audio history cleared per item (--matt's setting, extract_duplex.py).

    # run (minicpmo env, frontend+mapper on 2 GPUs, connector vLLM up on --url):
    python speechfc_latent_vllm.py run --cond rows --live name --split test --map <mapper dir> --results <dir> --tag -old ...
    # score (any env with tqdm; xlsxwriter is stubbed), on CPU:
    python speechfc_latent_vllm.py score --results <dir> [--ref text-forced=<predict json>] [--split test]
"""
import argparse
import json
import math
import random
import sys
import time
import traceback
import types
from pathlib import Path

CHAIN = Path("/local/data/xy2764/fdb-latent/code/fdb-chain")
DATA = Path("/local/data/xy2764/data/SpeechFCEval/SpeechFC_BFCL_Single")
FORCED = Path("/local/data/shared/delegation-data-xy2764/text_handoff/forced.jsonl")
SCORER = Path("/local/data/xy2764/Fun-Audio-Chat/evaluate/SpeechFCEval")
DATASET = "SpeechFC-BFCL-Single"
TOOLS_PROMPT = """# Tools

You may call one or more functions to assist with the user query.

You are provided with function signatures within <tools></tools> XML tags:
<tools>
{tools}
</tools>

For each function call, return a json object with function name and arguments within <tool_call></tool_call> XML tags:
<tool_call>
{{"name": <function-name>, "arguments": <args-json-object>}}
</tool_call>"""  # = minicpmo_delegate_tool.TOOLS_PROMPT = Matthew's run_speechfc.TOOLS_PROMPT


def load_items(split):
    items = [json.loads(l) for l in (DATA / "metadata.jsonl").read_text().splitlines() if l.strip()]
    if split == "all":
        return items
    dev = set(random.Random(0).sample([it["index"] for it in items], 100))  # common.dev_split, SPLIT_SEED 0, DEV_SIZE 100
    return [it for it in items if (it["index"] in dev) == (split == "dev")]


def backend_system(item):
    """latent-kv-transfer/common.system_prompt."""
    tools = "\n".join(json.dumps(t, ensure_ascii=False) for t in json.loads(item["function"]))
    system = TOOLS_PROMPT.format(tools=tools)
    return system + ("\n\n" + item["time"] if item.get("time") else "")


class NoExecutor:
    """No FDB tools here: the backend's first reply is the answer, nothing is executed."""

    def __init__(self, *a, **k):
        self.log = []

    def reset(self):
        self.log = []

    def __call__(self, name, args, who):
        return {"status": "error", "message": f"Unknown function: {name}"}


def one_step_backend(backend, objective, item, execute, max_steps, messages=None):
    """Replaces run_chain.run_backend: one backend call, its raw text kept (the BFCL prediction)."""
    raw, _, elapsed = backend(messages, item)
    return [{"raw": raw, "latency_s": round(elapsed, 3)}], "The backend has received and completed this request."


def cmd_run(args):
    sys.path.insert(0, str(CHAIN))
    import librosa
    import numpy as np  # noqa: F401
    import torch
    import fdb_duplex as fd
    import fdb_latent_vllm as fl

    fl.Executor = NoExecutor          # speculative jobs build Executor(args.fdb_v3_dir)
    fd.run_backend = one_step_backend  # run_item_live calls fd.run_backend
    front = {"system": None}
    if args.frontend == "forced":
        tools = {t["name"]: t for t in map(json.loads, (FORCED.parent.parent / "tools_split.jsonl").read_text().splitlines())}

        def forced_prompt(x):  # extract_duplex.system_prompt
            lines = [json.dumps({"name": t["name"], "description": t["description"][:200], "parameters": t["parameters"]},
                                ensure_ascii=False) for t in (tools[i] for i in x["frontend_tools"] if i in tools)]
            return fd.SYSTEM + "\n".join(lines + [json.dumps(fd.SPAWN)])
        forced = {x["index"]: forced_prompt(x) for x in map(json.loads, FORCED.read_text().splitlines())}
    delegate_prompt = fd.system_for("duplex-delegate")
    fd.system_for = lambda variant: front["system"]

    from transformers import AutoModel, AutoTokenizer
    model = AutoModel.from_pretrained(args.src, trust_remote_code=True, attn_implementation="sdpa", torch_dtype=torch.bfloat16,
                                      init_vision=False, init_audio=True, init_tts=True, device_map="sequential",
                                      max_memory=fl.parse_mem(args.sender_mem)).eval()
    tok = AutoTokenizer.from_pretrained(args.src, trust_remote_code=True)
    fd.merge_lora(model.llm, args.lora)
    model.init_tts = lambda *a, **k: None
    duplex = model.as_duplex(generate_audio=False)
    allow = set(json.loads(args.allow.read_text()))
    duplex.decoder.forbidden_token_ids[:] = [i for i in duplex.decoder.forbidden_token_ids if i not in allow]
    rows = fl.AudioRows(duplex, args.rows_until)
    clock = fl.TokenClock(duplex, tok)
    prepare = fd.prepare

    def prepare_and_reset(d, system):  # fdb_latent_vllm.main's, with --matt
        rows.reset()
        rows.n_req = getattr(rows, "n_req_next", 0)
        prepare(d, system)
        d.model.audio_past_key_values = None
    fd.prepare = prepare_and_reset

    mapper = fl.load_mapper(args.map, args.map_device)
    backend = fl.VllmLatentBackend(args, rows, mapper)

    items = load_items(args.split)
    if args.indices:
        keep = {int(i) for i in args.indices.split(",")}
        items = [it for it in items if it["index"] in keep]
    items = items[:args.limit]
    args.results.mkdir(parents=True, exist_ok=True)
    out_file = args.results / f"latent-{args.cond}{args.tag}.jsonl"
    done = {json.loads(l)["index"] for l in out_file.read_text().splitlines() if l.strip()} if out_file.exists() else set()
    print(f"{len(items)} items, {len(done)} done; mapper {args.map}; frontend {args.frontend}", flush=True)
    with out_file.open("a") as f:
        for it in items:
            if it["index"] in done:
                continue
            audio, _ = librosa.load(DATA / it["file_name"], sr=fd.SR, mono=True)
            item = {"id": f"bfcl-{it['index']}", "scenario": {"id": it["index"]}, "audio": audio,
                    "speech_end_s": int(math.ceil(len(audio) / fd.SR))}
            front["system"] = forced[it["index"]] if args.frontend == "forced" else delegate_prompt
            system = backend_system(it)
            rows.n_req_next = item["speech_end_s"]
            backend.start_item(item["id"], None, system)
            backend.audio = audio
            try:
                trig = "close" if args.cond in ("text", "rows+text") else args.live
                r = fl.run_item_live(item, duplex, tok, clock, backend, NoExecutor(), args, system, trig)
            except Exception as e:
                traceback.print_exc()
                torch.cuda.empty_cache()
                r = {"error": f"{type(e).__name__}: {e}", "handoffs": []}
            hs = [h for h in r.get("handoffs", []) if h.get("turns")]
            h = hs[0] if hs else None
            req_end = r.get("request_end_s")
            r.update(index=it["index"], cond=args.cond, map=str(args.map), mapper=mapper.name, frontend=args.frontend,
                     rows_until=args.rows_until, live=args.live, backend_steps=backend.log,
                     handed_off=h is not None, predict=h["turns"][0]["raw"] if h else "",
                     latency_s=round(h["done_s"] - req_end, 3) if h and h.get("done_s") is not None and req_end is not None else None)
            r.pop("units", None) if args.drop_units else None
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
            f.flush()
            print(f"[{it['index']}] front={[c['name'] for c in r.get('frontend_calls', [])]} handed_off={r['handed_off']} "
                  f"lat={r['latency_s']} predict={r['predict'][:100]!r} wall={r.get('wall_s')}", flush=True)
    print(f"wrote {out_file}")


def mcnemar_p(b, c):
    """Exact two-sided McNemar on the discordant pairs."""
    n, k = b + c, min(b, c)
    if n == 0:
        return 1.0
    return min(1.0, 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n)


def cmd_score(args):
    sys.modules.setdefault("xlsxwriter", types.ModuleType("xlsxwriter"))  # only the .xlsx table needs it
    sys.path.insert(0, str(SCORER))
    from utils import compute_metrics_bfcl as cmb
    cmb.output_record_table_v1 = lambda *a, **k: None
    meta = {it["index"]: it for it in load_items(args.split)}
    base = args.results / "scored"
    conds = {}
    for p in sorted(args.results.glob("latent-*.jsonl")):
        rows = {r["index"]: r for r in map(json.loads, p.read_text().splitlines()) if r.get("index") in meta}
        conds[p.stem] = {i: {"predict": r.get("predict") or "", "handed_off": r.get("handed_off", False),
                             "latency_s": r.get("latency_s")} for i, r in rows.items()}
    for spec in args.ref:  # name=predict json (JSON lines with index, predict), e.g. Xinzhuo's text handoff
        name, path = spec.split("=", 1)
        rows = [json.loads(l) for l in Path(path).read_text().splitlines() if l.strip()]
        conds[name] = {r["index"]: {"predict": r.get("predict") or "", "handed_off": bool((r.get("predict") or "").strip()),
                                    "latency_s": None} for r in rows if r["index"] in meta}
    ran = [set(rs) for n, rs in conds.items() if n.startswith("latent-")]
    if ran:  # a partial run (--limit): every number is over the items all latent conditions ran
        meta = {i: meta[i] for i in set.intersection(*ran)}
        conds = {n: {i: r for i, r in rs.items() if i in meta} for n, rs in conds.items()}
    ok = {}
    for name, rs in conds.items():
        folder = base / name / DATASET
        folder.mkdir(parents=True, exist_ok=True)
        lines = [json.dumps({**meta[i], "predict": rs[i]["predict"]}, ensure_ascii=False) for i in sorted(rs)]
        (folder / f"predict-{name}-{DATASET}.json").write_text("\n".join(lines) + "\n")
        cmb.compute_metrics_bfcl_v1(name, DATASET, "multiple", str(base) + "/")
        rec = [json.loads(l) for l in (folder / f"record-{name}-{DATASET}.json").read_text().splitlines() if l.strip()]
        ok[name] = {r["index"]: bool(r["valid_flag"]) for r in rec}
    names = list(conds)
    common = set(meta)
    for n in names:
        common &= {i for i, r in conds[n].items() if r["handed_off"]}
    print(f"\n{len(meta)} items ({args.split}); handed off by every condition: {len(common)}")
    print(f"{'condition':<34}{'run':>5}{'handed':>8}{'acc all':>9}{'acc handed':>12}{'acc common':>12}{'med lat s':>11}")
    for n in names:
        rs, o = conds[n], ok[n]
        hand = [i for i in rs if rs[i]["handed_off"]]
        lat = sorted(rs[i]["latency_s"] for i in common if rs[i]["latency_s"] is not None)
        med = f"{lat[len(lat) // 2]:.2f}" if lat else "-"
        print(f"{n:<34}{len(rs):>5}{len(hand):>8}{sum(o.values()) / len(meta):>9.1%}"
              f"{sum(o[i] for i in hand) / max(1, len(hand)):>12.1%}{sum(o[i] for i in common) / max(1, len(common)):>12.1%}{med:>11}")
    if args.vs in ok:
        print(f"\npaired on the {len(common)} common items, against {args.vs} (exact McNemar):")
        for n in names:
            if n == args.vs:
                continue
            b = sum(ok[n][i] and not ok[args.vs][i] for i in common)
            c = sum(ok[args.vs][i] and not ok[n][i] for i in common)
            print(f"  {n:<32} +{b} / -{c}  p = {mcnemar_p(b, c):.3g}")


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--cond", choices=["rows", "rows+text", "text", "asr"], required=True)
    r.add_argument("--live", choices=["first-speak", "open", "name", "close"], default="name")
    r.add_argument("--frontend", choices=["delegate", "forced"], default="delegate")
    r.add_argument("--split", choices=["dev", "test", "all"], default="test")
    r.add_argument("--indices", help="comma-separated item indices (within the split)")
    r.add_argument("--limit", type=int)
    r.add_argument("--rows-until", choices=["first-speak", "call", "request-end"], default="request-end")
    r.add_argument("--src", type=Path, required=True)
    r.add_argument("--lora", type=Path, required=True)
    r.add_argument("--allow", type=Path, required=True)
    r.add_argument("--receiver", type=Path, required=True, help="Qwen3-14B snapshot (tokenizer)")
    r.add_argument("--map", type=Path, required=True)
    r.add_argument("--asr-model", type=Path, default=Path("/local/data/shared/huggingface_cache/hub/models--openai--whisper-large-v3-turbo/snapshots/41f01f3fe87f28c78e2fbf8b568835947dd65ed9"))
    r.add_argument("--sender-mem", default="0:14,1:12")
    r.add_argument("--map-device", default="cuda:1")
    r.add_argument("--url", default="http://127.0.0.1:8202")
    r.add_argument("--client-dir", type=Path, default=Path("/local/data/xy2764/fdb-latent/connector"))
    r.add_argument("--backend-max-tokens", type=int, default=512, help="run_receiver.MAX_NEW_TOKENS")
    r.add_argument("--max-back-steps", type=int, default=1)
    r.add_argument("--quiet-s", type=int, default=3)
    r.add_argument("--max-s", type=int, default=12, help="stream seconds after the clip at most (the backend job is still joined)")
    r.add_argument("--max-calls", type=int, default=6)
    r.add_argument("--probe-checks", type=int, default=1)
    r.add_argument("--save-rows", type=Path)
    r.add_argument("--rows-from", type=Path)
    r.add_argument("--drop-units", action="store_true")
    r.add_argument("--results", type=Path, required=True)
    r.add_argument("--tag", default="")
    s = sub.add_parser("score")
    s.add_argument("--results", type=Path, required=True)
    s.add_argument("--split", choices=["dev", "test", "all"], default="test")
    s.add_argument("--ref", nargs="*", default=[], help="name=predict.json references")
    s.add_argument("--vs", default="latent-asr", help="condition the others are paired against")
    args = ap.parse_args()
    if args.cmd == "run":
        args.cond_live = args.live
        args.probe_log_models = []
        args.fdb_v3_dir = None
    {"run": cmd_run, "score": cmd_score}[args.cmd](args)


if __name__ == "__main__":
    main()
