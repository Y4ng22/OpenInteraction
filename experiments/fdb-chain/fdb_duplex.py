"""FDB-v3 in full duplex: the trained duplex frontend (MiniCPM-o 4.5 + LoRA) streams each recording second by
second, and its tool calls run while the stream goes on.

Each FDB-v3 recording (input.wav, the user's request followed by room noise) is fed in one-second units through
MiniCPMODuplex (streaming_prefill / streaming_generate, greedy, text only), with the training system prompt of
delegation-train/duplex (build_sequences.SYSTEM) and the variant's frontend tools. Tool calls are cut out of the
text stream before TTS (duplex_test.intercept). A call to one of the frontend's own FDB tools runs at once on
FDB-v3's mock APIs and its result comes back as a text unit in the next second. spawn_thinking runs the backend
(Qwen3-14B with all 12 FDB tools, run_chain.run_backend); its summary comes back as a text unit once the backend's
wall-clock time has passed in stream seconds, while the stream goes on. Results use the training layout:
<tool_response>...</tool_response> as their own unit.

Variants (the backend always holds all 12 FDB tools):
  duplex-delegate  the frontend holds only spawn_thinking
  duplex-split     the frontend holds the FDB tools at or under 0.5 s in FDB-v3's latency profiles (10 of 12) and
                   spawn_thinking; it decides itself what to call and what to hand off
  duplex-all       the frontend holds all 12 FDB tools and spawn_thinking

An item ends once the recording has ended, the speech is over, no backend result is pending, and the model has
been quiet for --quiet-s seconds after its last turn; at most --max-s seconds after the end of speech.
Writes records in run_chain.py's layout, so score_chain.py scores them with FDB-v3's own scorer.

    python fdb_duplex.py --variant duplex-delegate --fdb-v3-dir <v3> --data-dir <fdb_v3_data_released> \
        --src <MiniCPM-o-4_5 snapshot> --lora <ft_short> --allow allowed_banned_ids_v4.json \
        --backend-url http://127.0.0.1:8200/v1 --results results-duplex
"""
import argparse
import json
import math
import sys
import time
import traceback
from pathlib import Path

import librosa
import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "delegation-train" / "duplex"))
from build_sequences import SPAWN, SR, SYSTEM  # noqa: E402
from duplex_test import intercept, merge_lora, prepare  # noqa: E402
from fdb_tools import FDB_TOOL_NAMES, FDB_TOOLS, Executor, load_scenarios  # noqa: E402
from run_chain import SHORT_TOOL_NAMES, OpenAIBackend, run_backend, speech_end  # noqa: E402

VARIANTS = {"duplex-delegate": set(), "duplex-split": SHORT_TOOL_NAMES, "duplex-all": set(FDB_TOOL_NAMES)}


def system_for(variant):
    lines = [json.dumps({"name": f["name"], "description": f["description"][:200], "parameters": f["parameters"]},
                        ensure_ascii=False)
             for f in (t["function"] for t in FDB_TOOLS) if f["name"] in VARIANTS[variant]]
    return SYSTEM + "\n".join(lines + [json.dumps(SPAWN)])


def parse(body):
    try:
        obj = json.loads(body.strip())
        args = obj.get("arguments") or {}
        if isinstance(args, str):
            args = json.loads(args)
        return str(obj.get("name") or ""), args if isinstance(args, dict) else {}
    except (ValueError, AttributeError):
        return None


def run_item(item, variant, duplex, tok, backend, executor, args):
    executor.reset()
    torch.manual_seed(0)
    prepare(duplex, system_for(variant))
    audio, end_s = item["audio"], item["speech_end_s"]
    own = VARIANTS[variant]
    units, pending, handoffs, front_calls = [], [], [], []
    n_calls_seen, pos, t, last_turn_end, started = 0, 0, 0, None, time.perf_counter()
    while True:
        due = [p for p in pending if p["due"] <= t]
        if due:  # a result arrives: its own text unit, as in training
            p = due[0]
            pending.remove(p)
            feed, kind = {"text_list": [p["text"]]}, "result"
            p["delivered_t"] = t
        else:
            chunk = audio[pos:pos + SR]
            pos += SR
            feed, kind = {"audio_waveform": np.pad(chunk, (0, SR - len(chunk))).astype(np.float32)}, "audio"
        if not duplex.streaming_prefill(**feed)["success"]:
            t += 1
            continue
        before = len(duplex.res_ids)
        out = duplex.streaming_generate(decode_mode="greedy")
        raw = tok.decode(duplex.res_ids[before:], skip_special_tokens=False)
        units.append({"t": t, "kind": kind, "listen": out["is_listen"], "raw": raw})
        if "<|turn_eos|>" in raw:
            last_turn_end = t

        _, calls = intercept([u["raw"] for u in units])
        for body in calls[n_calls_seen:]:
            if body.endswith("[unclosed]"):
                break
            n_calls_seen += 1
            call = parse(body)
            rec = {"t": t, "body": body, "name": call[0] if call else None}
            front_calls.append(rec)
            if call is None:
                result = {"status": "error", "message": "unreadable tool call"}
                pending.append({"due": t + 1, "text": "<tool_response>" + json.dumps(result) + "</tool_response>"})
            elif call[0] == "spawn_thinking":
                objective = str(call[1].get("objective") or "")
                s0 = time.perf_counter()
                turns, summary = run_backend(backend, objective, item, executor, args.max_back_steps)
                secs = time.perf_counter() - s0
                text = summary if summary is not None else "The backend could not finish the task."
                h = {"objective": objective, "turns": turns, "summary": summary, "seconds": round(secs, 3),
                     "called_t": t, "due": t + 1 + math.ceil(secs),
                     "text": "<tool_response>" + text + "</tool_response>"}
                handoffs.append(h)
                pending.append(h)
            elif call[0] in own:
                result = executor(call[0], call[1], "frontend")
                pending.append({"due": t + 1, "text": "<tool_response>" + json.dumps(result, ensure_ascii=False)
                                + "</tool_response>"})
            else:
                result = {"status": "error", "message": f"Unknown function: {call[0]}"}
                pending.append({"due": t + 1, "text": "<tool_response>" + json.dumps(result) + "</tool_response>"})
        t += 1
        quiet = last_turn_end is not None and t - last_turn_end > args.quiet_s and all(
            not u["raw"].strip() for u in units[-args.quiet_s:])
        if (t >= end_s and not pending and quiet and pos >= end_s * SR) or t >= end_s + args.max_s or \
                len(front_calls) > args.max_calls:
            break

    spoken, _ = intercept([u["raw"] for u in units])
    speak_ts = [u["t"] for u in units if u["raw"].replace("<|turn_eos|>", "").replace("<|tts_bos|>", "").strip()
                and "<tool_call>" not in u["raw"]]
    results = [h for h in handoffs if "delivered_t" in h]
    after_result = [s for s in speak_ts if results and s >= results[-1]["delivered_t"]]
    return {"id": item["id"], "scenario_id": item["scenario"]["id"], "variant": variant,
            "calls": list(executor.log), "frontend": [], "harness_calls": [],
            "handoffs": [{k: v for k, v in h.items() if k != "text"} for h in handoffs],
            "frontend_calls": front_calls, "units": units, "spoken": spoken.replace("<|turn_eos|>", " ").strip(),
            "speech_end_s": end_s, "first_speech_t": speak_ts[0] if speak_ts else None,
            "first_call_t": front_calls[0]["t"] if front_calls else None,
            "answer_after_result_t": after_result[0] if after_result else None,
            "stream_s": t, "wall_s": round(time.perf_counter() - started, 1)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", choices=sorted(VARIANTS), required=True)
    ap.add_argument("--fdb-v3-dir", type=Path, required=True)
    ap.add_argument("--data-dir", type=Path, required=True)
    ap.add_argument("--src", type=Path, required=True)
    ap.add_argument("--lora", type=Path)
    ap.add_argument("--allow", type=Path, required=True, help="allowed_banned_ids_v4.json")
    ap.add_argument("--backend-url", default="http://127.0.0.1:8200/v1")
    ap.add_argument("--backend-model", default="qwen3-14b")
    ap.add_argument("--backend-max-tokens", type=int, default=1024)
    ap.add_argument("--max-back-steps", type=int, default=6)
    ap.add_argument("--quiet-s", type=int, default=3)
    ap.add_argument("--max-s", type=int, default=40)
    ap.add_argument("--max-calls", type=int, default=6)
    ap.add_argument("--max-mem-gib", type=int, default=60)
    ap.add_argument("--ids", nargs="+")
    ap.add_argument("--limit", type=int)
    ap.add_argument("--results", type=Path, default=HERE / "results-duplex")
    args = ap.parse_args()

    from transformers import AutoModel, AutoTokenizer
    model = AutoModel.from_pretrained(args.src, trust_remote_code=True, attn_implementation="sdpa", torch_dtype=torch.bfloat16,
                                      init_vision=False, init_audio=True, init_tts=True, device_map="auto",
                                      max_memory={g: f"{args.max_mem_gib}GiB" for g in range(torch.cuda.device_count())}).eval()
    tok = AutoTokenizer.from_pretrained(args.src, trust_remote_code=True)
    if args.lora:
        merge_lora(model.llm, args.lora)
    model.init_tts = lambda *a, **k: None
    duplex = model.as_duplex(generate_audio=False)
    allow = set(json.loads(args.allow.read_text()))
    duplex.decoder.forbidden_token_ids[:] = [i for i in duplex.decoder.forbidden_token_ids if i not in allow]

    scenarios = load_scenarios(args.fdb_v3_dir / "benchmark_data_v2.json")
    items = []
    for d in sorted(p for p in args.data_dir.iterdir() if (p / "metadata.json").exists()):
        meta = json.loads((d / "metadata.json").read_text(encoding="utf-8"))
        audio, _ = librosa.load(d / "input.wav", sr=SR, mono=True)
        items.append({"id": d.name, "scenario": scenarios.get(meta["id"], meta), "audio": audio,
                      "speech_end_s": speech_end(audio)})
    if args.ids:
        items = [it for it in items if it["id"] in set(args.ids)]
    items = items[:args.limit]

    executor = Executor(args.fdb_v3_dir)
    backend = OpenAIBackend(args.backend_url, args.backend_model, args.backend_max_tokens)
    name = args.variant + ("" if args.lora else "-untrained")
    args.results.mkdir(parents=True, exist_ok=True)
    out_file = args.results / f"{name}.jsonl"
    done = {json.loads(l)["id"] for l in out_file.read_text(encoding="utf-8").splitlines() if l.strip()} \
        if out_file.exists() else set()
    with out_file.open("a", encoding="utf-8") as f:
        for item in items:
            if item["id"] in done:
                continue
            try:
                r = run_item(item, args.variant, duplex, tok, backend, executor, args)
            except Exception as e:
                traceback.print_exc()
                r = {"id": item["id"], "scenario_id": item["scenario"]["id"], "variant": args.variant,
                     "calls": list(executor.log), "error": f"{type(e).__name__}: {e}"}
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
            f.flush()
            print(f"[{item['id']}] front={[c['name'] for c in r.get('frontend_calls', [])]} "
                  f"fdb={[(c['function'], c['by']) for c in r.get('calls', [])]} "
                  f"said={r.get('spoken', '')[:120]!r} t={r.get('stream_s')} wall={r.get('wall_s')}", flush=True)
    print(f"wrote {out_file}")


if __name__ == "__main__":
    main()
