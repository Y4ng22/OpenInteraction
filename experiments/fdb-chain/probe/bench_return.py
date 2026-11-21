"""Frontend side of the return path, timed on the real duplex frontend (MiniCPM-o 4.5 + ft_short, greedy, text only):
replay an FD-Bench item's audio units up to the unit where the backend's result was delivered, then feed the result as
a text unit and time (a) the text prefill, (b) the first decoded token, (c) the unit's decode. Two result forms, each on
a fresh replay: the backend's written reply (what the system feeds now) and the raw tool-result JSON (no backend reply).
Also times a 1 s audio unit's prefill for scale. Writes bench_return.jsonl."""
import json, sys, time
from pathlib import Path

import librosa
import numpy as np
import torch

sys.path.insert(0, "/local/data/xy2764/fdb-latent/code/fdb-chain")
import fdb_duplex as fd  # noqa: E402

SRC = "/local/data/shared/huggingface_cache/hub/models--openbmb--MiniCPM-o-4_5/snapshots/d59117d19ddb8a28a62f1b5f4e3b34ac48d510a4"
LORA = Path("/local/data/xy2764/delegation-train/duplex/runs/ft_short")
ALLOW = Path("/local/data/xy2764/delegation-train/duplex_full/allowed_banned_ids_v4.json")
DATA = Path("/local/data/xy2764/data/Full-Duplex-Bench/v3/fdb_v3_data_released")
REC = Path("/local/data/xy2764/fdb-latent/results-vllm-name-deleg-codes")
N = int(sys.argv[1]) if len(sys.argv) > 1 else 20

from transformers import AutoModel, AutoTokenizer  # noqa: E402
model = AutoModel.from_pretrained(SRC, trust_remote_code=True, attn_implementation="sdpa", torch_dtype=torch.bfloat16,
                                  init_vision=False, init_audio=True, init_tts=True, device_map="sequential",
                                  max_memory={0: "14GiB", 1: "12GiB"}).eval()
tok = AutoTokenizer.from_pretrained(SRC, trust_remote_code=True)
fd.merge_lora(model.llm, LORA)
model.init_tts = lambda *a, **k: None
duplex = model.as_duplex(generate_audio=False)
allow = set(json.loads(ALLOW.read_text()))
duplex.decoder.forbidden_token_ids[:] = [i for i in duplex.decoder.forbidden_token_ids if i not in allow]
times = []
dec = duplex.decoder.decode
def timed(*a, **kw):
    out = dec(*a, **kw)
    torch.cuda.synchronize()
    times.append(time.perf_counter())
    return out
duplex.decoder.decode = timed
sync = torch.cuda.synchronize

recs = [json.loads(l) for f in sorted(REC.glob("*.jsonl")) for l in open(f)]
recs = [r for r in recs if r["handoffs"] and r["handoffs"][0].get("delivered_t") is not None][:N]
out = open("bench_return.jsonl", "w")
for r in recs:
    h = r["handoffs"][0]
    audio, _ = librosa.load(DATA / r["id"] / "input.wav", sr=fd.SR, mono=True)
    results = [c["result"] for c in r["calls"] if c.get("by") == "backend"]
    forms = {"reply": h["summary"], "json": json.dumps(results[-1] if len(results) == 1 else results, ensure_ascii=False)}
    row = {"id": r["id"], "delivered_t": h["delivered_t"]}
    for name, text in forms.items():
        fd.prepare(duplex, fd.system_for("duplex-delegate"))
        audio_pf = []
        for k in range(h["delivered_t"]):
            chunk = audio[k * fd.SR:(k + 1) * fd.SR]
            sync(); t = time.perf_counter()
            duplex.streaming_prefill(audio_waveform=np.pad(chunk, (0, fd.SR - len(chunk))).astype(np.float32))
            sync(); audio_pf.append(time.perf_counter() - t)
            duplex.streaming_generate(decode_mode="greedy")
        feed = "<tool_response>" + text + "</tool_response>"
        n_in = len(tok.encode(feed, add_special_tokens=False))
        sync(); t0 = time.perf_counter()
        duplex.streaming_prefill(text_list=[feed])
        sync(); t1 = time.perf_counter()
        times.clear(); before = len(duplex.res_ids)
        duplex.streaming_generate(decode_mode="greedy")
        sync(); t2 = time.perf_counter()
        ids = duplex.res_ids[before:]
        row[name] = {"in_tokens": n_in, "prefill_s": round(t1 - t0, 4), "first_token_s": round(times[0] - t1, 4) if times else None,
                     "unit_decode_s": round(t2 - t1, 4), "out_tokens": len(ids),
                     "said": tok.decode(ids, skip_special_tokens=False)}
        # one more unit, to see how the answer continues
        chunk = audio[h["delivered_t"] * fd.SR:(h["delivered_t"] + 1) * fd.SR]
        duplex.streaming_prefill(audio_waveform=np.pad(chunk, (0, fd.SR - len(chunk))).astype(np.float32))
        before = len(duplex.res_ids); duplex.streaming_generate(decode_mode="greedy")
        row[name]["said_next"] = tok.decode(duplex.res_ids[before:], skip_special_tokens=False)
        row["audio_prefill_s"] = round(float(np.median(audio_pf)), 4)
    out.write(json.dumps(row) + "\n"); out.flush()
    print(r["id"], {k: (v["in_tokens"], v["prefill_s"], v["first_token_s"]) for k, v in row.items() if isinstance(v, dict)}, flush=True)
