"""Sender rows of DelegationSet requests, taken as the live FD-Bench latent route takes them.

The post-trained frontend (MiniCPM-o 4.5 + ft_short, greedy, the allowed-token list) in the duplex loop with the
deployed split prompt: SYSTEM + the frontend's own tools from --configs (build_configs.py: the item's own tools for
handoff/split items, minus the tools the calls use for call items) + spawn_thinking. The request's audio is streamed one unit a second; after each unit's prefill the frontend decodes as
it would live. Rows = the audio positions of every request unit (the <unit> token skipped), RoPE removed from the keys,
as fdb_latent_vllm.AudioRows with --rows-until request-end: keys and values [36, 8, n, 128] bf16.

Writes <out>/<id>.pt {keys, values, id} and <out>/meta.jsonl (units, rows, what the frontend said).

    python collect_rows.py --src <MiniCPM-o> --lora <ft_short> --allow allowed_banned_ids_v4.json --ids ids.txt \
        --shard 0/2 --out rows/
"""
import argparse
import json
import sys
from pathlib import Path

import librosa
import numpy as np
import torch

import os
DUPLEX = Path(os.environ.get("DUPLEX_CODE", "/local/data/xy2764/delegation-train/duplex"))
sys.path.insert(0, str(DUPLEX))
from build_sequences import SR, system_prompt  # noqa: E402
from duplex_test import merge_lora, prepare  # noqa: E402

DT = Path(os.environ.get("DT_ROOT", "/local/data/xy2764/delegation-train"))
SENDER_LAYERS, HEAD_DIM, ROPE_THETA = 36, 128, 1_000_000.0


def rotate(keys, positions, sign=1):
    inv_freq = 1.0 / (ROPE_THETA ** (torch.arange(0, HEAD_DIM, 2, dtype=torch.float64) / HEAD_DIM))
    ang = positions.to(torch.float64)[:, None] * inv_freq[None, :]
    ang = torch.cat((ang, ang), dim=-1)
    cos, sin = ang.cos().float().to(keys.device), ang.sin().float().to(keys.device)
    k = keys.float()
    h = k.shape[-1] // 2
    return k * cos + torch.cat((-k[..., h:], k[..., :h]), dim=-1) * sin * sign


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", type=Path, required=True)
    ap.add_argument("--lora", type=Path, required=True)
    ap.add_argument("--allow", type=Path, required=True)
    ap.add_argument("--ids", type=Path, required=True)
    ap.add_argument("--configs", type=Path, required=True)
    ap.add_argument("--shard", default="0/1")
    ap.add_argument("--max-mem-gib", type=int, default=14)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    from transformers import AutoModel, AutoTokenizer
    model = AutoModel.from_pretrained(args.src, trust_remote_code=True, attn_implementation="sdpa", torch_dtype=torch.bfloat16,
                                      init_vision=False, init_audio=True, init_tts=True, device_map="sequential",
                                      max_memory={g: f"{args.max_mem_gib}GiB" for g in range(torch.cuda.device_count())}).eval()
    tok = AutoTokenizer.from_pretrained(args.src, trust_remote_code=True)
    merge_lora(model.llm, args.lora)
    model.init_tts = lambda *a, **k: None
    duplex = model.as_duplex(generate_audio=False)
    allow = set(json.loads(args.allow.read_text()))
    duplex.decoder.forbidden_token_ids[:] = [i for i in duplex.decoder.forbidden_token_ids if i not in allow]

    gold = {x["id"]: x for x in map(json.loads, Path(os.environ.get("FINAL", DT / "check/fixround4/merged/delegation_v4.jsonl")).read_text().splitlines())}
    tools = {t["id"]: t for t in map(json.loads, (DT / "data/tools_split.jsonl").read_text().splitlines())}
    wavs = {}
    for p in sorted((DT / "duplex_full").glob("manifest_*.jsonl")) + sorted((DT / "duplex_full/new").glob("manifest_*.jsonl")) + sorted(Path("/").glob(os.environ.get("EXTRA_MANIFESTS", "nonexistent-xyz").lstrip("/"))):
        for m in map(json.loads, p.read_text().splitlines()):
            w = m["wavs"][0]["path"]
            wavs[m["id"]] = (p.parent / w).resolve() if not w.startswith("/") else Path(w)
    cfg = {c.get("key", c["id"]): c for c in map(json.loads, args.configs.read_text().splitlines())}  # key: id or id~all
    ids = [i for i in args.ids.read_text().split() if i in cfg]
    k, n = map(int, args.shard.split("/"))
    ids = ids[k::n]
    args.out.mkdir(parents=True, exist_ok=True)
    meta = args.out / f"meta_{k}.jsonl"
    todo = [i for i in ids if not (args.out / f"{i}.pt").exists()]
    print(f"{len(todo)} of {len(ids)} to do; {sum(cfg[i]['id'] not in wavs for i in todo)} without audio", flush=True)
    for iid in todo:
        if cfg[iid]["id"] not in wavs:
            continue
        x = dict(gold[cfg[iid]["id"]], frontend_tools=cfg[iid]["frontend_tools"])
        torch.manual_seed(0)
        prepare(duplex, system_prompt(x, tools))
        duplex.model.audio_past_key_values = None
        speech, _ = librosa.load(str(wavs[cfg[iid]["id"]]), sr=SR, mono=True)
        n_units = int(np.ceil(len(speech) / SR))
        ranges, said = [], []
        for t in range(n_units):
            chunk = np.pad(speech[t * SR:(t + 1) * SR], (0, SR - len(speech[t * SR:(t + 1) * SR]))).astype(np.float32)
            c0 = duplex.decoder.get_cache_length()
            if not duplex.streaming_prefill(audio_waveform=chunk)["success"]:
                continue
            ranges.append((c0 + 1, duplex.decoder.get_cache_length()))
            before = len(duplex.res_ids)
            out = duplex.streaming_generate(decode_mode="greedy")
            said.append(tok.decode(duplex.res_ids[before:], skip_special_tokens=False) if not out["is_listen"] else "")
        assert getattr(duplex.decoder, "_position_offset", 0) == 0
        pos = torch.cat([torch.arange(a, b) for a, b in ranges])
        cache = duplex.decoder.cache
        keys, values = [], []
        for l in range(SENDER_LAYERS):
            kk, vv = cache.key_cache[l][0], cache.value_cache[l][0]
            idx = pos.to(kk.device)
            keys.append(rotate(kk[:, idx], pos, sign=-1).to(torch.bfloat16).cpu())
            values.append(vv[:, idx].to(torch.bfloat16).cpu())
        tmp = args.out / f"{iid}.tmp"
        torch.save({"keys": torch.stack(keys), "values": torch.stack(values), "id": iid}, tmp)
        tmp.rename(args.out / f"{iid}.pt")
        with meta.open("a") as f:
            f.write(json.dumps({"id": iid, "units": n_units, "rows": len(pos), "said": said}, ensure_ascii=False) + "\n")
        print(iid, n_units, "units", len(pos), "rows", flush=True)


if __name__ == "__main__":
    main()
