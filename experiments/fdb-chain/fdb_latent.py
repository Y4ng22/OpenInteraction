"""FDB-v3 in full duplex with a latent handoff: when the duplex frontend calls spawn_thinking, the backend gets the
frontend's own audio KV rows, mapped into Qwen3-14B, with or without the objective.

Same loop as fdb_duplex.py (variant duplex-delegate: the frontend holds only spawn_thinking). The difference is the
backend: Qwen3-14B runs in this process (transformers, greedy), so rows can be spliced into its cache. Its prompt is
run_chain.run_backend's (backend instructions and the 12 FDB tools, then the handoff as the user turn), with the user
turn built per condition:

  text        the objective only (the text handoff, through this same code path)
  rows        [mapped rows] only: Matthew's design, no objective and no ASR
  rows+text   [mapped rows] "\n" objective
  swap        another item's mapped rows only (saved by an earlier run with --save-rows, read with --rows-from)
  swap+text   another item's mapped rows, then this item's objective

Rows, as Matthew's sim_live.py takes them (README of latent-kv-mapper-ms7280): the audio positions of every duplex unit
before the frontend's first speaking unit, in order (the <unit> token skipped; about 10 rows a second), from the
duplex cache with RoPE removed: [36 layers, 8 heads, n, 128]. --rows-until call takes every audio unit up to the call
instead. The mapper is either Matthew's exported folder (W0 + rank-32 correction, kv_mapper_standalone.KVMapper) or a
ridge .pt from latent-kv-transfer/export_map.py. Mapped rows go in at the receiver's positions with RoPE re-applied
(as run_receiver.splice). Later backend steps (after tool results) re-read the same rows.

    python fdb_latent.py --cond rows --fdb-v3-dir <v3> --data-dir <v3>/fdb_v3_data_released --src <MiniCPM-o> \
        --lora <ft_short> --allow allowed_banned_ids_v4.json --receiver <Qwen3-14B snapshot> \
        --map /local/data/shared/latent-kv-mapper-ms7280 --results results-latent --save-rows rows-latent
"""
import argparse
import copy
import json
import random
import sys
import time
import traceback
from pathlib import Path

import librosa
import torch
from transformers import DynamicCache

import fdb_duplex as fd
from fdb_tools import Executor, load_scenarios
from run_chain import speech_end

SENDER_LAYERS, RECEIVER_LAYERS, KV_HEADS, HEAD_DIM, ROPE_THETA = 36, 40, 8, 128, 1_000_000.0
WIDTH = KV_HEADS * HEAD_DIM
PLACEHOLDER = ""  # private-use character marking where the rows go
CONDS = ["text", "rows", "rows+text", "swap", "swap+text"]


def rotate(keys, positions, sign=1):
    """RoPE as in latent-kv-transfer/common.py (rotate_half convention); keys [..., seq, dim], fp32."""
    inv_freq = 1.0 / (ROPE_THETA ** (torch.arange(0, HEAD_DIM, 2, dtype=torch.float64) / HEAD_DIM))
    ang = positions.to(torch.float64)[:, None] * inv_freq[None, :]
    ang = torch.cat((ang, ang), dim=-1)
    cos, sin = ang.cos().float().to(keys.device), ang.sin().float().to(keys.device)
    k = keys.float()
    h = k.shape[-1] // 2
    return k * cos + torch.cat((-k[..., h:], k[..., :h]), dim=-1) * sin * sign


class RidgeMapper:
    """y = (x[:, sources] - mean_x) @ W + mean_y per receiver layer, as fit_map.py applies it."""

    def __init__(self, path, dev):
        m = torch.load(path)
        self.name = m["name"]
        self.cols = [torch.cat([torch.arange(ls * WIDTH, (ls + 1) * WIDTH) for ls in src]).to(dev) for src in m["sources"]]
        self.fits = {kind: [{k: v.to(dev, torch.float32) for k, v in f.items()} for f in m[kind]]
                     for kind in ("keys", "values")}

    def one(self, rows, kind):
        n = rows.shape[2]
        x = rows.permute(2, 0, 1, 3).reshape(n, SENDER_LAYERS * WIDTH).float()
        out = [((x[:, c] - f["mean_x"]) @ f["W"] + f["mean_y"]).to(torch.bfloat16) for c, f in zip(self.cols, self.fits[kind])]
        return torch.stack(out).reshape(RECEIVER_LAYERS, n, KV_HEADS, HEAD_DIM).permute(0, 2, 1, 3)

    def __call__(self, keys, values):
        return self.one(keys, "keys"), self.one(values, "values")


def load_mapper(path, dev):
    if path.is_dir():  # Matthew's export: w0.safetensors, correction.safetensors, kv_mapper_standalone.py
        sys.path.insert(0, str(path))
        from kv_mapper_standalone import KVMapper
        m = KVMapper(path, device=dev)
        m.name = m.cfg["mapper"]
        return m
    return RidgeMapper(path, dev)


class AudioRows:
    """Records which cache positions of the duplex frontend hold audio, and reads them out at a handoff."""

    def __init__(self, duplex, until):
        self.duplex, self.until = duplex, until
        self.reset()
        prefill, generate = duplex.streaming_prefill, duplex.streaming_generate

        def wrapped_prefill(**kw):
            c0 = duplex.decoder.get_cache_length()
            r = prefill(**kw)
            self.last_audio = r["success"] and kw.get("audio_waveform") is not None
            if self.last_audio and not self.frozen:
                self.ranges.append((c0 + 1, duplex.decoder.get_cache_length()))  # skip the <unit> token
            return r

        def wrapped_generate(**kw):
            out = generate(**kw)
            if self.until == "first-speak" and not out["is_listen"] and not self.frozen:
                if self.last_audio and self.ranges:
                    self.ranges.pop()  # the speaking unit itself is not "before the first speaking unit"
                self.frozen = True
            return out
        duplex.streaming_prefill, duplex.streaming_generate = wrapped_prefill, wrapped_generate

    def reset(self):
        self.ranges, self.frozen, self.last_audio = [], False, False

    def read(self, dev):
        assert getattr(self.duplex.decoder, "_position_offset", 0) == 0, "sliding window moved positions"
        pos = torch.cat([torch.arange(a, b) for a, b in self.ranges])
        cache = self.duplex.decoder.cache
        keys, values = [], []
        for l in range(SENDER_LAYERS):
            k, v = cache.key_cache[l][0], cache.value_cache[l][0]  # [heads, seq, dim]
            idx = pos.to(k.device)
            keys.append(rotate(k[:, idx], pos, sign=-1).to(torch.bfloat16).to(dev))
            values.append(v[:, idx].to(torch.bfloat16).to(dev))
        return torch.stack(keys), torch.stack(values)  # [36, 8, n, 128]


class LatentBackend:
    """Qwen3-14B in process. Called as run_chain.run_backend calls OpenAIBackend: (messages, item) -> (text, None, s)."""

    def __init__(self, args, rows, mapper):
        from transformers import AutoModelForCausalLM, AutoTokenizer
        self.model = AutoModelForCausalLM.from_pretrained(
            args.receiver, torch_dtype=torch.bfloat16, attn_implementation="sdpa", device_map="sequential",
            max_memory=parse_mem(args.receiver_mem)).eval()
        self.tok = AutoTokenizer.from_pretrained(args.receiver)
        self.stop = {self.tok.convert_tokens_to_ids("<|im_end|>"), self.tok.eos_token_id}
        self.cond, self.rows, self.mapper, self.max_tokens = args.cond, rows, mapper, args.backend_max_tokens
        self.map_dev, self.save_rows, self.rows_from = args.map_device, args.save_rows, args.rows_from
        self.start_item(None, None)

    def start_item(self, item_id, partner):
        self.item_id, self.partner, self.log, self.mapped, self.handoff_n = item_id, partner, [], None, 0

    @torch.inference_mode()
    def forward(self, cache, ids, start):
        dev = self.model.device
        pos = torch.arange(start, start + len(ids), device=dev)
        out = self.model(input_ids=torch.tensor([ids], device=dev), past_key_values=cache,
                         position_ids=pos[None], cache_position=pos, use_cache=True, logits_to_keep=1)
        return out.logits[0, -1]

    def handoff_rows(self):
        """Rows for a new handoff (first backend step): this item's, read now, or the partner's saved ones."""
        s0 = time.perf_counter()
        keys, values = self.rows.read(self.map_dev)
        info = {"rows_item": self.item_id, "rows_len": keys.shape[2], "rows_units": len(self.rows.ranges)}
        if self.save_rows:
            self.save_rows.mkdir(parents=True, exist_ok=True)
            torch.save({"keys": keys.cpu(), "values": values.cpu()}, self.save_rows / f"{self.item_id}-{self.handoff_n}.pt")
        if self.cond.startswith("swap"):
            saved = torch.load(self.rows_from / f"{self.partner}-0.pt")
            keys, values = saved["keys"].to(self.map_dev), saved["values"].to(self.map_dev)
            info.update(rows_item=self.partner, rows_len=keys.shape[2])
        self.mapped = self.mapper(keys, values)
        self.handoff_n += 1
        info["map_s"] = round(time.perf_counter() - s0, 3)
        return info

    @torch.inference_mode()
    def __call__(self, messages, item):
        started = time.perf_counter()
        info = {}
        if self.cond != "text" and len(messages) == 2:  # first step of a handoff
            info = self.handoff_rows()
        msgs = copy.deepcopy(messages)
        if self.cond != "text":
            objective = msgs[1]["content"]
            msgs[1]["content"] = PLACEHOLDER + ("\n" + objective if self.cond.endswith("+text") else "")
        text = self.tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
        cache = DynamicCache()
        if self.cond == "text":
            ids, start = self.tok.encode(text, add_special_tokens=False), 0
        else:
            before, after = text.split(PLACEHOLDER)
            pre = self.tok.encode(before, add_special_tokens=False)
            self.forward(cache, pre, 0)
            keys, values = self.mapped
            positions = torch.arange(len(pre), len(pre) + keys.shape[2])
            for l in range(RECEIVER_LAYERS):
                dev = cache.key_cache[l].device
                k = rotate(keys[l].to(dev), positions).to(torch.bfloat16)
                cache.update(k[None], values[l].to(dev, torch.bfloat16)[None], l)
            ids, start = self.tok.encode(after, add_special_tokens=False), len(pre) + keys.shape[2]
        logits, pos, out = self.forward(cache, ids, start), start + len(ids), []
        for _ in range(self.max_tokens):
            nxt = int(logits.argmax())
            if nxt in self.stop:
                break
            out.append(nxt)
            logits, pos = self.forward(cache, [nxt], pos), pos + 1
        elapsed = time.perf_counter() - started
        self.log.append({**info, "prompt_tokens": start + len(ids), "new_tokens": len(out), "seconds": round(elapsed, 3)})
        return self.tok.decode(out), None, elapsed


def parse_mem(spec):
    """"0:12,1:7" -> {0: "12GiB", 1: "7GiB"}"""
    return {int(g): f"{m}GiB" for g, m in (p.split(":") for p in spec.split(","))}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cond", choices=CONDS, required=True)
    ap.add_argument("--fdb-v3-dir", type=Path, required=True)
    ap.add_argument("--data-dir", type=Path, required=True)
    ap.add_argument("--src", type=Path, required=True)
    ap.add_argument("--lora", type=Path, required=True)
    ap.add_argument("--allow", type=Path, required=True, help="allowed_banned_ids_v4.json")
    ap.add_argument("--receiver", type=Path, required=True, help="Qwen3-14B snapshot")
    ap.add_argument("--map", type=Path, required=True, help="Matthew's mapper folder, or a ridge .pt from export_map.py")
    ap.add_argument("--rows-until", choices=["first-speak", "call"], default="first-speak")
    ap.add_argument("--sender-mem", default="0:60", help="max GiB of the frontend per visible GPU")
    ap.add_argument("--receiver-mem", default="0:60", help="max GiB of Qwen3-14B per visible GPU")
    ap.add_argument("--map-device", default="cuda:0")
    ap.add_argument("--save-rows", type=Path, help="save each handoff's sender rows here (for the swap conditions)")
    ap.add_argument("--rows-from", type=Path, help="saved rows for the swap conditions")
    ap.add_argument("--backend-max-tokens", type=int, default=1024)
    ap.add_argument("--max-back-steps", type=int, default=6)
    ap.add_argument("--quiet-s", type=int, default=3)
    ap.add_argument("--max-s", type=int, default=40)
    ap.add_argument("--max-calls", type=int, default=6)
    ap.add_argument("--ids", nargs="+")
    ap.add_argument("--limit", type=int)
    ap.add_argument("--results", type=Path, required=True)
    ap.add_argument("--tag", default="", help="suffix of the results file name")
    args = ap.parse_args()
    if args.cond.startswith("swap") and not args.rows_from:
        ap.error("swap conditions need --rows-from")

    from transformers import AutoModel, AutoTokenizer
    model = AutoModel.from_pretrained(args.src, trust_remote_code=True, attn_implementation="sdpa", torch_dtype=torch.bfloat16,
                                      init_vision=False, init_audio=True, init_tts=True, device_map="sequential",
                                      max_memory=parse_mem(args.sender_mem)).eval()
    tok = AutoTokenizer.from_pretrained(args.src, trust_remote_code=True)
    fd.merge_lora(model.llm, args.lora)
    model.init_tts = lambda *a, **k: None
    duplex = model.as_duplex(generate_audio=False)
    allow = set(json.loads(args.allow.read_text()))
    duplex.decoder.forbidden_token_ids[:] = [i for i in duplex.decoder.forbidden_token_ids if i not in allow]
    rows = AudioRows(duplex, args.rows_until)
    prepare = fd.prepare

    def prepare_and_reset(d, system):
        rows.reset()
        prepare(d, system)
    fd.prepare = prepare_and_reset

    mapper = load_mapper(args.map, args.map_device)
    backend = LatentBackend(args, rows, mapper)
    print("devices:", {n: str(p.device) for n, p in list(model.named_parameters())[:1]},
          {i: f"{torch.cuda.memory_allocated(i) / 2**30:.1f} GiB" for i in range(torch.cuda.device_count())}, flush=True)

    scenarios = load_scenarios(args.fdb_v3_dir / "benchmark_data_v2.json")
    items = []
    for d in sorted(p for p in args.data_dir.iterdir() if (p / "metadata.json").exists()):
        meta = json.loads((d / "metadata.json").read_text(encoding="utf-8"))
        audio, _ = librosa.load(d / "input.wav", sr=fd.SR, mono=True)
        items.append({"id": d.name, "scenario": scenarios.get(meta["id"], meta), "audio": audio,
                      "speech_end_s": speech_end(audio)})
    # swap conditions: a fixed derangement over the items whose rows were saved
    saved = sorted({p.name.rsplit("-", 1)[0] for p in args.rows_from.glob("*-0.pt")}) if args.rows_from else []
    order = saved[:]
    random.Random(1).shuffle(order)
    partner = {order[i]: order[(i + 1) % len(order)] for i in range(len(order))}
    if args.ids:
        items = [it for it in items if it["id"] in set(args.ids)]
    items = items[:args.limit]

    executor = Executor(args.fdb_v3_dir)
    args.results.mkdir(parents=True, exist_ok=True)
    out_file = args.results / f"latent-{args.cond}{args.tag}.jsonl"
    done = {json.loads(l)["id"] for l in out_file.read_text(encoding="utf-8").splitlines() if l.strip()} \
        if out_file.exists() else set()
    with out_file.open("a", encoding="utf-8") as f:
        for item in items:
            if item["id"] in done:
                continue
            backend.start_item(item["id"], partner.get(item["id"]))
            try:
                r = fd.run_item(item, "duplex-delegate", duplex, tok, backend, executor, args)
            except Exception as e:
                traceback.print_exc()
                torch.cuda.empty_cache()
                r = {"id": item["id"], "scenario_id": item["scenario"]["id"], "variant": "duplex-delegate",
                     "calls": list(executor.log), "error": f"{type(e).__name__}: {e}"}
            r.update({"cond": args.cond, "mapper": mapper.name, "rows_until": args.rows_until,
                      "backend_steps": backend.log})
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
            f.flush()
            print(f"[{item['id']}] front={[c['name'] for c in r.get('frontend_calls', [])]} "
                  f"fdb={[c['function'] for c in r.get('calls', [])]} "
                  f"rows={[(s.get('rows_len'), s.get('rows_units')) for s in backend.log if 'rows_len' in s]} "
                  f"said={r.get('spoken', '')[:100]!r} wall={r.get('wall_s')}", flush=True)
    print(f"wrote {out_file}")


if __name__ == "__main__":
    main()
