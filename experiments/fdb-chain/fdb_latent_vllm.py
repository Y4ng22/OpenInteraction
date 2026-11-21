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
  asr         the ASR route (token + transcript, as SALMONN-duo / NVIDIA / MoshiRAG): at the handoff, Whisper
              large-v3-turbo transcribes all the audio the frontend has heard so far (timed inside the backend job, so it
              counts in the latency) and the transcript is the user turn; no rows, no objective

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
import math
import copy
import json
import random
import sys
import time
import traceback
from pathlib import Path

import librosa
import numpy as np
import torch
from transformers import DynamicCache

import fdb_duplex as fd
from fdb_tools import Executor, load_scenarios
from fdb_tools import FDB_TOOLS, tools_block
from run_chain import BACKEND_INSTRUCTIONS, TOOLS_PROMPT, speech_end

SENDER_LAYERS, RECEIVER_LAYERS, KV_HEADS, HEAD_DIM, ROPE_THETA = 36, 40, 8, 128, 1_000_000.0
WIDTH = KV_HEADS * HEAD_DIM
PLACEHOLDER = ""  # private-use character marking where the rows go
CONDS = ["text", "rows", "rows+text", "swap", "swap+text", "asr"]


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
            if kw.get("audio_waveform") is not None:
                self.n_audio += 1
                if self.until == "request-end" and self.n_audio > self.n_req:
                    self.frozen = True  # past the request's last unit
            self.last_audio = r["success"] and kw.get("audio_waveform") is not None
            if self.last_audio and not self.frozen:
                self.ranges.append((c0 + 1, duplex.decoder.get_cache_length()))  # skip the <unit> token
            return r

        def wrapped_generate(**kw):
            out = generate(**kw)
            if self.until == "request-end":
                if self.last_audio and not self.frozen and self.on_unit is not None:
                    self.on_unit(*self.ranges[-1])  # every request unit, spoken over or not (extract_duplex.py)
            elif self.until == "first-speak" and not out["is_listen"] and not self.frozen:
                if self.last_audio and self.ranges:
                    self.ranges.pop()  # the speaking unit itself is not "before the first speaking unit"
                self.frozen = True
            elif self.last_audio and not self.frozen and self.on_unit is not None:
                self.on_unit(*self.ranges[-1])  # streaming: this unit's rows are final, hand them on now
            return out
        duplex.streaming_prefill, duplex.streaming_generate = wrapped_prefill, wrapped_generate
        self.on_unit = None

    def reset(self):
        self.ranges, self.frozen, self.last_audio, self.n_audio = [], False, False, 0
        self.n_req = 0  # request-end mode: audio units of the request (set per item)

    def complete(self):
        return self.until != "request-end" or self.n_audio >= self.n_req

    def read(self, dev, ranges=None):
        assert getattr(self.duplex.decoder, "_position_offset", 0) == 0, "sliding window moved positions"
        pos = torch.cat([torch.arange(a, b) for a, b in (ranges or self.ranges)])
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


class VllmLatentBackend:
    """Qwen3-14B on vLLM with Matthew's latent_kv_connector2 (prefix caching on), his streaming route in the duplex loop:

    - at each item's start the backend prompt before the user's words is stored on the server (off the timed path);
    - while the frontend listens, each audio unit before its first speaking unit is mapped as soon as the unit is final and
      written to /dev/shm (kv_connector_client.RowsServer.write_rows);
    - each backend step is a load request: the stored prompt, the rows in place of the user's words (seeded placeholders),
      then the rest of the conversation as text, decoded greedily by vLLM. Later steps reuse the same rows files.
    text: the same prompt with the objective, one ordinary completion on the same server. The swap conditions map another
    item's saved sender rows at the handoff (not streamed). Same call signature as OpenAIBackend."""

    def __init__(self, args, rows, mapper):
        from transformers import AutoTokenizer
        sys.path.insert(0, str(args.client_dir))
        from kv_connector_client import RowsServer, new_key
        self.srv, self.new_key = RowsServer(args.url, seeded=True), new_key
        self.tok = AutoTokenizer.from_pretrained(args.receiver)
        self.cond, self.rows, self.mapper, self.max_tokens = args.cond, rows, mapper, args.backend_max_tokens
        self.map_dev, self.save_rows, self.rows_from = args.map_device, args.save_rows, args.rows_from
        self.url = args.url
        if self.cond in ("rows", "rows+text"):
            rows.on_unit = self.on_unit
        self.audio, self.asr, self.transcript = None, None, None
        if self.cond == "asr":
            from transformers import pipeline
            self.asr = pipeline("automatic-speech-recognition", model=str(args.asr_model), torch_dtype=torch.float16,
                                device=args.map_device)
            self.asr(np.zeros(16000, np.float32))  # warm up off the timed path
        self.key, self.files, self.pre = None, [], None
        self.start_item(None, None)

    def split(self, messages):
        """Prefix and suffix token ids around the rows, as LatentBackend builds them."""
        msgs = copy.deepcopy(messages)
        objective = msgs[1]["content"]
        msgs[1]["content"] = PLACEHOLDER + ("\n" + objective if self.cond.endswith("+text") else "")
        text = self.tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
        before, after = text.split(PLACEHOLDER)
        return self.tok.encode(before, add_special_tokens=False), self.tok.encode(after, add_special_tokens=False)

    def start_item(self, item_id, partner, system=None):
        self.srv.remove(self.files)
        self.transcript = None
        self.item_id, self.partner, self.log, self.handoff_n = item_id, partner, [], 0
        self.files, self.rows_n, self.map_s, self.units = [], 0, 0.0, 0
        self.key = self.new_key()
        if item_id is not None and self.cond != "text":
            pre, _ = self.split([{"role": "system", "content": system}, {"role": "user", "content": ""}])
            self.pre = pre
            self.srv.store(self.key, pre)

    @torch.inference_mode()
    def on_unit(self, a, b):
        s0 = time.perf_counter()
        keys, values = self.rows.read(self.map_dev, [(a, b)])
        mk, mv = self.mapper(keys, values)
        self.files.append(self.srv.write_rows(self.key, len(self.files), mk, mv))
        self.rows_n += mk.shape[2]
        self.units += 1
        self.map_s += time.perf_counter() - s0

    @torch.inference_mode()
    def swap_rows(self):
        saved = torch.load(self.rows_from / f"{self.partner}-0.pt")
        mk, mv = self.mapper(saved["keys"].to(self.map_dev), saved["values"].to(self.map_dev))
        self.files = [self.srv.write_rows(self.key, 0, mk, mv)]
        self.rows_n = mk.shape[2]

    def completion(self, ids):
        import urllib.request
        body = {"model": "qwen3-14b", "prompt": ids, "max_tokens": self.max_tokens, "temperature": 0}
        req = urllib.request.Request(f"{self.url}/v1/completions", json.dumps(body).encode(), {"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=300) as r:
            return json.loads(r.read())["choices"][0]["text"]

    def __call__(self, messages, item):
        started = time.perf_counter()
        info = {}
        if self.cond == "asr":
            if len(messages) == 2 or self.transcript is None:  # first step of a handoff: transcribe what was heard
                heard = self.audio[: self.rows.n_audio * fd.SR]
                s0 = time.perf_counter()
                self.transcript = self.asr(heard.astype(np.float32), chunk_length_s=30, batch_size=4)["text"].strip()
                info = {"asr_s": round(time.perf_counter() - s0, 3), "asr_heard_s": round(len(heard) / fd.SR, 2),
                        "asr_text": self.transcript}
            msgs = copy.deepcopy(messages)
            msgs[1]["content"] = self.transcript
            text = self.tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
            ids = self.tok.encode(text, add_special_tokens=False)
            reply, n_prompt = self.completion(ids), len(ids)
            elapsed = time.perf_counter() - started
            self.log.append({**info, "prompt_tokens": n_prompt, "seconds": round(elapsed, 3)})
            return reply, None, elapsed
        if self.cond == "text":
            text = self.tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True, enable_thinking=False)
            ids = self.tok.encode(text, add_special_tokens=False)
            reply, n_prompt = self.completion(ids), len(ids)
        else:
            if len(messages) == 2:  # first step of a handoff
                if self.save_rows:  # for the swap control only; kept off the timed path
                    keys, values = self.rows.read("cpu")
                    self.save_rows.mkdir(parents=True, exist_ok=True)
                    torch.save({"keys": keys, "values": values}, self.save_rows / f"{self.item_id}-{self.handoff_n}.pt")
                    started = time.perf_counter()
                if self.cond.startswith("swap"):
                    self.swap_rows()
                info = {"rows_item": self.partner if self.cond.startswith("swap") else self.item_id, "rows_len": self.rows_n,
                        "rows_units": self.units, "map_s_streamed": round(self.map_s, 3)}
                self.handoff_n += 1
            pre, suf = self.split(messages)
            assert pre == self.pre, "the prompt before the rows differs from the stored one"
            if not self.files:
                raise RuntimeError("no rows to send (the frontend spoke before any audio unit)")
            r = self.srv.load(self.key, pre, self.rows_n, suf, self.files, max_tokens=self.max_tokens)
            reply, n_prompt = r["reply"], len(pre) + self.rows_n + len(suf)
            info.update(first_token_s=round(r["t_first"] - r["t_send"], 3) if r["t_first"] else None)
        elapsed = time.perf_counter() - started
        self.log.append({**info, "prompt_tokens": n_prompt, "seconds": round(elapsed, 3)})
        return reply, None, elapsed


def run_item_deferred(item, duplex, tok, backend, executor, args, system, rows, defer):
    """fdb_duplex.run_item (variant duplex-delegate) with two changes for Matthew's settings:
    - the backend's system prompt is `system` (his receiver prompt: Qwen3's tool template and the tools, nothing else);
    - with `defer`, a spawn_thinking that arrives before the request's audio has all been heard waits until it has
      (extract_duplex.py takes the rows of every request unit), and the backend runs then; its result is due one unit
      plus the backend's seconds after that point. The frontend keeps streaming meanwhile."""
    import math
    import numpy as np
    SR = fd.SR
    executor.reset()
    torch.manual_seed(0)
    fd.prepare(duplex, fd.system_for("duplex-delegate"))
    audio, end_s = item["audio"], item["speech_end_s"]
    units, pending, handoffs, front_calls, deferred = [], [], [], [], []
    n_calls_seen, pos, t, last_turn_end, started = 0, 0, 0, None, time.perf_counter()

    def handoff(objective, called_t, now_t):
        s0 = time.perf_counter()
        turns, summary = fd.run_backend(backend, objective, item, executor, args.max_back_steps,
                                        [{"role": "system", "content": system}, {"role": "user", "content": objective}])
        secs = time.perf_counter() - s0
        text = summary if summary is not None else "The backend could not finish the task."
        h = {"objective": objective, "turns": turns, "summary": summary, "seconds": round(secs, 3),
             "called_t": called_t, "started_t": now_t, "due": now_t + 1 + math.ceil(secs),
             "text": "<tool_response>" + text + "</tool_response>"}
        handoffs.append(h)
        pending.append(h)

    while True:
        due = [p for p in pending if p["due"] <= t]
        if due:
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

        _, calls = fd.intercept([u["raw"] for u in units])
        for body in calls[n_calls_seen:]:
            if body.endswith("[unclosed]"):
                break
            n_calls_seen += 1
            call = fd.parse(body)
            rec = {"t": t, "body": body, "name": call[0] if call else None}
            front_calls.append(rec)
            if call is None:
                result = {"status": "error", "message": "unreadable tool call"}
                pending.append({"due": t + 1, "text": "<tool_response>" + json.dumps(result) + "</tool_response>"})
            elif call[0] == "spawn_thinking":
                objective = str(call[1].get("objective") or "")
                if defer and not rows.complete():
                    deferred.append((objective, t))
                else:
                    handoff(objective, t, t)
            else:
                result = {"status": "error", "message": f"Unknown function: {call[0]}"}
                pending.append({"due": t + 1, "text": "<tool_response>" + json.dumps(result) + "</tool_response>"})
        if deferred and rows.complete():
            for objective, called_t in deferred:
                handoff(objective, called_t, t)
            deferred = []
        t += 1
        quiet = last_turn_end is not None and t - last_turn_end > args.quiet_s and all(
            not u["raw"].strip() for u in units[-args.quiet_s:])
        if (t >= end_s and not pending and not deferred and quiet and pos >= end_s * SR) or t >= end_s + args.max_s or \
                len(front_calls) > args.max_calls:
            break

    spoken, _ = fd.intercept([u["raw"] for u in units])
    speak_ts = [u["t"] for u in units if u["raw"].replace("<|turn_eos|>", "").replace("<|tts_bos|>", "").strip()
                and "<tool_call>" not in u["raw"]]
    results = [h for h in handoffs if "delivered_t" in h]
    after_result = [s for s in speak_ts if results and s >= results[-1]["delivered_t"]]
    return {"id": item["id"], "scenario_id": item["scenario"]["id"], "variant": "duplex-delegate",
            "calls": list(executor.log), "frontend": [], "harness_calls": [],
            "handoffs": [{k: v for k, v in h.items() if k != "text"} for h in handoffs],
            "frontend_calls": front_calls, "units": units, "spoken": spoken.replace("<|turn_eos|>", " ").strip(),
            "speech_end_s": end_s, "first_speech_t": speak_ts[0] if speak_ts else None,
            "first_call_t": front_calls[0]["t"] if front_calls else None,
            "answer_after_result_t": after_result[0] if after_result else None,
            "stream_s": t, "wall_s": round(time.perf_counter() - started, 1), "deferred_left": len(deferred)}

TOOL_OPEN_ID = 151657  # <tool_call> in MiniCPM-o's vocabulary
DECISION = __import__("re").compile(r'<tool_call>\s*\{\s*"name"\s*:\s*"spawn_thinking"')  # sim_live.py's


class TokenClock:
    """Wall-clock time of every token the duplex frontend decodes (wraps StreamDecoder.decode), and a hook run on each."""

    def __init__(self, duplex, tok, hid_layer=None, more_layers=()):
        self.duplex, self.tok, self.hook, self.state, self.states = duplex, tok, None, None, {}
        decode = duplex.decoder.decode
        if hid_layer is not None:  # the last forward before a unit's first decode is its prefill: the probe's input
            layers = sorted({hid_layer, *more_layers})

            def cap(module, inputs, output):
                self.states = {l: output.hidden_states[l][0, -1].float().cpu() for l in layers}
                self.state = self.states[hid_layer]
            duplex.decoder.m.register_forward_hook(cap)

        def timed_decode(*a, **kw):
            out = decode(*a, **kw)
            if self.hook is not None:
                self.hook(int(out.item()), time.perf_counter())
            return out
        duplex.decoder.decode = timed_decode


class Job:
    """One backend run (run_chain.run_backend) on its own thread."""

    def __init__(self, fn, start_wall):
        import threading
        self.start_wall, self.done_wall, self.out, self.error, self.released_wall = start_wall, None, None, None, None
        self.delivered_wall = None

        def run():
            try:
                self.out = fn()
            except Exception as e:  # recorded on the handoff, the stream goes on
                self.error = f"{type(e).__name__}: {e}"
                traceback.print_exc()
            self.done_wall = time.perf_counter()
        self.thread = threading.Thread(target=run, daemon=True)
        self.thread.start()


def run_item_live(item, duplex, tok, clock, backend, executor, args, system, trigger, variant="duplex-delegate", probe=None):
    """Real-time duplex loop, after Matthew's sim_live.py: unit k of the stream is fed at clip start + k + 1 s (or at once
    if the frontend is late), every frontend token is timed, and the backend runs on a thread while the frontend goes on.

    When the backend starts (the first handoff of an item; later ones always start at the decision):
      first-speak  the frontend's first non-listen token (Matthew's early start); the result is held until a call names
                   spawn_thinking, and discarded if none does
      open         the <tool_call> token (a handoff only when the frontend holds no other tool: duplex-delegate)
      name         the text shows <tool_call>{"name": "spawn_thinking" (Matthew's streaming route)
      close        </tool_call> with the objective parsed (the text handoff; needed by any condition that reads it)
      probe        the first token of a reply (a unit's first token that is not listen, after a listening unit), if the
                   delegation probe on the unit's prefill state gives P(delegate) >= its threshold; the frontend's own
                   call then only confirms (a call naming spawn_thinking takes this run; any other discards it). If the
                   probe never fires, the handoff starts at the name, as trigger name
    A finished, released result goes back to the frontend as its own unit at the next unit boundary, as in fd.run_item."""
    import math
    import numpy as np
    SR = fd.SR
    executor.reset()
    torch.manual_seed(0)
    fd.prepare(duplex, fd.system_for(variant))
    own = fd.VARIANTS[variant]
    if trigger == "open" and own:
        raise ValueError("trigger open needs a frontend without its own tools")
    audio, end_s = item["audio"], item["speech_end_s"]
    n_req = int(math.ceil(end_s))
    st = {"ids": [], "times": [], "first_speak": None, "open": [], "decision": [], "close": [], "early": None,
          "unit_first": False, "prev_listen": True, "probe": [], "reply_checks": 0, "opened_in_reply": False}
    handoffs, front_calls, units, own_pending = [], [], [], []

    def backend_fn(objective, ex):
        def fn():
            steps0 = len(backend.log)
            turns, summary = fd.run_backend(backend, objective, item, ex, args.max_back_steps,
                                            [{"role": "system", "content": system}, {"role": "user", "content": objective}])
            return turns, summary, backend.log[steps0:]
        return fn

    def start(objective, when, why):
        """A run started before the frontend's call is complete is speculative: its FDB calls go to its own log, which
        joins the item's log only if a call naming spawn_thinking takes the run."""
        ex = executor if why == "close" else Executor(args.fdb_v3_dir)
        job = Job(backend_fn(objective, ex), when)
        job.why, job.executor = why, ex
        return job

    def on_token(tid, now):
        st["ids"].append(tid)
        st["times"].append(now)
        if st["unit_first"]:
            st["unit_first"] = False
            if st["prev_listen"]:  # a reply starts in this unit
                st["reply_checks"], st["opened_in_reply"] = 0, False
            # --probe-checks > 1: check again at the start of the reply's next units, while no unit before has opened a
            # tool call (the state then holds none of the call's text); 1 (default) checks only the reply's first unit
            more = 0 < st["reply_checks"] < args.probe_checks and not st["opened_in_reply"]
            if trigger == "probe" and tid != duplex.listen_token_id and (st["prev_listen"] or more) and not handoffs \
                    and st["early"] is None:
                st["reply_checks"] += 1
                p = float(probe["model"].predict_proba(clock.state.numpy()[None])[0, probe["deleg"]])
                st["probe"].append({"s": round(now - t0, 3), "p": round(p, 3), "k": st["reply_checks"]})
                for name, q in getattr(args, "probe_log_models", []):  # logged only, never trigger anything
                    st["probe"][-1][name] = round(float(q["model"].predict_proba(clock.states[q["layer"]].numpy()[None])[0, q["deleg"]]), 3)
                if p >= probe["threshold"]:
                    st["early"] = start("", now, "probe")
        if st["first_speak"] is None and tid != duplex.listen_token_id:
            st["first_speak"] = now
            if trigger == "first-speak" and not handoffs and st["early"] is None:
                st["early"] = start("", now, "first-speak")
        if tid == TOOL_OPEN_ID:
            st["open"].append(now)
            st["opened_in_reply"] = True
            if trigger == "open" and not handoffs and st["early"] is None:
                st["early"] = start("", now, "open")
        if len(st["decision"]) < st["ids"].count(TOOL_OPEN_ID):  # timed in every trigger, for the report
            text = tok.decode(st["ids"][-40:], skip_special_tokens=False)
            if DECISION.search(text[text.rfind("<tool_call>"):]):
                st["decision"].append(now)
                if trigger in ("name", "probe") and not handoffs and st["early"] is None:
                    st["early"] = start("", now, "name")
    clock.hook = on_token

    pos, k, last_turn_end, n_calls_seen = 0, 0, None, 0
    t0 = time.perf_counter()
    st["t0"] = t0
    request_end_wall, lateness = None, []
    while True:
        ready = [h for h in handoffs if h["job"].done_wall is not None and h["released"] and not h.get("delivered")]
        sched = t0 + k + 1
        now = time.perf_counter()
        if now < sched:
            time.sleep(sched - now)
        lateness.append(round(max(0.0, time.perf_counter() - sched), 3))
        if own_pending and own_pending[0][0] <= k:
            feed, kind = {"text_list": [own_pending.pop(0)[1]]}, "result"
        elif ready:
            h = ready[0]
            turns, summary, _ = h["job"].out if h["job"].out else ([], None, [])
            text = summary if summary is not None else "The backend could not finish the task."
            feed, kind = {"text_list": ["<tool_response>" + text + "</tool_response>"]}, "result"
            h["delivered"], h["delivered_wall"], h["delivered_t"] = True, time.perf_counter(), k
        else:
            chunk = audio[pos:pos + SR]
            pos += SR
            feed, kind = {"audio_waveform": np.pad(chunk, (0, SR - len(chunk))).astype(np.float32)}, "audio"
            if pos >= n_req * SR and request_end_wall is None:
                request_end_wall = time.perf_counter()
        if not duplex.streaming_prefill(**feed)["success"]:
            k += 1
            continue
        before = len(duplex.res_ids)
        st["unit_first"] = True
        out = duplex.streaming_generate(decode_mode="greedy")
        raw = tok.decode(duplex.res_ids[before:], skip_special_tokens=False)
        units.append({"t": k, "kind": kind, "listen": out["is_listen"], "raw": raw})
        st["prev_listen"] = out["is_listen"] or "<|turn_eos|>" in raw
        if "<|turn_eos|>" in raw:
            last_turn_end = k

        _, calls = fd.intercept([u["raw"] for u in units])
        for body in calls[n_calls_seen:]:
            if body.endswith("[unclosed]"):
                break
            n_calls_seen += 1
            call = fd.parse(body)
            close_wall = st["times"][len(st["times"]) - 1 - st["ids"][::-1].index(151658)] if 151658 in st["ids"] else time.perf_counter()
            rec = {"t": k, "body": body, "name": call[0] if call else None}
            front_calls.append(rec)
            if call is not None and call[0] == "spawn_thinking":
                objective = str(call[1].get("objective") or "")
                if not handoffs and st["early"] is not None:
                    job = st["early"]
                else:
                    job = start(objective, close_wall, "close")
                n = len(handoffs)
                handoffs.append({"objective": objective, "job": job, "released": True, "called_t": k,
                                 "close_wall": close_wall, "open_wall": st["open"][n] if n < len(st["open"]) else None,
                                 "decision_wall": st["decision"][n] if n < len(st["decision"]) else None})
            elif call is not None and call[0] in own:  # the frontend's own tool: its result next unit, as fd.run_item
                result = executor(call[0], call[1], "frontend")
                own_pending.append((k + 1, "<tool_response>" + json.dumps(result, ensure_ascii=False) + "</tool_response>"))
            else:
                result = {"status": "error", "message": "unreadable tool call" if call is None else f"Unknown function: {call[0]}"}
                own_pending.append((k + 1, "<tool_response>" + json.dumps(result) + "</tool_response>"))
        k += 1
        busy = any(not h.get("delivered") for h in handoffs) or bool(own_pending)
        quiet = last_turn_end is not None and k - last_turn_end > args.quiet_s and all(
            not u["raw"].strip() for u in units[-args.quiet_s:])
        if (k >= end_s and not busy and quiet and pos >= end_s * SR) or k >= end_s + args.max_s or \
                len(front_calls) > args.max_calls:
            break
    clock.hook = None
    for h in handoffs:  # an unfinished backend run at the end of the stream: wait for it, so the next item starts clean
        if h["job"] is not None:
            h["job"].thread.join(timeout=300)
            if h["job"].executor is not executor:  # a speculative run the frontend's call took: its calls count
                executor.log.extend(h["job"].executor.log)
    wasted = None
    if st["early"] is not None and not any(h["job"] is st["early"] for h in handoffs):
        st["early"].thread.join(timeout=300)
        wasted = round((st["early"].done_wall or time.perf_counter()) - st["early"].start_wall, 3)

    rel = lambda w: None if w is None else round(w - t0, 3)
    hs = []
    for h in handoffs:
        if h["job"] is None:
            continue
        j = h["job"]
        turns, summary, steps = j.out if j.out else ([], None, [])
        first_call_wall = None
        acc = j.start_wall
        for tr in turns:  # run_backend's turns are sequential: the end of the first turn holding a tool call
            acc += tr["latency_s"]
            if "<tool_call>" in tr["raw"]:
                first_call_wall = acc
                break
        release = max(x for x in (first_call_wall, h["decision_wall"] if j.why != "close" else h["close_wall"]) if x is not None) \
            if first_call_wall is not None else None
        hs.append({"objective": h["objective"], "turns": turns, "summary": summary, "error": j.error, "why": j.why,
                   "seconds": round((j.done_wall or j.start_wall) - j.start_wall, 3), "called_t": h["called_t"],
                   "start_s": rel(j.start_wall), "open_s": rel(h["open_wall"]), "decision_s": rel(h["decision_wall"]),
                   "close_s": rel(h["close_wall"]), "first_call_s": rel(release), "done_s": rel(j.done_wall),
                   "delivered_s": rel(h.get("delivered_wall")), "delivered_t": h.get("delivered_t"), "steps": steps})
    spoken, _ = fd.intercept([u["raw"] for u in units])
    speak_ts = [u["t"] for u in units if u["raw"].replace("<|turn_eos|>", "").replace("<|tts_bos|>", "").strip()
                and "<tool_call>" not in u["raw"]]
    results = [h for h in hs if h["delivered_t"] is not None]
    after_result = [s for s in speak_ts if results and s >= results[-1]["delivered_t"]]
    return {"id": item["id"], "scenario_id": item["scenario"]["id"], "variant": "duplex-delegate",
            "calls": list(executor.log), "frontend": [], "harness_calls": [], "handoffs": hs,
            "frontend_calls": front_calls, "units": units, "spoken": spoken.replace("<|turn_eos|>", " ").strip(),
            "speech_end_s": end_s, "request_end_s": rel(request_end_wall), "first_speak_s": rel(st["first_speak"]),
            "first_speech_t": speak_ts[0] if speak_ts else None, "first_call_t": front_calls[0]["t"] if front_calls else None,
            "answer_after_result_t": after_result[0] if after_result else None, "trigger": trigger,
            "early_wasted_s": wasted, "probe": st["probe"], "late_units": sum(x > 0.05 for x in lateness), "max_late_s": max(lateness or [0]),
            "variant_live": variant, "stream_s": k, "wall_s": round(time.perf_counter() - t0, 1)}


def parse_mem(spec):
    """"0:12,1:7" -> {0: "12GiB", 1: "7GiB"}"""
    return {int(g): f"{m}GiB" for g, m in (p.split(":") for p in spec.split(","))}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cond", choices=CONDS, required=True)
    ap.add_argument("--asr-model", type=Path, default=Path("/local/data/shared/huggingface_cache/hub/models--openai--whisper-large-v3-turbo/snapshots/41f01f3fe87f28c78e2fbf8b568835947dd65ed9"),
                    help="--cond asr: the speech recognizer (on --map-device)")
    ap.add_argument("--fdb-v3-dir", type=Path, required=True)
    ap.add_argument("--data-dir", type=Path, required=True)
    ap.add_argument("--src", type=Path, required=True)
    ap.add_argument("--lora", type=Path, required=True)
    ap.add_argument("--allow", type=Path, required=True, help="allowed_banned_ids_v4.json")
    ap.add_argument("--receiver", type=Path, required=True, help="Qwen3-14B snapshot")
    ap.add_argument("--map", type=Path, required=True, help="Matthew's mapper folder, or a ridge .pt from export_map.py")
    ap.add_argument("--rows-until", choices=["first-speak", "call", "request-end"], default="first-speak",
                    help="request-end: every audio unit of the request, as extract_duplex.py (Matthew's settings)")
    ap.add_argument("--probe", type=Path, help="delegation probe (probe_fit.py pickle) for --live probe")
    ap.add_argument("--probe-log", type=Path, nargs="*", default=[],
                    help="--live probe: more probe pickles scored at every check and logged (p_<file stem>), never used")
    ap.add_argument("--probe-checks", type=int, default=1,
                    help="--live probe: checks per reply, one at the start of each unit from the reply's first, until a "
                         "tool call opens (default 1: the reply's first unit only)")
    ap.add_argument("--live", choices=["first-speak", "open", "name", "close", "probe"],
                    help="real-time loop (run_item_live) with this backend trigger; conditions that read the objective use close")
    ap.add_argument("--variant", choices=["duplex-delegate", "duplex-split"], default="duplex-delegate",
                    help="frontend tools (--live only): duplex-split gives it the fast FDB tools as well as spawn_thinking")
    ap.add_argument("--frontend-tools", help="duplex-split only: comma-separated FDB tools the frontend holds, in place of "
                    "run_chain.SHORT_TOOL_NAMES (default); the backend still holds all of them")
    ap.add_argument("--matt", action="store_true",
                    help="Matthew's settings: encoder audio history cleared per item, his receiver prompt (tool template "
                         "only), rows to the request's end with the rows handoff deferred until they are in")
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
    ap.add_argument("--engine", choices=["hf", "vllm"], default="hf", help="hf: Qwen3-14B in this process; vllm: Matthew's connector")
    ap.add_argument("--url", default="http://127.0.0.1:8202", help="vLLM server with latent_kv_connector2 (--engine vllm)")
    ap.add_argument("--client-dir", type=Path, help="folder holding Matthew's kv_connector_client.py (--engine vllm)")
    args = ap.parse_args()
    if args.frontend_tools:
        from fdb_tools import FDB_TOOL_NAMES
        own = set(args.frontend_tools.split(","))
        assert own <= set(FDB_TOOL_NAMES), own - set(FDB_TOOL_NAMES)
        fd.VARIANTS["duplex-split"] = own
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
    probe = None
    if args.live == "probe":
        import pickle
        probe = pickle.loads(args.probe.read_bytes())
        probe["deleg"] = list(probe["model"].classes_).index("delegate")
        args.probe_log_models = []
        for f in args.probe_log:
            q = pickle.loads(f.read_bytes())
            q["deleg"] = list(q["model"].classes_).index("delegate")
            args.probe_log_models.append(("p_" + f.stem, q))
    clock = TokenClock(duplex, tok, probe["layer"] if probe else None,
                       [q["layer"] for _, q in getattr(args, "probe_log_models", [])]) if args.live else None
    prepare = fd.prepare

    def prepare_and_reset(d, system):
        rows.reset()
        rows.n_req = getattr(rows, "n_req_next", 0)
        prepare(d, system)
        if args.matt:
            d.model.audio_past_key_values = None  # extract_duplex.py: a fresh session's encoder starts clean
    fd.prepare = prepare_and_reset

    mapper = load_mapper(args.map, args.map_device)
    backend = (VllmLatentBackend if args.engine == "vllm" else LatentBackend)(args, rows, mapper)
    system = BACKEND_INSTRUCTIONS + "\n\n" + TOOLS_PROMPT.format(tools=tools_block(FDB_TOOLS))  # run_chain.run_backend's
    if args.matt:
        system = TOOLS_PROMPT.format(tools=tools_block(FDB_TOOLS))  # latent-kv-transfer/common.system_prompt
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
            req_units = int(math.ceil(item["speech_end_s"]))
            rows.n_req_next = req_units
            if args.engine == "vllm":
                backend.start_item(item["id"], partner.get(item["id"]), system)
                backend.audio = item["audio"]
            else:
                backend.start_item(item["id"], partner.get(item["id"]))
            try:
                if args.live:
                    trig = "close" if args.cond in ("text", "rows+text", "swap+text") else args.live
                    r = run_item_live(item, duplex, tok, clock, backend, executor, args, system, trig, args.variant, probe)
                elif args.matt:
                    r = run_item_deferred(item, duplex, tok, backend, executor, args, system, rows,
                                          defer=args.cond in ("rows", "rows+text"))
                else:
                    r = fd.run_item(item, "duplex-delegate", duplex, tok, backend, executor, args)
            except Exception as e:
                traceback.print_exc()
                torch.cuda.empty_cache()
                r = {"id": item["id"], "scenario_id": item["scenario"]["id"], "variant": "duplex-delegate",
                     "calls": list(executor.log), "error": f"{type(e).__name__}: {e}"}
            r.update({"cond": args.cond, "engine": args.engine, "mapper": mapper.name, "rows_until": args.rows_until, "matt": args.matt, "live": args.live,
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
