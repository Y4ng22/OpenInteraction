"""Live ASR for the text-handoff baselines (NVIDIA 2609.19334, SALMONN-duo), run next to the front end on the same GPUs.

Engines (--pipeline):
  buffered    NVIDIA Parakeet-TDT-0.6B-v3 through NeMo's BufferedRNNTPipeline (buffered_rnnt.yaml; --chunk/--left/--right,
              --set for config overrides). 11/29: NeMo's streaming.stateful=true drops whole sentences after an end of
              utterance (26% of Parallel items lost >=5 words vs the same model in one pass), so run with
              --set streaming.stateful=false (NeMo's stateless buffered decoding).
  kyutai      Kyutai STT (kyutai/stt-1b-en_fr) through Kyutai's own streaming PyTorch path (moshi: mimi + LMGen, one step
              per 80 ms frame, the model's 0.5 s delay built in). Needs the kyutai-live env.
  cache_aware NVIDIA nemotron-speech-streaming-en-0.6b (CacheAwareRNNTPipeline); not used (number words, 26-28% WER).
  offline     Parakeet-TDT-0.6B-v3 one pass over the audio heard so far (/full): NVIDIA's external ASR on the buffered turn.

Live streaming (/start, /now, /flush): the item's audio reaches the engine in real time. The frame that ends at clip
second c is fed when the wall clock reaches t0 + c, where t0 is the moment the front end's stream starts
(time.perf_counter: the same monotonic clock in both processes). After the clip the engine keeps getting silence in real
time, as from a live microphone; there is no end-of-stream signal unless /flush sends one. After each frame the text so
far is kept with the time it was ready.
  /now    what the engine has ready at the moment of the request (no end-of-stream: what a live recogniser shows).
  /flush  end of turn: the audio heard up to upto_s that has not been fed yet goes in at once and the engine finalises
          (Parakeet: the last frame is_last; Kyutai: the model's delay of silence, fed as fast as it runs). The caller
          waits for this, inside its timed call, so the time is part of the measured latency.
Protocol: HTTP POST, JSON. /start {"id", "t0", "sr", "audio_b64" (float32 mono)}  /now {"id"}  /flush {"id", "upto_s"}
/full {"id", "upto_s"}  /stop {"id"}  /ping {}.  --selftest: word errors after /flush and of one pass, on Parallel items.
"""
import argparse
import base64
import json
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).parent
SR = 16000
pc = time.perf_counter
SILENCE_AFTER_S = 30.0  # stop feeding the mic's silence this long after the clip (the back end has started by then)


def resample(a, sr, to):
    if sr == to:
        return a.astype(np.float32)
    import soxr
    return soxr.resample(a, sr, to).astype(np.float32)


def nemo_cfg(path, sets):
    from omegaconf import OmegaConf
    import yaml
    cfg = OmegaConf.load(path)
    for kv in filter(None, (sets or "").split(";")):
        k, v = kv.split("=", 1)
        OmegaConf.update(cfg, k, yaml.safe_load(v))
    return cfg


class ParakeetEngine:
    """NeMo streaming pipeline (buffered or cache-aware), one stream per item."""

    def __init__(self, pipe):
        self.pipe = pipe
        self.sr = SR
        self.frame_s = float(getattr(pipe, "chunk_size_in_secs", None) or pipe.chunk_size)
        self.frame = int(round(self.frame_s * SR))

    def begin(self, sid):
        self.sid, self.k, self.final, self.text, self.done = sid, 0, "", "", False

    def _feed(self, x, last):
        from nemo.collections.asr.inference.streaming.framing.request import Frame
        from nemo.collections.asr.inference.streaming.framing.request_options import ASRRequestOptions
        n = len(x)
        chunk = torch.zeros(self.frame)
        chunk[:n] = torch.from_numpy(x[: self.frame])
        fr = Frame(samples=chunk, stream_id=self.sid, is_first=self.k == 0, is_last=last, length=max(n, 1),
                   options=ASRRequestOptions() if self.k == 0 else None)
        out = self.pipe.transcribe_step([fr])[0]
        self.final = (self.final + out.final_transcript) if self.final else out.final_transcript.lstrip()
        self.text = (self.final + " " + out.partial_transcript).strip() if out.partial_transcript else self.final.strip()
        self.k += 1
        return self.text

    def step(self, x):
        return self._feed(x, False)

    def finish(self, resid):
        """End of stream: what is left (may be more than one frame), the last frame is_last."""
        if self.done:
            return self.text
        parts = [resid[i:i + self.frame] for i in range(0, len(resid), self.frame)] or [np.zeros(0, np.float32)]
        for j, p in enumerate(parts):
            self._feed(p, j == len(parts) - 1)
        self.done = True
        return self.text

    def end(self):
        try:
            self.pipe.delete_state(self.sid)
        except Exception:
            pass


class KyutaiEngine:
    """Kyutai STT through moshi's streaming modules (as in kyutai-labs/delayed-streams-modeling stt_from_file_pytorch)."""

    def __init__(self, repo, device="cuda"):
        from moshi.models import loaders, LMGen
        info = loaders.CheckpointInfo.from_hf_repo(repo)
        self.dev = device
        self.mimi = info.get_mimi(device=device)
        self.tok = info.get_text_tokenizer()
        lm = info.get_moshi(device=device, dtype=torch.bfloat16)
        self.lm_gen = LMGen(lm, temp=0, temp_text=0.0)
        self.sr = int(self.mimi.sample_rate)
        self.frame = int(self.mimi.frame_size)
        self.frame_s = self.frame / self.sr
        cfg = getattr(info, "stt_config", None) or {}
        self.prefix_s = float(cfg.get("audio_silence_prefix_seconds", 1.0))
        self.delay_s = float(cfg.get("audio_delay_seconds", 0.5))
        self.pad_id = int((getattr(info, "raw_config", None) or {}).get("text_padding_token_id", 3))
        self.mimi.streaming_forever(1)
        self.lm_gen.streaming_forever(1)
        print(f"kyutai {repo}: sr {self.sr}, frame {self.frame_s:.3f} s, prefix {self.prefix_s} s, delay {self.delay_s} s",
              flush=True)

    def begin(self, sid):
        self.mimi.reset_streaming()
        self.lm_gen.reset_streaming()
        self.pieces, self.done = [], False
        for _ in range(int(round(self.prefix_s / self.frame_s))):  # the model's silence prefix (before the user speaks)
            self._step(np.zeros(self.frame, np.float32))

    def _step(self, x):
        chunk = torch.zeros(self.frame)
        chunk[: len(x)] = torch.from_numpy(x[: self.frame])
        codes = self.mimi.encode(chunk.to(self.dev)[None, None])
        out = self.lm_gen.step(codes)
        if out is not None:
            tid = int(out[0, 0, 0].item())
            if tid not in (0, self.pad_id):
                self.pieces.append(self.tok.id_to_piece(tid))
        return self.text

    @property
    def text(self):
        return "".join(self.pieces).replace("▁", " ").strip()

    def step(self, x):
        return self._step(x)

    def finish(self, resid):
        """End of stream: the rest of the heard audio, then the model's delay of silence so its last words come out."""
        if self.done:
            return self.text
        for i in range(0, len(resid), self.frame):
            self._step(resid[i:i + self.frame])
        for _ in range(int(np.ceil(self.delay_s / self.frame_s)) + 1):
            self._step(np.zeros(self.frame, np.float32))
        self.done = True
        return self.text

    def end(self):
        pass


def build(args):
    if args.pipeline == "kyutai":
        return KyutaiEngine(args.kyutai_repo), None
    import nemo.collections.asr as nemo_asr
    if args.pipeline == "offline":  # NVIDIA 2609.19334: Parakeet-TDT-0.6B-v3 on the buffered turn
        return None, nemo_asr.models.ASRModel.from_pretrained("nvidia/parakeet-tdt-0.6b-v3").cuda().eval()
    from nemo.collections.asr.inference.factory.pipeline_builder import PipelineBuilder
    if args.pipeline == "cache_aware":
        cfg = nemo_cfg(HERE / "cache_aware_rnnt.yaml", args.set)
        cfg.streaming.att_context_size = [int(x) for x in args.att.split(",")]
        return ParakeetEngine(PipelineBuilder.build_pipeline(cfg)), None
    cfg = nemo_cfg(HERE / "buffered_rnnt.yaml", args.set)
    cfg.streaming.chunk_size, cfg.streaming.left_padding_size, cfg.streaming.right_padding_size = args.chunk, args.left, args.right
    cfg.streaming.batch_size = 1
    eng = ParakeetEngine(PipelineBuilder.build_pipeline(cfg))
    offline = nemo_asr.models.ASRModel.from_pretrained(cfg.asr.model_name).cuda().eval() if args.selftest else None
    return eng, offline


class Live:
    def __init__(self, engine, offline, lock):
        self.engine, self.offline, self.lock = engine, offline, lock
        self.items, self.sid = {}, 0

    def start(self, iid, t0, audio16):
        for k in list(self.items):  # one stream at a time: a new item ends the last one (its thread exits first)
            self.stop(k, join=True)
        self.sid += 1
        a = resample(audio16, SR, self.engine.sr) if self.engine is not None else audio16
        it = {"audio": a, "audio16": audio16, "t0": t0, "snaps": [], "stop": False, "sid": self.sid, "steps": [],
              "flush_upto": None, "wake": threading.Event(), "flushed": threading.Event(), "flush_s": None}
        self.items[iid] = it
        if self.engine is not None:  # offline mode keeps the audio for /full only
            it["thread"] = threading.Thread(target=self.run, args=(it,), daemon=True)
            it["thread"].start()

    def run(self, it):
        E, sr, F = self.engine, self.engine.sr, self.engine.frame
        a = it["audio"]
        stop_at = len(a) + int(SILENCE_AFTER_S * sr)
        with self.lock, torch.inference_mode():
            E.begin(it["sid"])
        start = 0
        try:
            while not it["stop"]:
                if it["flush_upto"] is not None:
                    upto = max(start, int(round(it["flush_upto"] * sr)))
                    resid = np.zeros(upto - start, np.float32)
                    seg = a[start:upto]
                    resid[: len(seg)] = seg
                    t_in = pc()
                    with self.lock, torch.inference_mode():
                        text = E.finish(resid)
                    it["flush_s"] = round(pc() - t_in, 4)
                    it["snaps"].append((pc(), upto / sr, text))
                    it["flushed"].set()
                    return
                end = start + F
                if end > stop_at:  # long after the clip: wait for a flush or the next item
                    it["wake"].wait(1.0)
                    it["wake"].clear()
                    continue
                wait = it["t0"] + end / sr - pc()  # the audio up to `end` has been spoken (or was silence) by then
                if wait > 0:
                    it["wake"].wait(wait)
                    it["wake"].clear()
                    continue
                x = np.zeros(F, np.float32)
                seg = a[start:end]
                x[: len(seg)] = seg
                t_in = pc()
                with self.lock, torch.inference_mode():
                    text = E.step(x)
                ready = pc()
                it["snaps"].append((ready, end / sr, text))
                it["steps"].append(round(ready - t_in, 4))
                start = end
        finally:
            it["flushed"].set()
            with self.lock:
                E.end()

    def _info(self, it, t):
        st = it["steps"]
        return {"elapsed_s": round(t - it["t0"], 3), "step_s_median": round(float(np.median(st)), 4) if st else None}

    def now(self, iid):
        t = pc()
        it = self.items.get(iid)
        if not it:
            return {"text": "", "audio_s": 0.0}
        snaps = [s for s in it["snaps"] if s[0] <= t]
        out = {"text": snaps[-1][2] if snaps else "", "audio_s": round(snaps[-1][1], 3) if snaps else 0.0}
        return {**out, **self._info(it, t)}

    def flush(self, iid, upto_s, timeout=120):
        t = pc()
        it = self.items.get(iid)
        if not it:
            return {"text": "", "audio_s": 0.0}
        it["flush_upto"] = float(upto_s)
        it["wake"].set()
        it["flushed"].wait(timeout)
        s = it["snaps"][-1] if it["snaps"] else (0, 0.0, "")
        return {"text": s[2], "audio_s": round(s[1], 3), "flush_s": it["flush_s"], "wait_s": round(pc() - t, 4),
                **self._info(it, t)}

    def full(self, iid, upto_s):
        """The audio heard so far, transcribed in one pass now (the caller times it)."""
        it = self.items.get(iid)
        a = it["audio16"][: int(upto_s * SR)] if it else np.zeros(SR, np.float32)
        with self.lock, torch.inference_mode():
            h = self.offline.transcribe([a], batch_size=1, verbose=False)[0]
        return {"text": h.text if hasattr(h, "text") else str(h)}

    def stop(self, iid, join=False):
        it = self.items.pop(iid, None)
        if it:
            it["stop"] = True
            it["wake"].set()
            if join and it.get("thread") is not None:
                it["thread"].join(30)


def serve(args):
    lock = threading.Lock()
    engine, offline = build(args)
    live = Live(engine, offline, lock)
    if offline is not None:  # warm up off the clock
        with torch.inference_mode():
            offline.transcribe([np.zeros(SR, np.float32)], batch_size=1, verbose=False)
    if engine is not None:
        live.start("_warm", pc(), np.random.randn(3 * SR).astype(np.float32) * 0.01)
        time.sleep(3.5)
        live.flush("_warm", 3.0)
        live.stop("_warm")

    class H(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])) or b"{}")
            p = self.path
            if p == "/start":
                a = np.frombuffer(base64.b64decode(body["audio_b64"]), dtype=np.float32)
                live.start(body["id"], float(body["t0"]), resample(a, int(body.get("sr", SR)), SR))
                out = {"ok": True}
            elif p == "/now":
                out = live.now(body["id"])
            elif p == "/flush":
                out = live.flush(body["id"], float(body["upto_s"]))
            elif p == "/full":
                out = live.full(body["id"], float(body["upto_s"]))
            elif p == "/stop":
                live.stop(body["id"])
                out = {"ok": True}
            else:
                out = {"ok": True, "pipeline": args.pipeline, "frame_s": engine.frame_s if engine else None}
            data = json.dumps(out).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

    print(f"live ASR on port {args.port}: {args.pipeline} {args.set}", flush=True)
    ThreadingHTTPServer(("127.0.0.1", args.port), H).serve_forever()


def words(t):
    import re
    return re.findall(r"[a-z0-9']+", t.lower().replace("-", " "))


def wer(ref, hyp):
    r, h = words(ref), words(hyp)
    d = list(range(len(h) + 1))
    for i in range(1, len(r) + 1):
        prev, d[0] = d[0], i
        for j in range(1, len(h) + 1):
            cur = min(d[j] + 1, d[j - 1] + 1, prev + (r[i - 1] != h[j - 1]))
            prev, d[j] = d[j], cur
    return d[len(h)], len(r)


def selftest(args):
    """SpeechFCEval Parallel items (random.Random(1).sample(range(372), n)): word errors of the text after /flush at the
    end of the clip (frames fed back to back, not in real time), of one pass (Parakeet), and the median step time."""
    import random
    import soundfile as sf
    D = Path("/local/data/xy2764/data/SpeechFCEval/SpeechFC_BFCL_Parallel")
    meta = {json.loads(l)["index"]: json.loads(l) for l in (D / "metadata.jsonl").read_text().splitlines() if l.strip()}
    idx = sorted(random.Random(1).sample(range(len(meta)), args.n))
    engine, offline = build(args)
    live = Live(engine, offline, threading.Lock())
    es = eo = n = short = 0
    steps = []
    for i in idx:
        it = meta[i]
        a, sr = sf.read(D / it["file_name"], dtype="float32")
        a = resample(a.mean(1) if a.ndim > 1 else a, sr, SR)
        live.start("x", pc() - 1e6, a)  # t0 long ago: no waiting
        while not live.items["x"]["snaps"] or live.items["x"]["snaps"][-1][1] < len(a) / SR - engine.frame_s:
            time.sleep(0.005)
        text = live.flush("x", len(a) / SR)["text"]
        steps += live.items["x"]["steps"]
        e1, m = wer(it["utterance"], text)
        one = live.full("x", len(a) / SR)["text"] if offline is not None else ""
        e2 = wer(it["utterance"], one)[0] if offline is not None else 0
        short += offline is not None and len(words(text)) < 0.85 * len(words(one))
        if args.verbose:
            print(i, "|", text, "|", one, flush=True)
        es, eo, n = es + e1, eo + e2, n + m
        live.stop("x")
    print(json.dumps({"pipeline": args.pipeline, "set": args.set, "chunk": args.chunk, "items": len(idx),
                      "wer_flush": round(es / n, 4), "wer_one_pass": round(eo / n, 4) if offline is not None else None,
                      "short_items": short, "step_s_median": round(float(np.median(steps)), 4)}), flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8330)
    ap.add_argument("--pipeline", choices=["buffered", "kyutai", "cache_aware", "offline"], default="buffered")
    ap.add_argument("--set", default="", help="NeMo config overrides, 'a.b=v;c.d=w' (e.g. streaming.stateful=false)")
    ap.add_argument("--kyutai-repo", default="kyutai/stt-1b-en_fr")
    ap.add_argument("--att", default="70,6", help="cache-aware att_context_size")
    ap.add_argument("--chunk", type=float, default=4.8)
    ap.add_argument("--left", type=float, default=1.6)
    ap.add_argument("--right", type=float, default=1.6)
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--verbose", action="store_true")
    ap.add_argument("--n", type=int, default=40)
    args = ap.parse_args()
    selftest(args) if args.selftest else serve(args)
