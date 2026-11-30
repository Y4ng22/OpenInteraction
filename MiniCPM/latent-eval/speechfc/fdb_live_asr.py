"""LIVE_ASR=<url> (fdb_marker.py imports this): the text-handoff baselines get their transcript from a recogniser that runs
live next to the front end (fdb-latent/live_asr/live_asr_server.py: Parakeet-TDT-0.6B-v3 buffered streaming, Kyutai STT
streaming, or Parakeet one pass), not from transcripts made in advance.
  - When the front end's stream starts (run_item_live sets t0 = time.perf_counter()), the item's audio goes to the server
    with t0; the server feeds it to the recogniser at real-time pace (the frame ending at clip second c at t0 + c).
  - When the back end starts (the delegation token), the transcript is whatever the recogniser has ready at that moment
    (/now), asked inside the back end's timed call, so the request is part of the measured latency.
Whisper is not loaded in this mode. NVIDIA 2609.19334 sends "the streaming ASR transcript to the backend" at its
hand-off token; SALMONN-duo builds the back end's context with a streaming ASR; both are this channel."""
import base64
import json
import os
import urllib.request

import numpy as np

import fdb_latent_vllm as F
import fdb_duplex as fd

URL = os.environ["LIVE_ASR"].rstrip("/")
# now    streaming recogniser, what it has ready when the back end starts (SALMONN-duo's channel, with a local recogniser)
# flush  streaming recogniser, finalised when the back end starts (end of turn: the heard audio it has not decoded yet goes
#        in at once and it emits its last words); the back end waits for that, inside the timed call
# full   one pass over the audio heard so far, run when the back end starts (NVIDIA 2609.19334's external ASR)
MODE = os.environ.get("LIVE_ASR_MODE", "now")
CURRENT = {"id": None}


def post(path, body, timeout=30):
    req = urllib.request.Request(URL + path, json.dumps(body).encode(), {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read())


def live_asr_start(item, t0):
    a = np.asarray(item["audio"], dtype=np.float32)
    CURRENT["id"] = item["id"]
    post("/start", {"id": item["id"], "t0": t0, "sr": fd.SR, "audio_b64": base64.b64encode(a.tobytes()).decode()})


class LiveTranscript:
    def __call__(self, audio, **kw):
        if MODE == "full":
            out = post("/full", {"id": CURRENT["id"], "upto_s": len(audio) / fd.SR}, timeout=120)
        elif MODE == "flush":
            out = post("/flush", {"id": CURRENT["id"], "upto_s": len(audio) / fd.SR}, timeout=120)
        else:
            out = post("/now", {"id": CURRENT["id"]})
        LAST.update(out)
        return {"text": out.get("text", "")}


LAST = {}


def patch_source(src):
    a = '    st["t0"] = t0\n'
    assert src.count(a) == 1, "run_item_live no longer sets st['t0'] once"
    return src.replace(a, a + "    _live_asr_start(item, t0)\n")


def install():
    F._live_asr_start = live_asr_start
    _init, _start = F.VllmLatentBackend.__init__, F.VllmLatentBackend.start_item

    def __init__(self, args, rows, mapper):
        import transformers
        real = transformers.pipeline
        transformers.pipeline = lambda *a, **k: (lambda audio, **kw: {"text": ""})  # no Whisper in this mode
        try:
            _init(self, args, rows, mapper)
        finally:
            transformers.pipeline = real

    def start_item(self, item_id, partner, system=None):
        _start(self, item_id, partner, system)
        if self.cond == "asr":
            self.asr = LiveTranscript()

    F.VllmLatentBackend.__init__ = __init__
    F.VllmLatentBackend.start_item = start_item
    _call = F.VllmLatentBackend.__call__

    def __call__(self, messages, item):
        LAST.clear()
        out = _call(self, messages, item)
        if LAST and self.log:
            self.log[-1]["live_asr"] = {k: LAST.get(k) for k in ("audio_s", "elapsed_s", "step_s_median", "flush_s", "wait_s")}
        return out
    F.VllmLatentBackend.__call__ = __call__
    print(f"LIVE_ASR {URL} mode {MODE}: back-end transcripts come from the live streaming recogniser", flush=True)
