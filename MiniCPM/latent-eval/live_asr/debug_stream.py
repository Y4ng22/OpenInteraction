"""Why does the live buffered stream drop whole sentences? Feed items frame by frame (no pacing) and print, per step,
NeMo's final_transcript and partial_transcript, plus what live_asr_server.Live would have shown."""
import json, sys, argparse
import numpy as np, soundfile as sf, torch
from pathlib import Path
from omegaconf import OmegaConf
sys.path.insert(0, str(Path(__file__).parent))
import live_asr_server as L
ap = argparse.ArgumentParser(); ap.add_argument("--idx", default="0"); ap.add_argument("--chunk", type=float, default=4.8)
ap.add_argument("--left", type=float, default=1.6); ap.add_argument("--right", type=float, default=1.6); ap.add_argument("--pipeline", default="buffered")
ap.add_argument("--att", default="70,6"); ap.add_argument("--set", default=""); ap.add_argument("--quiet", action="store_true")
a = ap.parse_args()
D = Path("/local/data/xy2764/data/SpeechFCEval/SpeechFC_BFCL_Parallel")
meta = {json.loads(l)["index"]: json.loads(l) for l in (D / "metadata.jsonl").read_text().splitlines() if l.strip()}
_load = OmegaConf.load
def _patched(path):
    c = _load(path)
    for kv in filter(None, a.set.split(";")):
        k, v = kv.split("="); OmegaConf.update(c, k, __import__("yaml").safe_load(v))
    return c
L.OmegaConf.load = _patched
pipe, off = L.build(a)
from nemo.collections.asr.inference.streaming.framing.request import Frame
from nemo.collections.asr.inference.streaming.framing.request_options import ASRRequestOptions
secs = float(getattr(pipe, "chunk_size_in_secs", None) or pipe.chunk_size); F = int(round(secs * L.SR))
E = [0, 0, 0, 0]
for sid, i in enumerate(int(x) for x in a.idx.split(",")):
    it = meta[i]; x, sr = sf.read(D / it["file_name"], dtype="float32"); x = L.resample(x.mean(1) if x.ndim > 1 else x, sr)
    print("=" * 30, i, len(x) / L.SR, "s"); print("UTT ", it["utterance"])
    start, k, final = 0, 0, ""
    while start < len(x):
        end = min(start + F, len(x)); ch = torch.zeros(F); ch[:end - start] = torch.from_numpy(x[start:end])
        fr = Frame(samples=ch, stream_id=sid + 1, is_first=k == 0, is_last=end >= len(x), length=end - start,
                   options=ASRRequestOptions() if k == 0 else None)
        with torch.inference_mode():
            out = pipe.transcribe_step([fr])[0]
        if not a.quiet: print(f"  step {k} audio {end / L.SR:.2f}  FINAL={out.final_transcript!r}  PARTIAL={out.partial_transcript!r}")
        final = (final + out.final_transcript) if final else out.final_transcript.lstrip()
        start, k = end, k + 1
    final = final.strip()
    print("LIVE", final)
    if off is not None:
        with torch.inference_mode(): h = off.transcribe([x], batch_size=1, verbose=False)[0]
        one = getattr(h, "text", h); print("ONE ", one)
        e1, n = L.wer(it["utterance"], final); e2, _ = L.wer(it["utterance"], one); E[0] += e1; E[1] += e2; E[2] += n
        E[3] += len(L.words(final)) < 0.85 * len(L.words(one))
    continue

    if off is not None:
        with torch.inference_mode(): h = off.transcribe([x], batch_size=1, verbose=False)[0]
        print("ONE ", getattr(h, "text", h))

print("SUMMARY", a.set, "wer_stream %.4f wer_one %.4f short_items %d" % (E[0] / E[2], E[1] / E[2], E[3]))
