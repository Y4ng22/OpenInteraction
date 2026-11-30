import json, sys, random
from pathlib import Path
import numpy as np, torch, soundfile as sf
sys.path.insert(0, str(Path(__file__).parent))
import live_asr_server as L
class A: pass
a = A(); a.chunk, a.left, a.right = float(sys.argv[1]), 4.8, float(sys.argv[2]); a.pipeline = sys.argv[3] if len(sys.argv) > 3 else "buffered"; a.att = sys.argv[4] if len(sys.argv) > 4 else "70,6"
pipe, offline = L.build(a)
from nemo.collections.asr.inference.streaming.framing.request import Frame
from nemo.collections.asr.inference.streaming.framing.request_options import ASRRequestOptions
D = Path("/local/data/xy2764/data/SpeechFCEval/SpeechFC_BFCL_Single")
items = [json.loads(l) for l in (D / "metadata.jsonl").read_text().splitlines() if l.strip()]
dev = sorted(random.Random(0).sample([it["index"] for it in items], 100))
it = [x for x in items if x["index"] == dev[int(sys.argv[5]) if len(sys.argv) > 5 else 0]][0]
au, sr = sf.read(D / it["file_name"], dtype="float32"); au = L.resample(au.mean(1) if au.ndim > 1 else au, sr)
print("UTT:", it["utterance"])
fs = int(round((getattr(pipe, "chunk_size_in_secs", None) or pipe.chunk_size) * L.SR)); start = k = 0; n = len(au)
while start < n:
    end = min(start + fs, n); ch = torch.zeros(fs); ch[:end-start] = torch.from_numpy(au[start:end])
    out = pipe.transcribe_step([Frame(samples=ch, stream_id=7, is_first=k == 0, is_last=end >= n, length=end-start, options=ASRRequestOptions() if k == 0 else None)])[0]
    print(f"{end/L.SR:5.2f}s final={out.final_transcript!r} partial={out.partial_transcript!r} step={out.current_step_transcript!r}")
    start, k = end, k + 1
