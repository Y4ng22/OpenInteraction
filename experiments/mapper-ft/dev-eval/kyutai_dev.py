"""Kyutai STT 1B transcripts of the DelegationSet dev audio (devwav/<id>.wav), the same recognizer as the FD-Bench
streaming-ASR route. Full transcripts: on FD-Bench the streaming transcript was complete at every handoff (0/92 missing).
Writes kyutai_dev.json {id: text}."""
import json
from pathlib import Path

import soundfile as sf
import soxr
import torch
from transformers import KyutaiSpeechToTextForConditionalGeneration, KyutaiSpeechToTextProcessor

M = "kyutai/stt-1b-en_fr-trfs"
proc = KyutaiSpeechToTextProcessor.from_pretrained(M)
model = KyutaiSpeechToTextForConditionalGeneration.from_pretrained(M, dtype=torch.bfloat16).cuda().eval()
sr_m = proc.feature_extractor.sampling_rate
out = {}
for k, p in enumerate(sorted(Path("devwav").glob("*.wav"))):
    a, sr = sf.read(p, dtype="float32")
    if a.ndim > 1:
        a = a.mean(1)
    a = soxr.resample(a, sr, sr_m)
    with torch.inference_mode():
        ids = model.generate(**proc(audio=a, return_tensors="pt").to("cuda"))[0]
    out[p.stem] = proc.tokenizer.decode(ids, skip_special_tokens=True).strip()
    if (k + 1) % 100 == 0:
        print(k + 1, flush=True)
Path("kyutai_dev.json").write_text(json.dumps(out, indent=0))
print(len(out))
