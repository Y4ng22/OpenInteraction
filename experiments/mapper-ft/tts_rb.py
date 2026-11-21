"""Speak rb/tts_rb.jsonl (gen_rb.py) with Kokoro like tts_codes.py, then make it sound less like clean TTS:
the item's own voice and speed, a random pause (0.15-0.7 s) between Kokoro's chunks, 0.2-0.6 s of silence before the
first word, random gain, and with p = 0.6 white noise at 15-30 dB SNR. 16 kHz mono. Writes <out>/audio/<id>_0.wav and
<out>/manifest_rb_<shard>.jsonl (collect_rows format).

    python tts_rb.py --tts rb/tts_rb.jsonl --out rb [--shard 0/1] [--limit N]
"""
import argparse, hashlib, json
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly

SR = 16000


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tts", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--shard", default="0/1")
    ap.add_argument("--limit", type=int)
    args = ap.parse_args()
    from kokoro import KPipeline
    pipe = {"a": KPipeline(lang_code="a"), "b": KPipeline(lang_code="b")}
    i, n = map(int, args.shard.split("/"))
    X = [json.loads(l) for l in args.tts.read_text().splitlines()]
    X = [x for x in X if int(hashlib.md5(x["id"].encode()).hexdigest(), 16) % n == i][: args.limit]
    (args.out / "audio").mkdir(parents=True, exist_ok=True)
    man = []
    for k, x in enumerate(X):
        path = (args.out / "audio" / f"{x['id']}_0.wav").resolve()
        if not path.exists():
            rng = np.random.default_rng(x["seed"])
            parts = [np.zeros(int(rng.uniform(0.2, 0.6) * 24000), np.float32)]
            for r in pipe[x["voice"][0]](x["text"], voice=x["voice"], speed=x["speed"]):
                parts += [r.audio.numpy().astype(np.float32), np.zeros(int(rng.uniform(0.15, 0.7) * 24000), np.float32)]
            a = resample_poly(np.concatenate(parts), 2, 3).astype(np.float32)
            a *= rng.uniform(0.5, 1.0)
            if rng.random() < 0.6:
                p = np.mean(a ** 2) + 1e-12
                a = a + rng.normal(0, np.sqrt(p / 10 ** (rng.uniform(15, 30) / 10)), a.shape).astype(np.float32)
            sf.write(path, np.clip(a, -1, 1), SR)
        man.append({"id": x["id"], "voice": x["voice"], "wavs": [{"path": str(path), "seconds": round(sf.info(path).duration, 2),
                                                                   "text": x["text"], "context": False, "pause_s": 0.0}]})
        if (k + 1) % 200 == 0:
            print(f"{k + 1}/{len(X)}", flush=True)
    (args.out / f"manifest_rb_{i}.jsonl").write_text("".join(json.dumps(m) + "\n" for m in man))
    print(f"{len(man)} -> {args.out}")


if __name__ == "__main__":
    main()
