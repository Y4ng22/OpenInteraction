"""Speak the spelled-code requests (tts_codes.jsonl from gen_codes.py) with Kokoro, as DelegationSet's duplex/tts.py does
(16 kHz mono, one of the same 18 English voices chosen from the id, no inserted pause). Writes <out>/audio/<id>_0.wav and
<out>/manifest_codes_<shard>.jsonl in the manifest format collect_rows reads.

    python tts_codes.py --tts tts_codes.jsonl --out codes [--shard 0/1] [--limit N]
"""
import argparse, hashlib, json, random
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly

VOICES = ["af_heart", "af_bella", "af_nicole", "af_sarah", "af_sky", "af_aoede", "af_kore", "am_adam", "am_michael",
          "am_fenrir", "am_puck", "am_echo", "bf_emma", "bf_isabella", "bf_alice", "bm_george", "bm_lewis", "bm_daniel"]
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
        voice = random.Random(x["id"]).choice(VOICES)
        path = (args.out / "audio" / f"{x['id']}_0.wav").resolve()
        if not path.exists():
            audio = np.concatenate([r.audio.numpy() for r in pipe[voice[0]](x["text"], voice=voice)])
            sf.write(path, resample_poly(audio, 2, 3).astype(np.float32), SR)
        man.append({"id": x["id"], "voice": voice, "wavs": [{"path": str(path), "seconds": round(sf.info(path).duration, 2),
                                                             "text": x["text"], "context": False, "pause_s": 0.0}]})
        if (k + 1) % 200 == 0:
            print(f"{k + 1}/{len(X)}", flush=True)
    (args.out / f"manifest_codes_{i}.jsonl").write_text("".join(json.dumps(m) + "\n" for m in man))
    print(f"{len(man)} -> {args.out}")


if __name__ == "__main__":
    main()
