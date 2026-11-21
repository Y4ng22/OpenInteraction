"""The streaming-ASR route in fdb_latent_vllm.py's live loop: same as --cond asr (token + transcript, same frontend,
trigger, backend and tools), except that the transcript is what a streaming recognizer has emitted by the moment of
the handoff, instead of a Whisper pass over everything heard, run at the handoff.

The transcripts come from stream_asr.py (Kyutai STT 1B, emission time of every token in stream seconds). At a
handoff after n heard seconds, the backend gets every token emitted at or before n seconds; nothing is transcribed on
the timed path, so `asr_s` is the lookup only (about 0). fdb_latent_vllm.py itself is unchanged: this script swaps the
Whisper pipeline for the lookup and then runs its main().

    STREAM_ASR=kyutai_fdb.json python fdb_stream_asr.py --cond asr ... (all fdb_latent_vllm.py arguments)
"""
import json, os, sys

import transformers

import fdb_latent_vllm as F

TRANSCRIPTS = json.load(open(os.environ["STREAM_ASR"]))
CURRENT = {"id": None}


def text_until(item_id, t):
    toks = TRANSCRIPTS[item_id]["tokens"]
    return "".join(p for e, p in toks if p and e <= t + 1e-6).replace("▁", " ").strip()


class StreamedTranscript:
    def __call__(self, audio, **kw):
        return {"text": text_until(CURRENT["id"], len(audio) / F.fd.SR)}


_start = F.VllmLatentBackend.start_item


def start_item(self, item_id, partner, system=None):
    CURRENT["id"] = item_id
    r = _start(self, item_id, partner, system)
    if self.cond == "asr":  # set on the instance: the module-level pipeline patch alone did not take in the live run
        self.asr = StreamedTranscript()
    return r


F.VllmLatentBackend.start_item = start_item
transformers.pipeline = lambda *a, **k: StreamedTranscript()

if __name__ == "__main__":
    assert "--cond" in sys.argv and sys.argv[sys.argv.index("--cond") + 1] == "asr", "use --cond asr"
    F.main()
