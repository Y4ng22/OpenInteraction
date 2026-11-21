"""Reference only (an upper bound, not a deployable route): the --cond asr route of fdb_latent_vllm.py with a perfect
transcript. At the handoff the backend gets the benchmark's own script of the user's words (metadata.json dialogue
user turns, as written there) instead of a Whisper pass. Everything else (frontend, trigger, backend, tools, timing) is
the ASR route's. Used to see how far any handoff that carries the words can go with this backend.

    python fdb_gold_text.py --cond asr ... (all fdb_latent_vllm.py arguments)
"""
import json, sys
from pathlib import Path

import transformers

import fdb_latent_vllm as F

CURRENT = {"id": None}
DATA = Path(sys.argv[sys.argv.index("--data-dir") + 1])


class GoldTranscript:
    def __call__(self, audio, **kw):
        m = json.loads((DATA / CURRENT["id"] / "metadata.json").read_text())
        return {"text": " ".join(t["user"] for t in m["dialogue"] if t.get("user"))}


_start = F.VllmLatentBackend.start_item


def start_item(self, item_id, partner, system=None):
    CURRENT["id"] = item_id
    r = _start(self, item_id, partner, system)
    if self.cond == "asr":  # set on the instance: the module-level pipeline patch alone did not take in the live run
        self.asr = GoldTranscript()
    return r


F.VllmLatentBackend.start_item = start_item
transformers.pipeline = lambda *a, **k: GoldTranscript()

if __name__ == "__main__":
    assert "--cond" in sys.argv and sys.argv[sys.argv.index("--cond") + 1] == "asr", "use --cond asr"
    F.main()
