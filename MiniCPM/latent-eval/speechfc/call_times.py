"""CALL_TIMES=1 (imported by sfc_marker.py): when each tool call of the back end's reply is complete.

Every back-end request is streamed and each text chunk is timed (time.perf_counter):
  latent rows   kv_connector_client.RowsServer.load already streams; its _post response is wrapped to time the chunks
  ASR text      VllmLatentBackend.completion is replaced by the same request with "stream": true (same prompt, greedy)
The step's log gets call_end_before_done_s: for each </tool_call> in the reply, the seconds from its last character to
the end of the stream. Call k is then heard by the back end at latency_s - call_end_before_done_s[k] (latency_s is
done_s - request end, done_s is when the job returns, a few ms after the stream ends, so these are upper bounds)."""
import json
import time
import urllib.request

import fdb_latent_vllm as F

pc = time.perf_counter
LAST = {}
END_TAG = "</tool_call>"


def _record(marks, text, end):
    LAST.update(marks=marks, text=text, end=end)


class _Timed:
    """The streamed response of a completions request, its chunks timed as they are read."""

    def __init__(self, cm):
        self.cm, self.r, self.text, self.marks = cm, None, "", []

    def __enter__(self):
        self.r = self.cm.__enter__()
        return self

    def __exit__(self, *exc):
        _record(self.marks, self.text, pc())
        return self.cm.__exit__(*exc)

    def __iter__(self):
        for line in self.r:
            if line.startswith(b"data: ") and line[6:].strip() != b"[DONE]":
                try:
                    for ch in json.loads(line[6:]).get("choices", []):
                        if ch.get("text"):
                            self.text += ch["text"]
                            self.marks.append((pc(), len(self.text)))
                except ValueError:
                    pass
            yield line


def install_rows_server():
    import kv_connector_client as K
    if getattr(K.RowsServer, "_timed", False):
        return
    post = K.RowsServer._post

    def _post(self, body):
        cm = post(self, body)
        return _Timed(cm) if body.get("stream") else cm
    K.RowsServer._post, K.RowsServer._timed = _post, True


def completion(self, ids):
    body = {"model": "qwen3-14b", "prompt": ids, "max_tokens": self.max_tokens, "temperature": 0, "stream": True}
    req = urllib.request.Request(f"{self.url}/v1/completions", json.dumps(body).encode(), {"Content-Type": "application/json"})
    with _Timed(urllib.request.urlopen(req, timeout=300)) as r:
        for _ in r:
            pass
        return r.text


def call_ends(marks, text, end):
    out, pos = [], 0
    while True:
        k = text.find(END_TAG, pos)
        if k < 0:
            return out
        pos = k + len(END_TAG)
        t = next((t for t, n in marks if n >= pos), end)
        out.append(round(end - t, 4))


_call = F.VllmLatentBackend.__call__


def __call__(self, messages, item):
    install_rows_server()  # the client is imported in VllmLatentBackend.__init__, before any call
    LAST.clear()
    out = _call(self, messages, item)
    if LAST.get("marks") is not None and self.log:
        self.log[-1]["call_end_before_done_s"] = call_ends(LAST["marks"], LAST["text"], LAST["end"])
        self.log[-1]["streamed"] = True
    return out


F.VllmLatentBackend.completion = completion
F.VllmLatentBackend.__call__ = __call__
print("call_times: back-end replies streamed, tool-call end times logged", flush=True)
