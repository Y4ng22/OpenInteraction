p = "fdb_latent_vllm.py"
s = open(p).read()

a = 'CONDS = ["text", "rows", "rows+text", "swap", "swap+text"]'
assert a in s
s = s.replace(a, 'CONDS = ["text", "rows", "rows+text", "swap", "swap+text", "asr"]', 1)

doc = '''  swap+text   another item's mapped rows, then this item's objective
'''
assert doc in s
s = s.replace(doc, doc + '''  asr         the ASR route (token + transcript, as SALMONN-duo / NVIDIA / MoshiRAG): at the handoff, Whisper
              large-v3-turbo transcribes all the audio the frontend has heard so far (timed inside the backend job, so it
              counts in the latency) and the transcript is the user turn; no rows, no objective
''', 1)

b = '''        if self.cond in ("rows", "rows+text"):
            rows.on_unit = self.on_unit'''
assert b in s
s = s.replace(b, b + '''
        self.audio, self.asr, self.transcript = None, None, None
        if self.cond == "asr":
            from transformers import pipeline
            self.asr = pipeline("automatic-speech-recognition", model=str(args.asr_model), torch_dtype=torch.float16,
                                device=args.map_device)
            self.asr(np.zeros(16000, np.float32))  # warm up off the timed path''', 1)

c = '''    def __call__(self, messages, item):
        started = time.perf_counter()
        info = {}
        if self.cond == "text":'''
assert c in s
s = s.replace(c, '''    def __call__(self, messages, item):
        started = time.perf_counter()
        info = {}
        if self.cond == "asr":
            if len(messages) == 2 or self.transcript is None:  # first step of a handoff: transcribe what was heard
                heard = self.audio[: self.rows.n_audio * fd.SR]
                s0 = time.perf_counter()
                self.transcript = self.asr(heard.astype(np.float32), chunk_length_s=30, batch_size=4)["text"].strip()
                info = {"asr_s": round(time.perf_counter() - s0, 3), "asr_heard_s": round(len(heard) / fd.SR, 2),
                        "asr_text": self.transcript}
            msgs = copy.deepcopy(messages)
            msgs[1]["content"] = self.transcript
            text = self.tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
            ids = self.tok.encode(text, add_special_tokens=False)
            reply, n_prompt = self.completion(ids), len(ids)
            elapsed = time.perf_counter() - started
            self.log.append({**info, "prompt_tokens": n_prompt, "seconds": round(elapsed, 3)})
            return reply, None, elapsed
        if self.cond == "text":''', 1)

d = '''    def start_item(self, item_id, partner, system=None):
        self.srv.remove(self.files)'''
assert d in s
s = s.replace(d, d + '''
        self.transcript = None''', 1)

e = '''                backend.start_item(item["id"], partner.get(item["id"]), system)'''
assert e in s
s = s.replace(e, e + '''
                backend.audio = item["audio"]''', 1)

f = '''    ap.add_argument("--cond", choices=CONDS, required=True)'''
assert f in s
s = s.replace(f, f + '''
    ap.add_argument("--asr-model", type=Path, default=Path("/local/data/shared/huggingface_cache/hub/models--openai--whisper-large-v3-turbo/snapshots/41f01f3fe87f28c78e2fbf8b568835947dd65ed9"),
                    help="--cond asr: the speech recognizer (on --map-device)")''', 1)
if "import numpy as np" not in s.split("def rotate")[0]:
    s = s.replace("import torch\n", "import numpy as np\nimport torch\n", 1)
open(p, "w").write(s)
