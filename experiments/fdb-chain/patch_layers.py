p = "fdb_latent_vllm.py"
s = open(p).read()
a = '''    def __init__(self, duplex, tok, hid_layer=None):
        self.duplex, self.tok, self.hook, self.state = duplex, tok, None, None
        decode = duplex.decoder.decode
        if hid_layer is not None:  # the last forward before a unit's first decode is its prefill: the probe's input
            def cap(module, inputs, output):
                self.state = output.hidden_states[hid_layer][0, -1].float().cpu()
            duplex.decoder.m.register_forward_hook(cap)'''
assert a in s
s = s.replace(a, '''    def __init__(self, duplex, tok, hid_layer=None, more_layers=()):
        self.duplex, self.tok, self.hook, self.state, self.states = duplex, tok, None, None, {}
        decode = duplex.decoder.decode
        if hid_layer is not None:  # the last forward before a unit's first decode is its prefill: the probe's input
            layers = sorted({hid_layer, *more_layers})

            def cap(module, inputs, output):
                self.states = {l: output.hidden_states[l][0, -1].float().cpu() for l in layers}
                self.state = self.states[hid_layer]
            duplex.decoder.m.register_forward_hook(cap)''', 1)
b = '''                    st["probe"][-1][name] = round(float(q["model"].predict_proba(clock.state.numpy()[None])[0, q["deleg"]]), 3)'''
assert b in s
s = s.replace(b, '''                    st["probe"][-1][name] = round(float(q["model"].predict_proba(clock.states[q["layer"]].numpy()[None])[0, q["deleg"]]), 3)''', 1)
c = '''            assert q["layer"] == probe["layer"], "a logged probe must read the same layer"
'''
assert c in s
s = s.replace(c, '', 1)
d = '''    clock = TokenClock(duplex, tok, probe["layer"] if probe else None) if args.live else None'''
assert d in s
s = s.replace(d, '''    clock = TokenClock(duplex, tok, probe["layer"] if probe else None,
                       [q["layer"] for _, q in getattr(args, "probe_log_models", [])]) if args.live else None''', 1)
open(p, "w").write(s)
