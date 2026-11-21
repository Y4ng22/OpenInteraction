p = "fdb_latent_vllm.py"
s = open(p).read()
a = '''                st["probe"].append({"s": round(now - t0, 3), "p": round(p, 3), "k": st["reply_checks"]})'''
assert a in s
s = s.replace(a, a + '''
                for name, q in getattr(args, "probe_log_models", []):  # logged only, never trigger anything
                    st["probe"][-1][name] = round(float(q["model"].predict_proba(clock.state.numpy()[None])[0, q["deleg"]]), 3)''', 1)
b = '''    ap.add_argument("--probe-checks", type=int, default=1,'''
assert b in s
s = s.replace(b, '''    ap.add_argument("--probe-log", type=Path, nargs="*", default=[],
                    help="--live probe: more probe pickles scored at every check and logged (p_<file stem>), never used")
''' + b, 1)
c = '''        probe["deleg"] = list(probe["model"].classes_).index("delegate")'''
assert c in s
s = s.replace(c, c + '''
        args.probe_log_models = []
        for f in args.probe_log:
            q = pickle.loads(f.read_bytes())
            assert q["layer"] == probe["layer"], "a logged probe must read the same layer"
            q["deleg"] = list(q["model"].classes_).index("delegate")
            args.probe_log_models.append(("p_" + f.stem, q))''', 1)
open(p, "w").write(s)
