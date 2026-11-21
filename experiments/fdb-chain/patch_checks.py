p = "fdb_latent_vllm.py"
s = open(p).read()
a = '''          "unit_first": False, "prev_listen": True, "probe": []}'''
assert a in s
s = s.replace(a, '''          "unit_first": False, "prev_listen": True, "probe": [], "reply_checks": 0, "opened_in_reply": False}''', 1)
b = '''        if st["unit_first"]:
            st["unit_first"] = False
            if trigger == "probe" and tid != duplex.listen_token_id and st["prev_listen"] and not handoffs \\
                    and st["early"] is None:
                p = float(probe["model"].predict_proba(clock.state.numpy()[None])[0, probe["deleg"]])
                st["probe"].append({"s": round(now - t0, 3), "p": round(p, 3)})'''
assert b in s, "check block"
s = s.replace(b, '''        if st["unit_first"]:
            st["unit_first"] = False
            if st["prev_listen"]:  # a reply starts in this unit
                st["reply_checks"], st["opened_in_reply"] = 0, False
            # --probe-checks > 1: check again at the start of the reply's next units, while no unit before has opened a
            # tool call (the state then holds none of the call's text); 1 (default) checks only the reply's first unit
            more = 0 < st["reply_checks"] < args.probe_checks and not st["opened_in_reply"]
            if trigger == "probe" and tid != duplex.listen_token_id and (st["prev_listen"] or more) and not handoffs \\
                    and st["early"] is None:
                st["reply_checks"] += 1
                p = float(probe["model"].predict_proba(clock.state.numpy()[None])[0, probe["deleg"]])
                st["probe"].append({"s": round(now - t0, 3), "p": round(p, 3), "k": st["reply_checks"]})''', 1)
c = '''        if tid == TOOL_OPEN_ID:
            st["open"].append(now)'''
assert c in s, "open"
s = s.replace(c, c + '''
            st["opened_in_reply"] = True''', 1)
d = '''    ap.add_argument("--probe", type=Path, help="delegation probe (probe_fit.py pickle) for --live probe")'''
assert d in s
s = s.replace(d, d + '''
    ap.add_argument("--probe-checks", type=int, default=1,
                    help="--live probe: checks per reply, one at the start of each unit from the reply's first, until a "
                         "tool call opens (default 1: the reply's first unit only)")''', 1)
open(p, "w").write(s)
