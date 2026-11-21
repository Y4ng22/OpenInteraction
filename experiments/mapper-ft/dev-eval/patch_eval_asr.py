"""Add --asr to eval_dev.py: cond asr (the Kyutai transcript as the user text) and, per mapper m, m+asr (rows, then a
newline and the transcript, then the usual tail)."""
p = "eval_dev.py"
s = open(p).read()
s = s.replace('    ap.add_argument("--keys", type=Path, help="only these keys")\n',
              '    ap.add_argument("--keys", type=Path, help="only these keys")\n'
              '    ap.add_argument("--asr", type=Path, help="{id: transcript}: adds cond asr and, per mapper m, m+asr")\n')
s = s.replace('    conds = list(mappers) + (["text"] if args.text else [])\n',
              '    conds = list(mappers) + (["text"] if args.text else [])\n'
              '    asr = json.loads(args.asr.read_text()) if args.asr else None\n'
              '    if asr:\n        conds += ["asr"] + [m + "+asr" for m in mappers]\n')
old = '''                if c == "text":
                    cache, P = prefix(model, tok, head, text=r["user_text"])
                else:
                    cache, P = prefix(model, tok, head, rows=rows, mapper=mappers[c])
                txt = decode(model, tok, cache, P, tail_ids, args.max_new)'''
new = '''                t_ids = tail_ids
                if c == "text":
                    cache, P = prefix(model, tok, head, text=r["user_text"])
                elif c == "asr":
                    cache, P = prefix(model, tok, head, text=asr[r["id"]])
                elif c.endswith("+asr"):
                    cache, P = prefix(model, tok, head, rows=rows, mapper=mappers[c[:-4]])
                    t_ids = tok.encode("\\n" + asr[r["id"]], add_special_tokens=False) + tail_ids
                else:
                    cache, P = prefix(model, tok, head, rows=rows, mapper=mappers[c])
                txt = decode(model, tok, cache, P, t_ids, args.max_new)'''
assert old in s
s = s.replace(old, new)
open(p, "w").write(s)
print("patched")
