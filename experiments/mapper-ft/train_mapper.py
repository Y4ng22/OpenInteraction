"""Continue training the kd-r32-ftd-s1 mapper's rank-32 correction on DelegationSet handoffs (W0 frozen, Qwen3-14B frozen).

Same objective as Matthew's train_map.py (step 3): the student is frozen Qwen3-14B with the item's mapped sender rows
spliced in place of the user's words; the teacher is the same model reading the correct text (teacher_hf.py). Loss =
cross-entropy of the student against the teacher's renormalized top-20 distribution at every teacher response token,
averaged per backend step, then over the item's steps (so the short stop-decision step weighs as much as a call step).
The backend steps after the first see the earlier calls and simulated results as text, and the same rows.

Mapper, as kv_mapper_standalone.KVMapper: for receiver layer l and kind,
    base = bf16((x - mean_x) @ W0 + mean_y)                      frozen
    rows = bf16(base + std_y * (((x - c_mean_x) / c_std_x) @ A @ B))   A, B trained, initialised from --init
Only items whose teacher is right (ok: every needed call, none extra) and whose rows exist are used; items with several
calls appear --multi-weight times per epoch. Validation: KL and top-1 agreement on dev items.

Writes <out>/{best,last}.pt (A, B), <out>/train.jsonl, and with `export` a mapper folder in KVMapper's format
(correction.safetensors written, w0.safetensors linked, config.json and kv_mapper_standalone.py copied).

    python train_mapper.py train --qwen <Qwen3-14B> --init <mapper folder> --rows rows/ --teacher teacher/ --out run/
    python train_mapper.py export --init <mapper folder> --out run/ --to mapper-new/
"""
import argparse
import json
import math
import os
import random
import shutil
import time
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file
from transformers import AutoModelForCausalLM, AutoTokenizer, DynamicCache

LAYERS, KINDS, HEAD_DIM, ROPE_THETA = 40, ("keys", "values"), 128, 1_000_000.0


def rotate(keys, positions, sign=1):
    inv_freq = 1.0 / (ROPE_THETA ** (torch.arange(0, HEAD_DIM, 2, dtype=torch.float64) / HEAD_DIM))
    ang = positions.to(torch.float64)[:, None] * inv_freq[None, :]
    ang = torch.cat((ang, ang), dim=-1)
    cos, sin = ang.cos().float().to(keys.device), ang.sin().float().to(keys.device)
    k = keys.float()
    h = k.shape[-1] // 2
    return k * cos + torch.cat((-k[..., h:], k[..., :h]), dim=-1) * sin * sign


class Mapper(torch.nn.Module):
    def __init__(self, folder, devices):
        super().__init__()
        w0 = load_file(str(Path(folder) / "w0.safetensors"))
        corr = load_file(str(Path(folder) / "correction.safetensors"))
        self.devices = devices
        self.cols = [w0[f"cols.{l}"].long() for l in range(LAYERS)]
        self.a, self.b = torch.nn.ParameterDict(), torch.nn.ParameterDict()
        self.fixed = {}
        for kind in KINDS:
            for l in range(LAYERS):
                d = devices[l]
                self.a[f"{kind}{l}"] = torch.nn.Parameter(corr[f"corr.{kind}.{l}.a"].float().to(d))
                self.b[f"{kind}{l}"] = torch.nn.Parameter(corr[f"corr.{kind}.{l}.b"].float().to(d))
                self.fixed[kind, l] = {n: w0[f"w0.{kind}.{l}.{n}"].float().to(d) for n in ("weight", "mean_x", "mean_y")}
                self.fixed[kind, l].update({"c_" + n: corr[f"corr.{kind}.{l}.{n}"].float().to(d) for n in ("mean_x", "std_x", "std_y")})

    def layer(self, kind, l, x):
        """x: sender rows of one kind, flattened [n, 36*1024] on the CPU -> [8, n, 128] fp32 on layer l's device (with grad)."""
        d, p = self.devices[l], self.fixed[kind, l]
        xs = x[:, self.cols[l]].to(d).float()
        with torch.no_grad():
            base = ((xs - p["mean_x"]) @ p["weight"] + p["mean_y"]).to(torch.bfloat16).float()
        c = ((xs - p["c_mean_x"]) / p["c_std_x"]) @ self.a[f"{kind}{l}"] @ self.b[f"{kind}{l}"] * p["c_std_y"]
        y = base + c
        n = y.shape[0]
        return y.reshape(n, -1, HEAD_DIM).permute(1, 0, 2)


def flat(t):
    n = t.shape[2]
    return t.permute(2, 0, 1, 3).reshape(n, -1)


def load_items(teacher_dir, rows_dir, split):
    """Teacher records (keyed by config key: id or id~all) that are right and have rows; one per key."""
    items = {}
    for f in sorted(Path(teacher_dir).glob("teacher_*.jsonl")):
        for r in map(json.loads, f.read_text().splitlines()):
            k = r.get("key", r["id"])
            if r["split"] == split and r["ok"] and (Path(rows_dir) / f"{k}.pt").exists():
                items[k] = dict(r, key=k)
    return [items[k] for k in sorted(items)]


def item_loss(model, tok, mapper, item, rows_dir, train):
    """Mean over the item's backend steps of the per-token cross-entropy against the teacher; backward per step if train.
    Returns (loss, kl, agreement) as floats."""
    sender = torch.load(Path(rows_dir) / f"{item['key']}.pt")
    x = {"keys": flat(sender["keys"]), "values": flat(sender["values"])}
    dev0 = next(model.model.layers[0].parameters()).device
    head_ids = tok.encode(item["steps"][0]["head"], add_special_tokens=False)
    with torch.no_grad():
        hc = DynamicCache()
        model(input_ids=torch.tensor([head_ids], device=dev0), past_key_values=hc, use_cache=True)
        head_kv = [(hc.layers[l].keys, hc.layers[l].values) if hasattr(hc, "layers") else (hc.key_cache[l], hc.value_cache[l]) for l in range(LAYERS)]
    P, steps = len(head_ids), item["steps"]
    tot = {"ce": 0.0, "kl": 0.0, "agree": 0.0}
    for s in steps:
        assert s["head"] == steps[0]["head"]
        resp = s["tokens"]
        if not resp:
            continue
        cache = DynamicCache()
        n = None
        for l in range(LAYERS):
            k, v = mapper.layer("keys", l, x["keys"]), mapper.layer("values", l, x["values"])
            n = k.shape[1]
            k = rotate(k, torch.arange(P, P + n)).to(torch.bfloat16)
            hk, hv = head_kv[l]
            cache.update(torch.cat([hk, k[None].to(hk.device)], 2), torch.cat([hv, v[None].to(torch.bfloat16).to(hv.device)], 2), l)
        tail = tok.encode(s["tail"], add_special_tokens=False)
        ids = tail + resp[:-1]
        pos = torch.arange(P + n, P + n + len(ids))
        with torch.set_grad_enabled(train):
            out = model(input_ids=torch.tensor([ids], device=dev0), past_key_values=cache, position_ids=pos[None].to(dev0),
                        cache_position=pos.to(dev0), use_cache=True, logits_to_keep=len(resp))
            lp_s = out.logits[0].float().log_softmax(-1)
            top_ids = torch.tensor(s["top_ids"], device=lp_s.device)
            p_t = torch.tensor(s["top_lp"], device=lp_s.device).softmax(-1)
            ce = -(p_t * lp_s.gather(1, top_ids)).sum(-1)
            ent = -(p_t * p_t.clamp_min(1e-12).log()).sum(-1)
            loss = ce.mean() / len(steps)
            if train:
                loss.backward()
        tot["ce"] += loss.item()
        tot["kl"] += (ce - ent).mean().item() / len(steps)
        tot["agree"] += (lp_s.argmax(-1).cpu() == torch.tensor(resp)).float().mean().item() / len(steps)
    return tot["ce"], tot["kl"], tot["agree"]


def save_ckpt(mapper, path, extra):
    torch.save({"a": {k: v.detach().cpu() for k, v in mapper.a.items()}, "b": {k: v.detach().cpu() for k, v in mapper.b.items()}, **extra}, path)


def cmd_train(args):
    tok = AutoTokenizer.from_pretrained(args.qwen)
    gpus = list(range(torch.cuda.device_count()))
    model = AutoModelForCausalLM.from_pretrained(args.qwen, torch_dtype=torch.bfloat16, attn_implementation="sdpa",
                                                 device_map="auto", max_memory={g: f"{args.max_mem}GiB" for g in gpus}).eval()
    for p in model.parameters():
        p.requires_grad_(False)
    devices = [next(model.model.layers[l].parameters()).device for l in range(LAYERS)]
    mapper = Mapper(args.init, devices)
    train = load_items(args.teacher, args.rows, args.train_split)
    val = load_items(args.teacher, args.rows, "dev")
    rng = random.Random(args.seed)
    val = rng.sample(val, min(args.val_items, len(val)))
    if args.limit:
        train = train[: args.limit]
    multi = [it for it in train if len(it["needed"]) > 1]
    print(f"{len(train)} train items ({len(multi)} with several calls, repeated x{args.multi_weight}), {len(val)} validation items", flush=True)
    train = train + multi * (args.multi_weight - 1)
    params = list(mapper.a.values()) + list(mapper.b.values())
    opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=0.0)
    total = max(1, args.epochs * len(train) // args.batch)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / args.warmup) * 0.5 * (1 + math.cos(math.pi * min(s, total) / total)))
    args.out.mkdir(parents=True, exist_ok=True)
    log = args.out / "train.jsonl"

    def evaluate():
        kl = ag = 0.0
        for it in val:
            _, k, a = item_loss(model, tok, mapper, it, args.rows, False)
            kl, ag = kl + k, ag + a
        return kl / len(val), ag / len(val)

    kl0, ag0 = evaluate()
    best = kl0
    print(f"step 0: val KL {kl0:.4f}, agreement {ag0:.3f}", flush=True)
    with log.open("a") as f:
        f.write(json.dumps({"step": 0, "val_kl": kl0, "val_agree": ag0}) + "\n")
    step, t0, run = 0, time.time(), [0.0, 0.0, 0]
    for epoch in range(args.epochs):
        order = train[:]
        rng.shuffle(order)
        for a in range(0, len(order) - args.batch + 1, args.batch):
            for it in order[a:a + args.batch]:
                ce, _, ag = item_loss(model, tok, mapper, it, args.rows, True)
                run = [run[0] + ce, run[1] + ag, run[2] + 1]
            for p in params:
                if p.grad is not None:
                    p.grad.div_(args.batch)
            torch.nn.utils.clip_grad_norm_(params, args.clip)
            opt.step()
            sched.step()
            opt.zero_grad(set_to_none=True)
            step += 1
            if step % args.log_every == 0:
                print(f"step {step}/{total} epoch {epoch}: train loss {run[0] / run[2]:.4f}, agreement {run[1] / run[2]:.3f}, "
                      f"lr {sched.get_last_lr()[0]:.2e}, {time.time() - t0:.0f}s", flush=True)
                run = [0.0, 0.0, 0]
            if step % args.val_every == 0 or step == total:
                kl, ag = evaluate()
                rec = {"step": step, "epoch": epoch, "val_kl": kl, "val_agree": ag, "s": round(time.time() - t0)}
                print(f"step {step}: val KL {kl:.4f}, agreement {ag:.3f}", flush=True)
                with log.open("a") as f:
                    f.write(json.dumps(rec) + "\n")
                save_ckpt(mapper, args.out / "last.pt", rec)
                if kl < best:
                    best = kl
                    save_ckpt(mapper, args.out / "best.pt", rec)
            if args.max_steps and step >= args.max_steps:
                break
        if args.max_steps and step >= args.max_steps:
            break
    print(f"done: best val KL {best:.4f} (start {kl0:.4f})", flush=True)


def cmd_export(args):
    init = Path(args.init)
    ck = torch.load(args.out / args.ckpt)
    corr = load_file(str(init / "correction.safetensors"))
    for kind in KINDS:
        for l in range(LAYERS):
            corr[f"corr.{kind}.{l}.a"] = ck["a"][f"{kind}{l}"].float().contiguous()
            corr[f"corr.{kind}.{l}.b"] = ck["b"][f"{kind}{l}"].float().contiguous()
    args.to.mkdir(parents=True, exist_ok=True)
    save_file(corr, str(args.to / "correction.safetensors"))
    if not (args.to / "w0.safetensors").exists():
        os.symlink((init / "w0.safetensors").resolve(), args.to / "w0.safetensors")
    shutil.copy(init / "kv_mapper_standalone.py", args.to / "kv_mapper_standalone.py")
    cfg = json.loads((init / "config.json").read_text())
    cfg["continued_from"] = str(init)
    cfg["continued_checkpoint"] = {k: v for k, v in ck.items() if k not in ("a", "b")}
    (args.to / "config.json").write_text(json.dumps(cfg, indent=1))
    print(f"exported {args.out / args.ckpt} to {args.to}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["train", "export"])
    ap.add_argument("--qwen")
    ap.add_argument("--init", required=True)
    ap.add_argument("--rows", type=Path)
    ap.add_argument("--teacher", type=Path)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--to", type=Path)
    ap.add_argument("--ckpt", default="best.pt")
    ap.add_argument("--max-mem", type=float, default=70)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--warmup", type=int, default=30)
    ap.add_argument("--clip", type=float, default=1.0)
    ap.add_argument("--val-every", type=int, default=100)
    ap.add_argument("--val-items", type=int, default=150)
    ap.add_argument("--log-every", type=int, default=10)
    ap.add_argument("--limit", type=int)
    ap.add_argument("--max-steps", type=int)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--train-split", default="train", help="smoke tests only: train on another split")
    ap.add_argument("--multi-weight", type=int, default=2, help="items whose backend job has several calls appear this many times per epoch")
    args = ap.parse_args()
    {"train": cmd_train, "export": cmd_export}[args.cmd](args)


if __name__ == "__main__":
    main()
