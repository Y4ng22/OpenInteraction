"""Make failed latent loads visible (imported by sfc_marker.py and fdb_marker.py).

latent_kv_connector2 cannot fail a request from its worker: when the worker's load of the rows raises (on 11/28 it was CUDA
OOM at --gpu-memory-utilization 0.97 for rows >= ~560), it logs worker_error, writes nothing, and the back end decodes from
whatever KV the blocks held before, i.e. an earlier item's rows. That is silent in the results. Here every load's seed (the
connector logs it with each load) is kept in the step's log as conn_seed, and audit() checks a results file against the
connector's worker logs (logs/conn-rank*.jsonl): any step whose seed has a worker_error is reported.
    python load_guard.py <results.jsonl> [<results.jsonl> ...]      (audit; exit 1 if any load failed)
"""
import json
import sys
from pathlib import Path

LOGS = [Path("/local/data/xy2764/fdb-latent/logs/conn-rank0.jsonl"), Path("/local/data/xy2764/fdb-latent/logs/conn-rank1.jsonl")]
LAST = {}


def install():
    import fdb_latent_vllm as F
    _call = F.VllmLatentBackend.__call__

    def __call__(self, messages, item):
        srv = getattr(self, "srv", None)
        if srv is not None and not getattr(type(srv), "_guarded", False):
            load = type(srv).load

            def guarded_load(s, *a, **k):
                out = load(s, *a, **k)
                LAST["seed"] = out.get("seed")
                return out
            type(srv).load, type(srv)._guarded = guarded_load, True
        LAST.clear()
        out = _call(self, messages, item)
        if LAST.get("seed") is not None and self.log:
            self.log[-1]["conn_seed"] = LAST["seed"]
        return out
    F.VllmLatentBackend.__call__ = __call__


def failed_seeds():
    bad = {}
    for p in LOGS:
        if not p.exists():
            continue
        for line in p.open():
            if '"worker_error"' in line:
                r = json.loads(line)
                bad[r.get("seed")] = r["worker_error"][:120]
    return bad


def audit(paths):
    bad, n_bad = failed_seeds(), 0
    for p in paths:
        steps = missing = 0
        hits = []
        for line in open(p):
            r = json.loads(line)
            for h in r.get("handoffs") or []:
                for s in h.get("steps") or []:
                    if "rows_len" not in s:
                        continue
                    steps += 1
                    if s.get("conn_seed") is None:
                        missing += 1
                    elif s["conn_seed"] in bad:
                        hits.append((r.get("index", r.get("id")), s.get("rows_len"), bad[s["conn_seed"]]))
        n_bad += len(hits)
        print(f"{p}: {steps} latent loads, {missing} without a seed, {len(hits)} failed on the worker {hits[:10]}")
    return n_bad


if __name__ == "__main__":
    sys.exit(1 if audit(sys.argv[1:]) else 0)
else:
    install()
