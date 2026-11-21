#!/bin/bash
# Latent rows with mapper-codes (our round-2 mapper) and the probe v2 trigger, the same settings as -probe2-deleg
# (Matthew mapper) and -asrstream-probe2-deleg: the missing cell of the trigger x payload table.
# Second stack (frontend GPUs 0, 1; connector GPUs 2, 7, port 8203); our Qwen stays on 3-6.
cd /local/data/xy2764/fdb-latent
M="--matt --rows-until request-end"
P="--live probe --probe $PWD/probe/probe_v2.pkl --probe-checks 3 --probe-log $PWD/probe/probe_L27.pkl"
./serve_conn_b.sh && ./run_vllm_b.sh -probe2-deleg-codes rows $P --variant duplex-delegate $M --map /local/data/xy2764/mapper-ft/mapper-codes
S=$(cat logs-b/conn-server.pid); kill -- -$S 2>/dev/null; kill $S 2>/dev/null
echo codesprobe finished $(date)
