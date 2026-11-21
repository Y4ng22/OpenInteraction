#!/bin/bash
# Overnight: wait for the deploy-config features, fit probe v2 (probe_v2.py, DelegationSet only), then the two frozen
# FD-Bench runs in parallel (split2 on 3-6, delegate-only on 0,1 + 2,7), then our Qwen back on 3-6.
B=/local/data/xy2764; D=$B/fdb-latent; DT=$B/delegation-train/duplex
cd $D
until [ $(cat $DT/collect_cfg_0.out $DT/collect_cfg_1.out 2>/dev/null | grep -c "done") -ge 2 ]; do sleep 60; done
echo features done $(date)
until grep -q finished asr2.out 2>/dev/null; do sleep 60; done   # the ASR run holds 3-6 until it ends
echo asr run done $(date)
$B/envs/minicpmo/bin/python probe/probe_v2.py --out probe/probe_v2.pkl --report probe/probe_v2.json > probe/probe_v2.log 2>&1 || { echo probe_v2 FAILED; exit 1; }
K=$($B/envs/minicpmo/bin/python -c "import pickle; print(pickle.load(open('probe/probe_v2.pkl','rb'))['checks'])")
echo probe v2 fitted, checks $K $(date)
Q=$(cat $B/logs/vllm.pid); kill -- -$(ps -o pgid= -p $Q | tr -d " ") 2>/dev/null; kill $Q 2>/dev/null
for i in $(seq 60); do ok=1; for g in 0 1 2 3 4 5 6 7; do [ $(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i $g) -lt 500 ] || ok=0; done; [ $ok = 1 ] && break; sleep 5; done
M="--matt --rows-until request-end"
P="--live probe --probe $D/probe/probe_v2.pkl --probe-checks $K --probe-log $D/probe/probe_L27.pkl"
( ./serve_conn.sh && ./run_vllm.sh -probe2-split2 rows $P --variant duplex-split \
    --frontend-tools add_to_cart,modify_autopay,search_apartments,search_flights,search_products $M ) > probe2-split2.out 2>&1 &
( ./serve_conn_b.sh && ./run_vllm_b.sh -probe2-deleg rows $P --variant duplex-delegate $M ) > probe2-deleg.out 2>&1 &
wait
for f in logs/conn-server.pid logs-b/conn-server.pid; do S=$(cat $f); kill -- -$S 2>/dev/null; kill $S 2>/dev/null; done
for i in $(seq 60); do ok=1; for g in 3 4 5 6; do [ $(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i $g) -lt 500 ] || ok=0; done; [ $ok = 1 ] && break; sleep 5; done
./restart_vllm.sh; echo overnight finished $(date)
