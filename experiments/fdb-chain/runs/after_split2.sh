#!/bin/bash
# FD-Bench split, frontend holding 5 tools (60 of 100 items need a tool it lacks): live probe run, as after_probe.sh.
# Connector on 5, 6 (serve_conn.sh), frontend and mapper on 3, 4 (run_vllm.sh). Our Qwen on 3-6 is stopped first.
cd /local/data/xy2764/fdb-latent
kill -- -$(ps -o pgid= -p 585784 | tr -d " ") 2>/dev/null; kill 585784 2>/dev/null
for i in $(seq 60); do ok=1; for g in 3 4 5 6; do [ $(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i $g) -lt 500 ] || ok=0; done; [ $ok = 1 ] && break; sleep 5; done
./serve_conn.sh || exit 1
M="--matt --rows-until request-end"; P="--probe $PWD/probe/probe_L27.pkl"
./run_vllm.sh -probe-split2 rows --live probe $P --variant duplex-split \
  --frontend-tools add_to_cart,modify_autopay,search_apartments,search_flights,search_products $M
S=$(cat logs/conn-server.pid); kill -- -$S 2>/dev/null; kill $S 2>/dev/null
echo split2 finished $(date)
