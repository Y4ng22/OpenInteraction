#!/bin/bash
# FD-Bench v3 once with the retrained mapper (mapper-ft/mapper-codes): same live loop as -name-deleg (delegate-only frontend,
# handoff when spawn_thinking is named, Matthew's settings), only --map changes. Then our Qwen back on 3-6.
cd /local/data/xy2764/fdb-latent
Q=$(cat /local/data/xy2764/logs/vllm.pid); kill -- -$(ps -o pgid= -p $Q | tr -d " ") 2>/dev/null; kill $Q 2>/dev/null
for i in $(seq 60); do ok=1; for g in 3 4 5 6; do [ $(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i $g) -lt 500 ] || ok=0; done; [ $ok = 1 ] && break; sleep 5; done
M="--matt --rows-until request-end"
./serve_conn.sh && ./run_vllm.sh -name-deleg-codes rows --live name --variant duplex-delegate $M --map /local/data/xy2764/mapper-ft/mapper-codes
S=$(cat logs/conn-server.pid); kill -- -$S 2>/dev/null; kill $S 2>/dev/null
for i in $(seq 60); do [ $(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i 5) -lt 500 ] && [ $(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i 6) -lt 500 ] && break; sleep 5; done
./restart_vllm.sh; echo codesmap finished $(date)
