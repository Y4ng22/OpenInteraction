#!/bin/bash
# Matthew's settings (--matt): stop our Qwen on 3-6, start the connector server on 5, 6, smoke 3 items, full run
# (rows, text, swap), then stop the connector and restart our Qwen.
cd /local/data/xy2764/fdb-latent
Q=$(cat /local/data/xy2764/logs/vllm.pid); kill $Q
for i in $(seq 90); do busy=0; for g in 3 4 5 6; do [ $(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i $g) -gt 500 ] && busy=1; done; [ $busy = 0 ] && break; sleep 5; done
echo "qwen stopped $(date)"
./serve_conn.sh || exit 1
M="--matt --rows-until request-end"
./run_vllm.sh -matt-smoke "rows text" --limit 3 $M; echo "smoke done $(date)"
./run_vllm.sh -matt "rows text swap" $M
S=$(cat logs/conn-server.pid); kill -- -$S 2>/dev/null; kill $S 2>/dev/null
for i in $(seq 60); do [ $(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i 5) -lt 500 ] && [ $(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i 6) -lt 500 ] && break; sleep 5; done
rm -rf /dev/shm/latent-kv-$USER
./restart_vllm.sh; echo vllm restarted $(date)
