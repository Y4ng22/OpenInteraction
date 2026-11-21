#!/bin/bash
# Full vLLM-connector run, then stop the connector server and restart our usual vLLM on GPUs 3-6.
cd /local/data/xy2764/fdb-latent
./run_vllm.sh "" all
S=$(cat logs/conn-server.pid); kill -- -$S 2>/dev/null; kill $S 2>/dev/null
for i in $(seq 60); do [ $(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i 5) -lt 500 ] && [ $(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i 6) -lt 500 ] && break; sleep 5; done
rm -rf /dev/shm/latent-kv-$USER
./restart_vllm.sh; echo vllm restarted $(date)
