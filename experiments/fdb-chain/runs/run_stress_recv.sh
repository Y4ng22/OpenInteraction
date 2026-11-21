#!/bin/bash
B=/local/data/xy2764; D=$B/fdb-latent; O=$D/stress-latent
source $B/envs/minicpmo/bin/activate
cd $D/code/fdb-chain
python stress_latent_vllm.py receiver --out $O --url http://127.0.0.1:8203 \
  --receiver /local/data/shared/huggingface_cache/hub/models--Qwen--Qwen3-14B/snapshots/40c069824f4251a91eefaf281ebe4c544efd3e18 > $O/receiver.log 2>&1 || { echo receiver FAILED; exit 1; }
python stress_latent_vllm.py report --out $O
S=$(cat $D/logs-b/conn-server.pid); kill -- -$S 2>/dev/null; kill $S 2>/dev/null
echo stress finished $(date)
