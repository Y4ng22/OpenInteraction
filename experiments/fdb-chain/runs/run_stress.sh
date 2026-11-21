#!/bin/bash
# Stress through the latent route (stress_latent_vllm.py): sender on GPUs 0, 1; connector (serve_conn_b.sh) on 2, 7, port 8203.
B=/local/data/xy2764; D=$B/fdb-latent; O=$D/stress-latent
source $B/envs/minicpmo/bin/activate
cd $D/code/fdb-chain
mkdir -p $O
./../../serve_conn_b.sh > $O/conn.out 2>&1 &
CUDA_VISIBLE_DEVICES=0,1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True python stress_latent_vllm.py sender --out $O \
  --src /local/data/shared/huggingface_cache/hub/models--openbmb--MiniCPM-o-4_5/snapshots/d59117d19ddb8a28a62f1b5f4e3b34ac48d510a4 \
  --lora $B/delegation-train/duplex/runs/ft_short --allow $B/delegation-train/duplex_full/allowed_banned_ids_v4.json \
  --map /local/data/shared/latent-kv-mapper-ms7280 --map-device cuda:1 > $O/sender.log 2>&1 || { echo sender FAILED; exit 1; }
wait
grep -q up $O/conn.out || { echo connector FAILED; exit 1; }
python stress_latent_vllm.py receiver --out $O --url http://127.0.0.1:8203 \
  --receiver /local/data/shared/huggingface_cache/hub/models--Qwen--Qwen3-14B/snapshots/40c069824f4251a91eefaf281ebe4c544efd3e18 > $O/receiver.log 2>&1 || { echo receiver FAILED; exit 1; }
python stress_latent_vllm.py report --out $O
S=$(cat $D/logs-b/conn-server.pid); kill -- -$S 2>/dev/null; kill $S 2>/dev/null
echo stress finished $(date)
