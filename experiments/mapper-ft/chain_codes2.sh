#!/bin/bash
# GPUs 0, 1 were taken by another user: stop our Qwen 8200, collect the code rows on 3-6 (two shards).
cd /local/data/xy2764/mapper-ft
Q=$(cat /local/data/xy2764/logs/vllm.pid); kill -- -$(ps -o pgid= -p $Q | tr -d " ") 2>/dev/null; kill $Q 2>/dev/null
for i in $(seq 60); do ok=1; for g in 3 4 5 6; do [ $(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i $g) -lt 500 ] || ok=0; done; [ $ok = 1 ] && break; sleep 5; done
D=/local/data/xy2764/delegation-train
S=/local/data/shared/huggingface_cache/hub/models--openbmb--MiniCPM-o-4_5/snapshots/d59117d19ddb8a28a62f1b5f4e3b34ac48d510a4
for k in 0 1; do g=$([ $k = 0 ] && echo 3,4 || echo 5,6)
  FINAL=$PWD/codes/final_with_codes.jsonl EXTRA_MANIFESTS="$PWD/codes/manifest_codes_*.jsonl" CUDA_VISIBLE_DEVICES=$g OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 HF_HOME=/local/data/shared/huggingface_cache \
    /local/data/xy2764/envs/minicpmo/bin/python collect_rows_v3.py --src $S --lora $D/duplex/runs/ft_short --allow $D/duplex_full/allowed_banned_ids_v4.json --ids codes/keys_codes.txt --configs codes/configs_codes.jsonl --shard $k/2 --out rows > codes/collect_$k.log 2>&1 &
done
wait
touch codes/collect.done
