#!/bin/bash
# After the split-setup collectors finish: rows of the split items whose whole job goes to the backend (id~all).
cd /local/data/xy2764/mapper-ft
while pgrep -f "^/local/data/xy2764/envs/minicpmo/bin/python collect_rows.py" > /dev/null; do sleep 60; done
S=/local/data/shared/huggingface_cache/hub/models--openbmb--MiniCPM-o-4_5/snapshots/d59117d19ddb8a28a62f1b5f4e3b34ac48d510a4
D=/local/data/xy2764/delegation-train
for k in 0 1; do g=$([ $k = 0 ] && echo 3,4 || echo 5,6)
  CUDA_VISIBLE_DEVICES=$g OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 HF_HOME=/local/data/shared/huggingface_cache /local/data/xy2764/envs/minicpmo/bin/python collect_rows_v2.py --src $S --lora $D/duplex/runs/ft_short --allow $D/duplex_full/allowed_banned_ids_v4.json --ids ids_all.txt --configs configs.jsonl --shard $k/2 --out rows > collect_all_$k.log 2>&1 &
done
wait
echo done > collect_all.done
