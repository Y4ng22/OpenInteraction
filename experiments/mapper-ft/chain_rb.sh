#!/bin/bash
# Robust-speech round, data side, on GPUs 0, 1 (free; 3-6 run the FD-Bench/BFCL chain): Kokoro + augmentation, then
# frontend rows for the 2,150 rb keys (one shard on 0,1). touches rb/collect.done.
cd /local/data/xy2764/mapper-ft
for k in 0 1; do CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=8 /local/data/xy2764/envs/tts/bin/python tts_rb.py --tts rb/tts_rb.jsonl --out rb --shard $k/2 > rb/tts_$k.log 2>&1 & done
wait
cat rb/manifest_rb_*.jsonl | wc -l > rb/tts.done
D=/local/data/xy2764/delegation-train
S=/local/data/shared/huggingface_cache/hub/models--openbmb--MiniCPM-o-4_5/snapshots/d59117d19ddb8a28a62f1b5f4e3b34ac48d510a4
FINAL=$PWD/rb/final_rb.jsonl EXTRA_MANIFESTS="$PWD/rb/manifest_rb_*.jsonl" CUDA_VISIBLE_DEVICES=0,1 OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 HF_HOME=/local/data/shared/huggingface_cache \
  /local/data/xy2764/envs/minicpmo/bin/python collect_rows_v3.py --src $S --lora $D/duplex/runs/ft_short --allow $D/duplex_full/allowed_banned_ids_v4.json --ids rb/keys_rb.txt --configs rb/configs_rb.jsonl --shard 0/1 --out rows > rb/collect.log 2>&1
touch rb/collect.done
