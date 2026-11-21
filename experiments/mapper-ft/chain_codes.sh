#!/bin/bash
# Spelled-code data: TTS (GPUs 0, 1) -> configs -> rows (GPUs 0, 1). Qwen 8200 on 3-6 untouched.
cd /local/data/xy2764/mapper-ft
D=/local/data/xy2764/delegation-train
for k in 0 1; do CUDA_VISIBLE_DEVICES=$k /local/data/xy2764/envs/tts/bin/python tts_codes.py --tts codes/tts_codes.jsonl --out codes --shard $k/2 > codes/tts_$k.log 2>&1 & done
wait
/local/data/xy2764/envs/minicpmo/bin/python build_configs.py --final codes/final_with_codes.jsonl --tools $D/data/tools_split.jsonl --ids codes/ids_codes.txt --near 30 --backend-all --out codes/configs_codes.jsonl > codes/configs.log 2>&1 || exit 1
/local/data/xy2764/envs/minicpmo/bin/python -c "import json;print(\"\n\".join(json.loads(l)[\"key\"] for l in open(\"codes/configs_codes.jsonl\")))" > codes/keys_codes.txt
touch codes/configs.done
S=/local/data/shared/huggingface_cache/hub/models--openbmb--MiniCPM-o-4_5/snapshots/d59117d19ddb8a28a62f1b5f4e3b34ac48d510a4
FINAL=$PWD/codes/final_with_codes.jsonl EXTRA_MANIFESTS="$PWD/codes/manifest_codes_*.jsonl" CUDA_VISIBLE_DEVICES=0,1 OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 HF_HOME=/local/data/shared/huggingface_cache \
  /local/data/xy2764/envs/minicpmo/bin/python collect_rows_v3.py --src $S --lora $D/duplex/runs/ft_short --allow $D/duplex_full/allowed_banned_ids_v4.json --ids codes/keys_codes.txt --configs codes/configs_codes.jsonl --shard 0/1 --out rows > codes/collect.log 2>&1
touch codes/collect.done
