#!/bin/bash
# train -> export -> restart the Qwen 8200 server on GPUs 3-6
cd /local/data/xy2764/mapper-ft
Q=/local/data/shared/huggingface_cache/hub/models--Qwen--Qwen3-14B/snapshots/40c069824f4251a91eefaf281ebe4c544efd3e18
I=/local/data/shared/latent-kv-mapper-ms7280
CUDA_VISIBLE_DEVICES=3,4,5,6 /local/data/xy2764/envs/minicpmo/bin/python train_mapper.py train --init $I --qwen $Q --rows rows --teacher teacher --out run-ep1 --epochs 1 --max-mem 12 --val-every 150 --val-items 100 > run-ep1.log 2>&1
/local/data/xy2764/envs/minicpmo/bin/python train_mapper.py export --init $I --out run-ep1 --to mapper-ep1 >> run-ep1.log 2>&1
touch train.done
cd /local/data/xy2764/logs
CUDA_VISIBLE_DEVICES=3,4,5,6 nohup $(cat /local/data/xy2764/mapper-ft/qwen8200.cmd) > vllm-qwen3-14b.log 2>&1 &
echo $! > vllm.pid
