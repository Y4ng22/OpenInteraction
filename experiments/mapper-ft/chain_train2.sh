#!/bin/bash
# Spelled-code round: wait for code rows and the code teacher (copied from Coffee), mix with replay, continue mapper-ep1,
# export mapper-codes, then our Qwen 8200 back on 3-6.
cd /local/data/xy2764/mapper-ft
until [ -f codes/collect.done ] && [ -f teacher-codes/copied.done ]; do sleep 60; done
P=/local/data/xy2764/envs/minicpmo/bin/python
$P mix_teacher.py --orig teacher --codes teacher-codes --final codes/final_with_codes.jsonl --replay 1500 --out teacher-mix > run-codes.log 2>&1 || exit 1
Q=/local/data/shared/huggingface_cache/hub/models--Qwen--Qwen3-14B/snapshots/40c069824f4251a91eefaf281ebe4c544efd3e18
CUDA_VISIBLE_DEVICES=3,4,5,6 $P train_mapper.py train --init mapper-ep1 --qwen $Q --rows rows --teacher teacher-mix --out run-codes --epochs 1 --multi-weight 1 --max-mem 12 --val-every 100 --val-items 100 >> run-codes.log 2>&1
$P train_mapper.py export --init mapper-ep1 --out run-codes --to mapper-codes >> run-codes.log 2>&1
touch train-codes.done
./../fdb-latent/restart_vllm.sh
