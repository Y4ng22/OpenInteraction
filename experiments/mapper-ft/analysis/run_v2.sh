#!/bin/bash
# E7 with mapper v2 (mapper-codes): the repeat-back test, then the first backend step (rows direct / repeat / Whisper).
cd /local/data/xy2764/mapper-analysis
M=$HOME/mapper-eval/dev-pack/mapper-codes
P=/local/data/xy2764/envs/recv/bin/python
export HF_HOME=/local/data/xy2764/hf CUDA_VISIBLE_DEVICES=2
$P qwen_repeat.py --rows fdb-rows --mapper $M --qwen Qwen/Qwen3-14B --fdb-v3 benchmark_data_v2.json --asr latent-asr.jsonl --out repeat_v2.json > repeat_v2.log 2>&1 || exit 1
$P first_call.py --rows fdb-rows --mapper $M --qwen Qwen/Qwen3-14B --system backend_system_matt.txt --fdb-v3 benchmark_data_v2.json --asr latent-asr.jsonl --repeat repeat_v2.json --out first_call_v2.json > first_call_v2.log 2>&1
echo e7v2 finished $(date) > e7v2.done
