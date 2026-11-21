#!/bin/bash
# Restart our Qwen3-14B vLLM on GPUs 3-6, port 8200, exactly as it ran since 2026-11-01.
cd /local/data/xy2764/logs
export CUDA_VISIBLE_DEVICES=3,4,5,6 HF_HOME=/local/data/shared/huggingface_cache
setsid nohup /local/data/xy2764/envs/vllm-managed/bin/python /local/data/xy2764/envs/vllm-managed/bin/vllm serve Qwen/Qwen3-14B --served-model-name qwen3-14b --host 127.0.0.1 --port 8200 --tensor-parallel-size 4 --max-model-len 16384 --gpu-memory-utilization 0.90 --enable-auto-tool-choice --tool-call-parser hermes --reasoning-parser qwen3 --dtype bfloat16 >> /local/data/xy2764/logs/vllm-qwen3-14b.log 2>&1 &
echo $! > /local/data/xy2764/logs/vllm.pid
