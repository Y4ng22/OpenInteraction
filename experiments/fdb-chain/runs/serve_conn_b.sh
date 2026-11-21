#!/bin/bash
# vLLM 0.10.1.1 with Matthew's latent_kv_connector2 (copied from latent-comm 8b97c6b) on physical GPUs 5, 6, port 8202,
# as his run_kvconn2.sh serve gate (bf16, TP 2, one sequence, 0.97, 4096 positions, prefix caching on), except max_prefix_len
# 2048 (our backend prompt before the user turn is ~1,580 tokens) and max_prefixes 4.
D=/local/data/xy2764/fdb-latent
CFG='{"kv_connector": "LatentRowsConnector2", "kv_connector_module_path": "latent_kv_connector2", "kv_role": "kv_both",
 "kv_connector_extra_config": {"log": "'$D/logs/conn'", "max_prefixes": 4, "max_prefix_len": 2048}}'
mkdir -p $D/logs-b
env -u PYTORCH_CUDA_ALLOC_CONF CUDA_VISIBLE_DEVICES=2,7 HF_HOME=/local/data/shared/huggingface_cache PYTHONPATH=$D/connector \
  setsid /local/data/xy2764/envs/vllm-managed/bin/vllm serve Qwen/Qwen3-14B --served-model-name qwen3-14b --host 127.0.0.1 --port 8203 \
  --tensor-parallel-size 2 --gpu-memory-utilization 0.97 --dtype bfloat16 --enable-prefix-caching --max-model-len 4096 --max-num-seqs 1 \
  --kv-transfer-config "$CFG" > $D/logs-b/conn-server.log 2>&1 &
echo $! > $D/logs-b/conn-server.pid
for i in $(seq 120); do curl -s -m 2 http://127.0.0.1:8203/v1/models > /dev/null && { echo up; exit 0; }; kill -0 $(cat $D/logs-b/conn-server.pid) 2>/dev/null || break; sleep 5; done
echo "server did not start"; exit 1
