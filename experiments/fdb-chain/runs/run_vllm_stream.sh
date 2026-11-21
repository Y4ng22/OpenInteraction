#!/bin/bash
# fdb_latent_vllm.py, engine vllm: frontend and mapper on physical GPUs 3, 4; Qwen3-14B on the connector server (serve_conn.sh, GPUs 5, 6).
# Usage: run_vllm.sh <tag> <conds|all> [extra args...]
B=/local/data/xy2764
source $B/envs/minicpmo/bin/activate
cd $B/fdb-latent/code/fdb-chain
export CUDA_VISIBLE_DEVICES=3,4 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
V=$B/data/Full-Duplex-Bench/v3
common="--engine vllm --url http://127.0.0.1:8202 --client-dir $B/fdb-latent/connector
 --fdb-v3-dir $V --data-dir $V/fdb_v3_data_released
 --src /local/data/shared/huggingface_cache/hub/models--openbmb--MiniCPM-o-4_5/snapshots/d59117d19ddb8a28a62f1b5f4e3b34ac48d510a4
 --lora $B/delegation-train/duplex/runs/ft_short --allow $B/delegation-train/duplex_full/allowed_banned_ids_v4.json
 --receiver /local/data/shared/huggingface_cache/hub/models--Qwen--Qwen3-14B/snapshots/40c069824f4251a91eefaf281ebe4c544efd3e18
 --map /local/data/shared/latent-kv-mapper-ms7280 --sender-mem 0:14,1:12 --map-device cuda:1"
tag=$1; shift; conds=$1; shift
[ "$conds" = all ] && conds="rows text rows+text swap"
for c in $conds; do
  extra=""
  [ $c = rows ] && extra="--save-rows $B/fdb-latent/rows-vllm$tag"
  case $c in swap*) extra="--rows-from $B/fdb-latent/rows-vllm$tag";; esac
  STREAM_ASR=/local/data/xy2764/fdb-latent/stream-asr/kyutai_fdb.json python fdb_stream_asr.py --cond $c $common --results $B/fdb-latent/results-vllm$tag $extra "$@" > $B/fdb-latent/log-vllm$tag-$c.log 2>&1 \
    && echo "$c done $(date)" || echo "$c FAILED $(date)"
done
