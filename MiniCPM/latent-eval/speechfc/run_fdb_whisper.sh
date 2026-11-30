#!/bin/bash
# Table 1, FD-Bench v3 split2 column: the Whisper (non-streaming ASR) channel, same as E2 asrstream (run_e2.sh: div_fim3,
# delegation token, FDB tool latency, front end's own calls as text) except the transcript is Whisper-large-v3-turbo over
# everything heard at the handoff instead of the Kyutai streaming lookup. Waits for run_sfc_next.sh; GPUs 3-6 as there.
set -u
B=/local/data/xy2764; M=$B/delegation-train/marker; D=$B/delegation-train; O=$B/fdb-latent/marker/e2
S=/local/data/shared/huggingface_cache/hub/models--openbmb--MiniCPM-o-4_5/snapshots/d59117d19ddb8a28a62f1b5f4e3b34ac48d510a4
QW=/local/data/shared/huggingface_cache/hub/models--Qwen--Qwen3-14B/snapshots/40c069824f4251a91eefaf281ebe4c544efd3e18
V=$B/data/Full-Duplex-Bench/v3
log() { echo "$(date '+%m-%d %H:%M:%S') $*" | tee -a $O/run.log; }
gpu_free() { for g in "$@"; do [ $(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i $g) -lt 500 ] || return 1; done; }
until grep -q "speechfc next ALL DONE" $B/fdb-latent/results-sfcdiv-par/run.log 2>/dev/null; do sleep 60; done
sleep 120
source $B/envs/minicpmo/bin/activate
export HF_HOME=/local/data/shared/huggingface_cache FDB_LATENCY=1
cd $B/fdb-latent
Q=$(cat $B/logs/vllm.pid 2>/dev/null); [ -n "$Q" ] && { kill -- -$(ps -o pgid= -p $Q | tr -d " ") 2>/dev/null; kill $Q 2>/dev/null; }
for i in $(seq 60); do gpu_free 3 4 5 6 && break; sleep 5; done
gpu_free 3 4 5 6 || { log "whisper: GPUs 3-6 not free"; exit 1; }
./serve_conn.sh || { log "whisper: connector failed"; exit 1; }
cd $B/fdb-latent/code/fdb-chain
export CUDA_VISIBLE_DEVICES=3,4 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
base="--engine vllm --url http://127.0.0.1:8202 --client-dir $B/fdb-latent/connector --fdb-v3-dir $V
 --data-dir $V/fdb_v3_data_released --src $S --allow $D/duplex_full/allowed_banned_ids_v4.json --receiver $QW
 --sender-mem 0:14,1:12 --map-device cuda:1 --matt --rows-until request-end"
div="$base --lora $D/duplex/runs/div_fim3 --map $M/div4/mapper-div --variant duplex-split --live name --call-mask
 --frontend-tools add_to_cart,modify_autopay,search_apartments,search_flights,search_products"
log "start asrwhisper"
TEXTROWS=text python $M/fdb_marker.py --cond asr $div --results $O/results-asrwhisper > $O/log-asrwhisper.log 2>&1 \
  && log "asrwhisper done" || log "asrwhisper FAILED"
C=$(cat $B/fdb-latent/logs/conn-server.pid); kill -- -$C 2>/dev/null; kill $C 2>/dev/null
for i in $(seq 60); do gpu_free 5 6 && break; sleep 5; done
cd $B/fdb-latent && ./restart_vllm.sh
cd $B/fdb-latent/code/fdb-chain
for f in $O/results-asrwhisper/*.jsonl; do python score_chain.py $f --fdb-v3-dir $V > /dev/null 2>&1; done
log "asrwhisper ALL DONE"
