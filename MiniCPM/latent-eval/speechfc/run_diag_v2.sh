#!/bin/bash
# Read test on the fixed connector (11/29). After the fix latent is 72.8% on SpeechFCEval Parallel vs 79.0% (Kyutai text) and
# 80.9% (Whisper); the gap is the same on <=30 s and >30 s requests, so it is not the encoder window. 92 items
# (par_read_ids_v2.txt): the 46 that only latent gets wrong + 46 that all three get right (seed 0). Rows saved with the same
# settings as results-sfcdiv-par-v2/latent-rows-div-rows-tail-ct, then read_rows.py: read / use / read->use / whisper.
# Runs on the borrowed GPUs 0,1,2,7 after lane b (run_par_v2.sh b) releases them, only if they stay free 3 minutes.
B=/local/data/xy2764; D=$B/fdb-latent; M=$B/delegation-train/marker; DT=$B/delegation-train; cd $D
S=/local/data/shared/huggingface_cache/hub/models--openbmb--MiniCPM-o-4_5/snapshots/d59117d19ddb8a28a62f1b5f4e3b34ac48d510a4
QW=/local/data/shared/huggingface_cache/hub/models--Qwen--Qwen3-14B/snapshots/40c069824f4251a91eefaf281ebe4c544efd3e18
L=$D/diag-v2.log
log() { echo "$(date '+%m-%d %H:%M:%S') $*" | tee -a $L; }
gpu_free() { for g in "$@"; do [ $(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i $g) -lt 500 ] || return 1; done; }
PIDF=$D/logs-b/conn-server.pid
conn_down() { K=$(cat $PIDF 2>/dev/null); [ -n "$K" ] && { kill -- -$K 2>/dev/null; kill $K 2>/dev/null; }; for i in $(seq 60); do gpu_free 2 7 && break; sleep 5; done; }
until grep -q "GPUs 0,1,2,7 released" par-v2-b.log; do sleep 60; done
n=0; until [ $n -ge 3 ]; do if gpu_free 0 1 2 7; then n=$((n+1)); else n=0; fi; sleep 60; done
trap conn_down EXIT
source $B/envs/minicpmo/bin/activate
export HF_HOME=/local/data/shared/huggingface_cache PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True CUDA_VISIBLE_DEVICES=0,1
export BAN_OWN=1 SFC_SET=Parallel TEXTROWS=rows STREAM_TAIL=1 FAST_MAP=1
(cd $D/textrows && ./serve_conn_b.sh) || { log "connector failed"; exit 1; }
SFC="--src $S --lora $DT/duplex/runs/div_fim3 --allow $DT/duplex_full/allowed_banned_ids_v4.json --receiver $QW
 --url http://127.0.0.1:8203 --client-dir $D/connector --sender-mem 0:14,1:12 --map-device cuda:1 --map $M/div4/mapper-div
 --live name --frontend delegate --rows-until request-end --max-s 12 --split all"
RD=$D/results-diag-read-v2; RW=$D/rows-diag-read-v2; mkdir -p $RD $RW
log "rows start ($(tr ',' '\n' < par_read_ids_v2.txt | wc -l) items)"
python $M/sfc_marker.py run --cond rows $SFC --indices $(cat par_read_ids_v2.txt) --results $RD --tag=-saverows --save-rows $RW \
  > $RD/log-saverows.log 2>&1 && log "rows done ($(ls $RW | wc -l) files)" || { log "rows FAILED"; exit 1; }
conn_down
for i in $(seq 60); do gpu_free 0 1 2 7 && break; sleep 5; done
log "read start"
CUDA_VISIBLE_DEVICES=0,1,2,7 python $M/read_rows.py --qwen $QW --rows $RW --mapper $M/div4/mapper-div \
  --live $D/results-sfcdiv-par-v2/latent-rows-div-rows-tail-ct.jsonl --whisper $D/results-sfcdiv-par/latent-asr-div-whisper.jsonl \
  --out $RD/read.jsonl > $RD/read.log 2>&1 && log "read done" || log "read FAILED"
log "diag v2 ALL DONE"
