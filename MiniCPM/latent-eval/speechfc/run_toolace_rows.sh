#!/bin/bash
# Front-end rows of the ToolACE KD items (SFC_SET=ToolACEkd, prep_toolace.py), saved by the same live harness and settings
# as the SpeechFCEval Parallel latent run (results-sfcdiv-par-v2/latent-rows-div-rows-tail-ct), so the mapper is trained
# on exactly the rows it gets at evaluation. GPUs 3,4 front + 5,6 connector 8202, after the teacher (teacher_sfc.py on the
# Qwen holder) is done; the holder is restarted at the end.
B=/local/data/xy2764; D=$B/fdb-latent; M=$B/delegation-train/marker; DT=$B/delegation-train; cd $D
S=/local/data/shared/huggingface_cache/hub/models--openbmb--MiniCPM-o-4_5/snapshots/d59117d19ddb8a28a62f1b5f4e3b34ac48d510a4
QW=/local/data/shared/huggingface_cache/hub/models--Qwen--Qwen3-14B/snapshots/40c069824f4251a91eefaf281ebe4c544efd3e18
L=$M/toolace/rows.log
log() { echo "$(date '+%m-%d %H:%M:%S') $*" | tee -a $L; }
gpu_free() { for g in "$@"; do [ $(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i $g) -lt 500 ] || return 1; done; }
until grep -q "^done:" $M/toolace/teacher.log 2>/dev/null; do sleep 30; done
log "teacher: $(tail -1 $M/toolace/teacher.log)"
Q=$(cat $B/logs/vllm.pid 2>/dev/null); [ -n "$Q" ] && { kill -- -$(ps -o pgid= -p $Q | tr -d " ") 2>/dev/null; kill $Q 2>/dev/null; }
for i in $(seq 60); do gpu_free 3 4 5 6 && break; sleep 5; done
gpu_free 3 4 5 6 || { log "GPUs 3-6 not free"; ./restart_vllm.sh; exit 1; }
finish() { cd $D; K=$(cat $D/logs/conn-server.pid 2>/dev/null); kill -- -$K 2>/dev/null; kill $K 2>/dev/null; for i in $(seq 60); do gpu_free 3 4 5 6 && break; sleep 5; done; ./restart_vllm.sh && log "qwen holder restarted"; }
trap finish EXIT
source $B/envs/minicpmo/bin/activate
export HF_HOME=/local/data/shared/huggingface_cache PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True CUDA_VISIBLE_DEVICES=3,4
export BAN_OWN=1 SFC_SET=ToolACEkd TEXTROWS=rows STREAM_TAIL=1 FAST_MAP=1
./serve_conn.sh || { log "connector failed"; exit 1; }
SFC="--src $S --lora $DT/duplex/runs/div_fim3 --allow $DT/duplex_full/allowed_banned_ids_v4.json --receiver $QW
 --url http://127.0.0.1:8202 --client-dir $D/connector --sender-mem 0:14,1:12 --map-device cuda:1 --map $M/div4/mapper-div
 --live name --frontend delegate --rows-until request-end --max-s 2 --split all"
R=$M/toolace/live; W=$M/toolace/rows-raw; mkdir -p $R $W
log "rows start ($(wc -l < $B/data/SpeechFCEval/SpeechFC_BFCL_ToolACEkd/metadata.jsonl) items)"
python $M/sfc_marker.py run --cond rows $SFC --results $R --tag=-saverows --save-rows $W > $R/log-saverows.log 2>&1 \
  && log "rows done ($(ls $W | wc -l) files)" || log "rows FAILED ($(ls $W | wc -l) files)"
log "toolace rows ALL DONE"
