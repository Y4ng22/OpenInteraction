#!/bin/bash
# Second lane for the ToolACE rows (run_toolace_rows.sh is lane a on GPUs 3-6, items in order): borrowed GPUs 0,1 front +
# 2,7 connector 8203, items 1000-1799, same harness and settings, rows into the same folder. When this lane is done and
# lane a has reached item 1000, lane a's harness is stopped (its script then logs "toolace rows ALL DONE" as usual).
B=/local/data/xy2764; D=$B/fdb-latent; M=$B/delegation-train/marker; DT=$B/delegation-train; cd $D
S=/local/data/shared/huggingface_cache/hub/models--openbmb--MiniCPM-o-4_5/snapshots/d59117d19ddb8a28a62f1b5f4e3b34ac48d510a4
QW=/local/data/shared/huggingface_cache/hub/models--Qwen--Qwen3-14B/snapshots/40c069824f4251a91eefaf281ebe4c544efd3e18
L=$M/toolace/rows.log
log() { echo "$(date '+%m-%d %H:%M:%S') [b] $*" | tee -a $L; }
gpu_free() { for g in "$@"; do [ $(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i $g) -lt 500 ] || return 1; done; }
n=0; until [ $n -ge 3 ]; do if gpu_free 0 1 2 7; then n=$((n+1)); else n=0; fi; sleep 60; done
finish() { K=$(cat $D/logs-b/conn-server.pid 2>/dev/null); kill -- -$K 2>/dev/null; kill $K 2>/dev/null; log "GPUs 0,1,2,7 released"; }
trap finish EXIT
source $B/envs/minicpmo/bin/activate
export HF_HOME=/local/data/shared/huggingface_cache PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True CUDA_VISIBLE_DEVICES=0,1
export BAN_OWN=1 SFC_SET=ToolACEkd TEXTROWS=rows STREAM_TAIL=1 FAST_MAP=1
(cd $D/textrows && ./serve_conn_b.sh) || { log "connector failed"; exit 1; }
SFC="--src $S --lora $DT/duplex/runs/div_fim3 --allow $DT/duplex_full/allowed_banned_ids_v4.json --receiver $QW
 --url http://127.0.0.1:8203 --client-dir $D/connector --sender-mem 0:14,1:12 --map-device cuda:1 --map $M/div4/mapper-div
 --live name --frontend delegate --rows-until request-end --max-s 2 --split all"
R=$M/toolace/live-b; W=$M/toolace/rows-raw; mkdir -p $R $W
IDX=$(seq -s, 1000 1799)
log "rows start (items 1000-1799)"
python $M/sfc_marker.py run --cond rows $SFC --indices $IDX --results $R --tag=-saverows --save-rows $W > $R/log-saverows.log 2>&1 \
  && log "rows done" || log "rows FAILED"
# stop lane a once it has reached item 1000
lane_a_at() { python3 -c "import json,sys; print(max([json.loads(l)[\"index\"] for l in open(sys.argv[1])] or [0]))" $M/toolace/live/latent-rows-saverows.jsonl 2>/dev/null || echo 0; }
until [ "$(lane_a_at)" -ge 999 ] || grep -q "toolace rows ALL DONE" $L; do sleep 30; done
for p in $(ps -u xy2764 -o pid=,cmd= | awk '/sfc_marker.py run --cond rows/ && /ToolACE|toolace\/live / && !/live-b/ && !/awk/ {print $1}'); do log "stopping lane a harness $p"; kill $p; done
