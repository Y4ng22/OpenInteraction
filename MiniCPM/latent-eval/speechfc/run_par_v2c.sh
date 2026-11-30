#!/bin/bash
# SpeechFCEval Parallel (372, all) after the connector fix (serve_conn*.sh at --gpu-memory-utilization 0.95: at 0.97 latent
# loads of >= ~564 rows hit CUDA OOM and Qwen decoded from an earlier item's KV). Original front end, per-call times
# (CALL_TIMES=1), every latent load audited (load_guard.py). Two lanes on the same A4000 cards, so times compare:
#   ./run_par_v2.sh a   GPUs 3,4 front + 5,6 connector 8202: latent rows (STREAM_TAIL, FAST_MAP), text objective (ft_short),
#                       then Whisper transcript (another ASR model: appendix reference only)
#   ./run_par_v2.sh b   GPUs 0,1 front + 2,7 connector 8203 (borrowed), live ASR server (live_asr_server.py) on GPU 1.
#                       One ASR model for both (user: control the variable), Parakeet-TDT-0.6B-v3 (NVIDIA 2609.19334's):
#                       streaming = NeMo's buffered streaming pipeline with NeMo's default sizes (4.8 s chunks, 1.6 s each
#                       side), the text ready at the hand-off (SALMONN-duo's streaming-ASR context); full = one pass over the
#                       audio heard so far, run at the hand-off (NVIDIA's external ASR on the buffered turn). 3-item smoke first.
#   ./run_par_v2c.sh c  fallback: lane b's jobs on GPUs 3-6 (ASR server on GPU 4) once lane a is done, if lane b never started
#                       (GPUs 0,1 taken by another user on 11/29 night).
# Results: results-sfcdiv-par-v2 (div_fim3 channels), results-sfc-par-text-v2 (ft_short text objective).
LANE=$1
B=/local/data/xy2764; D=$B/fdb-latent; M=$B/delegation-train/marker; DT=$B/delegation-train; cd $D
S=/local/data/shared/huggingface_cache/hub/models--openbmb--MiniCPM-o-4_5/snapshots/d59117d19ddb8a28a62f1b5f4e3b34ac48d510a4
QW=/local/data/shared/huggingface_cache/hub/models--Qwen--Qwen3-14B/snapshots/40c069824f4251a91eefaf281ebe4c544efd3e18
PA=$D/results-sfcdiv-par-v2; PT=$D/results-sfc-par-text-v2; mkdir -p $PA $PT
L=$D/par-v2-$LANE.log
log() { echo "$(date '+%m-%d %H:%M:%S') $*" | tee -a $L; }
gpu_free() { for g in "$@"; do [ $(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i $g) -lt 500 ] || return 1; done; }
source $B/envs/minicpmo/bin/activate
export HF_HOME=/local/data/shared/huggingface_cache PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True SFC_SET=Parallel CALL_TIMES=1
if [ "$LANE" = a ]; then
  export CUDA_VISIBLE_DEVICES=3,4; PORT=8202; PIDF=$D/logs/conn-server.pid
  conn_up() { ./serve_conn.sh; }
  finish() { cd $D; K=$(cat $PIDF 2>/dev/null); kill -- -$K 2>/dev/null; kill $K 2>/dev/null; for i in $(seq 60); do gpu_free 3 4 5 6 && break; sleep 5; done; ./restart_vllm.sh && log "qwen holder restarted"; }
  until ! pgrep -f "check_fix[.]sh" > /dev/null; do sleep 30; done
  Q=$(cat $B/logs/vllm.pid 2>/dev/null); [ -n "$Q" ] && { kill -- -$(ps -o pgid= -p $Q | tr -d " ") 2>/dev/null; kill $Q 2>/dev/null; }
  for i in $(seq 60); do gpu_free 3 4 5 6 && break; sleep 5; done
  gpu_free 3 4 5 6 || { log "GPUs 3-6 not free"; ./restart_vllm.sh; exit 1; }
elif [ "$LANE" = c ]; then
  export CUDA_VISIBLE_DEVICES=3,4; PORT=8202; PIDF=$D/logs/conn-server.pid; ASR_GPU=4
  conn_up() { ./serve_conn.sh; }
  finish() { cd $D; K=$(cat $PIDF 2>/dev/null); kill -- -$K 2>/dev/null; kill $K 2>/dev/null; for i in $(seq 60); do gpu_free 3 4 5 6 && break; sleep 5; done; ./restart_vllm.sh && log "qwen holder restarted"; }
  until grep -q "lane a ALL DONE" $D/par-v2-a.log 2>/dev/null; do sleep 60; done
  if grep -q "start smoke" $D/par-v2-b.log 2>/dev/null; then log "lane b started on 0,1,2,7: nothing to do"; exit 0; fi
  B_PID=$(ps -eo pid,args | awk '$0 ~ /bin\/bash .\/run_par_v2.sh b$/ {print $1}'); [ -n "$B_PID" ] && kill $B_PID && log "lane b waiter stopped"
  sleep 120
  Q=$(cat $B/logs/vllm.pid 2>/dev/null); [ -n "$Q" ] && { kill -- -$(ps -o pgid= -p $Q | tr -d " ") 2>/dev/null; kill $Q 2>/dev/null; }
  for i in $(seq 60); do gpu_free 3 4 5 6 && break; sleep 5; done
  gpu_free 3 4 5 6 || { log "GPUs 3-6 not free"; ./restart_vllm.sh; exit 1; }
else
  export CUDA_VISIBLE_DEVICES=0,1; PORT=8203; PIDF=$D/logs-b/conn-server.pid; ASR_GPU=1
  conn_up() { (cd $D/textrows && ./serve_conn_b.sh); }
  finish() { K=$(cat $PIDF 2>/dev/null); kill -- -$K 2>/dev/null; kill $K 2>/dev/null; log "GPUs 0,1,2,7 released"; }
  n=0; until [ $n -ge 3 ]; do if gpu_free 0 1 2 7; then n=$((n+1)); else n=0; fi; sleep 60; done
fi
trap finish EXIT
conn_up || { log "connector failed"; exit 1; }
COM="--src $S --allow $DT/duplex_full/allowed_banned_ids_v4.json --receiver $QW --url http://127.0.0.1:$PORT --client-dir $D/connector
 --sender-mem 0:14,1:12 --map-device cuda:1 --live name --frontend delegate --rows-until request-end --max-s 12 --split all"
DIV="$COM --lora $DT/duplex/runs/div_fim3 --map $M/div4/mapper-div --results $PA"
run() { local tag=$1; shift; log "start $tag"; "$@" > ${OUT}/log-$tag.log 2>&1 && log "$tag done" || log "$tag FAILED"; }
if [ "$LANE" = a ]; then
  OUT=$PA run div-rows-tail-ct env BAN_OWN=1 TEXTROWS=rows STREAM_TAIL=1 FAST_MAP=1 python $M/sfc_marker.py run --cond rows $DIV --tag=-div-rows-tail-ct
  python $M/load_guard.py $PA/latent-rows-div-rows-tail-ct.jsonl | tee -a $L
  OUT=$PT run text-ct python $M/sfc_plain.py run --cond text --lora $DT/duplex/runs/ft_short --map /local/data/shared/latent-kv-mapper-ms7280 $COM --results $PT --tag=-ct
  OUT=$PA run div-whisper-ct env BAN_OWN=1 TEXTROWS=text python $M/sfc_marker.py run --cond asr $DIV --tag=-div-whisper-ct
else
  NE=$B/envs/nemo-asr2/bin/python; LA=$D/live_asr; APORT=8330
  asr_up() {  # $1 pipeline: buffered (NeMo default sizes) or offline
    (cd $LA && CUDA_VISIBLE_DEVICES=$ASR_GPU HF_HOME=$B/hf-baselines setsid $NE live_asr_server.py --pipeline $1 --chunk 4.8 --left 1.6 --right 1.6 \
      --port $APORT > $LA/server-$1.log 2>&1 & echo $! > $LA/server.pid)
    for i in $(seq 120); do curl -s -m 2 -X POST -d '{}' http://127.0.0.1:$APORT/ping > /dev/null && return 0; sleep 5; done; return 1
  }
  asr_down() { K=$(cat $LA/server.pid 2>/dev/null); kill -- -$K 2>/dev/null; kill $K 2>/dev/null; sleep 10; }
  SM=$D/results-sfcdiv-par-v2-smoke; mkdir -p $SM
  for mode in stream full; do
    [ $mode = stream ] && P=buffered || P=offline
    asr_up $P || { log "asr server $P failed"; exit 1; }
    OUT=$SM SEL="--limit 3" run smoke-$mode env BAN_OWN=1 TEXTROWS=text LIVE_ASR=http://127.0.0.1:$APORT LIVE_ASR_MODE=${mode/stream/now} \
      python $M/sfc_marker.py run --cond asr $DIV --results $SM --limit 3 --tag=-div-live-$mode-ct
    python - <<PY || { log "smoke $mode FAILED"; asr_down; exit 1; }
import json, sys
rs = [json.loads(l) for l in open("$SM/latent-asr-div-live-$mode-ct.jsonl")]
st = [h["steps"][0] for r in rs for h in (r.get("handoffs") or [])[:1]]
for r, s in zip(rs, st): print(r["index"], repr(s.get("asr_text", ""))[:120], s.get("asr_s"), s.get("live_asr"))
sys.exit(0 if st and all(s.get("asr_text") for s in st) else 1)
PY
    log "smoke $mode ok"
    asr_down
  done
  asr_up buffered || { log "asr server buffered failed"; exit 1; }
  OUT=$PA run div-live-stream-ct env BAN_OWN=1 TEXTROWS=text LIVE_ASR=http://127.0.0.1:$APORT LIVE_ASR_MODE=now \
    python $M/sfc_marker.py run --cond asr $DIV --tag=-div-live-stream-ct
  asr_down
  asr_up offline || { log "asr server offline failed"; exit 1; }
  OUT=$PA run div-live-full-ct env BAN_OWN=1 TEXTROWS=text LIVE_ASR=http://127.0.0.1:$APORT LIVE_ASR_MODE=full \
    python $M/sfc_marker.py run --cond asr $DIV --tag=-div-live-full-ct
  asr_down
fi
log "lane $LANE ALL DONE"
