#!/bin/bash
# SpeechFCEval Single (test, 478): live Parakeet-TDT-0.6B-v3 baselines, same harness and front end as the latent rows
# (div_fim3 + marker), on the borrowed lane b (GPUs 0,1 front + 2,7 connector 8203), ASR server on GPU 1 port 8331.
#   full : NVIDIA-style, one pass over the turn at the hand-off (offline pipeline; as results-sfcdiv-par-v2 -div-live-full-ct)
#   now  : SALMONN-duo-style streaming, fixed NeMo setting (stateless, 4.8 s chunks, 4.8 s left, 1.6 s right)
#   flush: same stream, waits for the final transcript at the end of the turn
# 3-item smoke per mode first. The ASR server is started with --port first, so run_mapper_v5.sh's asr_down (which matches
# "live_asr_server.py --pipeline") does not touch it.
B=/local/data/xy2764; D=$B/fdb-latent; M=$B/delegation-train/marker; DT=$B/delegation-train; cd $D
S=/local/data/shared/huggingface_cache/hub/models--openbmb--MiniCPM-o-4_5/snapshots/d59117d19ddb8a28a62f1b5f4e3b34ac48d510a4
QW=/local/data/shared/huggingface_cache/hub/models--Qwen--Qwen3-14B/snapshots/40c069824f4251a91eefaf281ebe4c544efd3e18
PS=$D/results-sfcdiv-single-base; SM=$PS/smoke; mkdir -p $PS $SM
L=$PS/run.log
log() { echo "$(date '+%m-%d %H:%M:%S') $*" | tee -a $L; }
gpu_free() { for g in "$@"; do [ $(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i $g) -lt 500 ] || return 1; done; }
NE=$B/envs/nemo-asr2/bin/python; LA=$D/live_asr; APORT=8331
asr_down() { for s in TERM KILL; do for p in $(ps -u xy2764 -o pid=,cmd= | awk '/live_asr_server.py --port 8331/ && !/awk/ {print $1}'); do kill -$s $p; done; sleep 5; done; }
asr_up() {  # $1 offline | buffered
  if [ $1 = offline ]; then A="--pipeline offline --chunk 4.8 --left 1.6 --right 1.6"
  else A="--pipeline buffered --chunk 4.8 --left 4.8 --right 1.6 --set streaming.stateful=false"; fi
  (cd $LA && CUDA_VISIBLE_DEVICES=1 HF_HOME=$B/hf-baselines setsid $NE live_asr_server.py --port $APORT $A > $LA/server-b-$1.log 2>&1 < /dev/null &)
  for i in $(seq 120); do curl -s -m 2 -X POST -d '{}' http://127.0.0.1:$APORT/ping > /dev/null && return 0; sleep 5; done; return 1
}
finish() { asr_down; K=$(cat $D/logs-b/conn-server.pid 2>/dev/null); kill -- -$K 2>/dev/null; kill $K 2>/dev/null; log "GPUs 0,1,2,7 released"; }
gpu_free 0 1 2 7 || { log "GPUs 0,1,2,7 not free"; exit 1; }
trap finish EXIT
source $B/envs/minicpmo/bin/activate
export HF_HOME=/local/data/shared/huggingface_cache PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True CUDA_VISIBLE_DEVICES=0,1
export SFC_SET=Single BAN_OWN=1 TEXTROWS=text CALL_TIMES=1
(cd $D/textrows && ./serve_conn_b.sh) || { log "connector failed"; exit 1; }
COM="--src $S --lora $DT/duplex/runs/div_fim3 --allow $DT/duplex_full/allowed_banned_ids_v4.json --receiver $QW
 --url http://127.0.0.1:8203 --client-dir $D/connector --sender-mem 0:14,1:12 --map-device cuda:1 --map $M/div4/mapper-div
 --live name --frontend delegate --rows-until request-end --max-s 12 --split test"
for mode in full now flush; do
  [ $mode = full ] && P=offline || P=buffered
  asr_down; asr_up $P || { log "asr server $P failed"; continue; }
  LIVE_ASR=http://127.0.0.1:$APORT LIVE_ASR_MODE=$mode python $M/sfc_marker.py run --cond asr $COM --limit 3 \
    --results $SM --tag=-div-live-$mode > $SM/log-$mode.log 2>&1
  python - > $SM/check-$mode.txt 2>&1 <<PY
import json, sys
rs = [json.loads(l) for l in open("$SM/latent-asr-div-live-$mode.jsonl")]
st = [h["steps"][0] for r in rs for h in (r.get("handoffs") or [])[:1]]
for r, s in zip(rs, st): print(r["index"], repr(s.get("asr_text", ""))[:100], s.get("live_asr"))
sys.exit(0 if st and all(s.get("asr_text") for s in st) else 1)
PY
  rc=$?; cat $SM/check-$mode.txt >> $L
  [ $rc = 0 ] || { log "smoke $mode FAILED"; continue; }
  log "start Single live $mode"
  LIVE_ASR=http://127.0.0.1:$APORT LIVE_ASR_MODE=$mode python $M/sfc_marker.py run --cond asr $COM \
    --results $PS --tag=-div-live-$mode > $PS/log-div-live-$mode.log 2>&1 && log "Single live $mode done" || log "Single live $mode FAILED"
done
asr_down
T=$PS/score; rm -rf $T; mkdir $T; cp $PS/latent-asr-div-live-*.jsonl $D/results-sfcdiv-test/latent-rows-div-rows-tail.jsonl $T/
python code/fdb-chain/speechfc_latent_vllm.py score --results $T --split test --vs latent-rows-div-rows-tail 2>&1 | tail -10 | tee -a $L
log "single base ALL DONE"
