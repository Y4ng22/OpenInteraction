#!/bin/bash
# Mapper v5 (11/30): continue mapper-div's rank-32 correction on ToolACE KD items (prep_toolace.py, teacher_sfc.py, rows from
# run_toolace_rows.sh: the live harness's own rows) + a replay of mapper-div's own training mix, then evaluate.
# Why: read test (results-diag-read-v2, 92 Parallel items): the rows hold the request as well as Whisper's text does
# (spoken values present 83.3% vs 83.3%), but the back end uses them worse (77.6% vs 87.4% when the read-out is given
# as text): the loss is in using the rows, which is what the mapper's KD objective trains.
# Nothing of SpeechFCEval is trained on or used to pick the checkpoint (ToolACE dev + mapper-div's dev pick it).
# GPUs 3-6 (Qwen holder stopped; restarted at the end). Steps:
#   1 mix   2 train (1 epoch) + export div5/mapper-tool   3 Parallel latent, same settings as results-sfcdiv-par-v2 -ct
#   4 Single test latent (regression check)   5 Parakeet streaming baselines with the fixed NeMo setting (now, flush)
B=/local/data/xy2764; D=$B/fdb-latent; M=$B/delegation-train/marker; DT=$B/delegation-train; W=$M/div5; mkdir -p $W
S=/local/data/shared/huggingface_cache/hub/models--openbmb--MiniCPM-o-4_5/snapshots/d59117d19ddb8a28a62f1b5f4e3b34ac48d510a4
QW=/local/data/shared/huggingface_cache/hub/models--Qwen--Qwen3-14B/snapshots/40c069824f4251a91eefaf281ebe4c544efd3e18
P=$B/envs/minicpmo/bin/python
L=$W/run.log
log() { echo "$(date '+%m-%d %H:%M:%S') $*" | tee -a $L; }
gpu_free() { for g in "$@"; do [ $(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i $g) -lt 500 ] || return 1; done; }
holder_down() { Q=$(cat $B/logs/vllm.pid 2>/dev/null); [ -n "$Q" ] && { kill -- -$(ps -o pgid= -p $Q | tr -d " ") 2>/dev/null; kill $Q 2>/dev/null; }
  for i in $(seq 60); do gpu_free 3 4 5 6 && break; sleep 5; done; gpu_free 3 4 5 6; }
conn_down() { K=$(cat $D/logs/conn-server.pid 2>/dev/null); [ -n "$K" ] && { kill -- -$K 2>/dev/null; kill $K 2>/dev/null; }; for i in $(seq 60); do gpu_free 5 6 && break; sleep 5; done; }
asr_down() { for p in $(ps -u xy2764 -o pid=,cmd= | awk '/live_asr_server.py --pipeline/ && !/awk/ {print $1}'); do kill $p; done; sleep 5
  for p in $(ps -u xy2764 -o pid=,cmd= | awk '/live_asr_server.py --pipeline/ && !/awk/ {print $1}'); do kill -9 $p; done; sleep 3; }
finish() { asr_down; conn_down; for i in $(seq 60); do gpu_free 3 4 5 6 && break; sleep 5; done; cd $D && ./restart_vllm.sh && log "qwen holder restarted"; }

until grep -q "toolace rows ALL DONE" $M/toolace/rows.log 2>/dev/null; do sleep 60; done
log "rows: $(grep -E 'rows (done|FAILED)' $M/toolace/rows.log | tail -1)"

# 1 mix
$P - <<EOF 2>&1 | tee -a $L
import json, os, random, glob
from pathlib import Path
M, W = Path("$M"), Path("$W")
(W / "teacher-mix").mkdir(exist_ok=True); (W / "rows-mix").mkdir(exist_ok=True)
tool = [json.loads(l) for f in ("train", "dev") for l in open(M / "toolace/teacher" / f"{f}.jsonl")]
raw = M / "toolace/rows-raw"
tool = [dict(r, key=r["id"]) for r in tool if r["ok"] and (raw / f"bfcl-{r['id'].split('_')[1]}-0.pt").exists()]
old = [json.loads(l) for f in glob.glob(str(M / "div4/teacher-mix/teacher_*.jsonl")) for l in open(f)]
old = [r for r in old if r["ok"] and (M / "div4/rows-mix" / f"{r.get('key', r['id'])}.pt").exists()]
rng = random.Random(5)
tr = [r for r in old if r["split"] == "train"]; dv = [r for r in old if r["split"] == "dev"]
n_tool_tr = sum(r["split"] == "train" for r in tool)
replay = rng.sample(tr, min(len(tr), max(600, n_tool_tr // 2))) + dv
with open(W / "teacher-mix/teacher_toolace.jsonl", "w") as f:
    for r in tool:
        f.write(json.dumps(r, ensure_ascii=False) + "\n")
with open(W / "teacher-mix/teacher_div.jsonl", "w") as f:
    for r in replay:
        f.write(json.dumps(r, ensure_ascii=False) + "\n")
for r in tool:
    d = W / "rows-mix" / f"{r['key']}.pt"
    if not d.exists(): os.symlink(raw / f"bfcl-{r['id'].split('_')[1]}-0.pt", d)
for r in replay:
    k = r.get("key", r["id"]); d = W / "rows-mix" / f"{k}.pt"
    if not d.exists(): os.symlink(os.path.realpath(M / "div4/rows-mix" / f"{k}.pt"), d)
print("toolace", n_tool_tr, "train /", sum(r["split"] == "dev" for r in tool), "dev; replay", len(replay) - len(dv), "train /", len(dv), "dev")
EOF
log "mix ready"

# 2 train + export
holder_down || { log "GPUs 3-6 not free"; cd $D && ./restart_vllm.sh; exit 1; }
trap finish EXIT
cd $B/mapper-ft
CUDA_VISIBLE_DEVICES=3,4,5,6 $P train_mapper.py train --init $M/div4/mapper-div --qwen $QW --rows $W/rows-mix --teacher $W/teacher-mix \
  --out $W/run --epochs 1 --multi-weight 1 --max-mem 12 --val-every 100 --val-items 150 > $W/train.log 2>&1 \
  && $P train_mapper.py export --init $M/div4/mapper-div --out $W/run --to $W/mapper-tool >> $W/train.log 2>&1 \
  || { log "training FAILED"; exit 1; }
log "training: $(grep -E 'done:' $W/train.log | tail -1)"

# 3 Parallel latent with mapper-tool (same settings as run_par_v2.sh lane a)
cd $D
source $B/envs/minicpmo/bin/activate
export HF_HOME=/local/data/shared/huggingface_cache PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True CALL_TIMES=1 CUDA_VISIBLE_DEVICES=3,4
./serve_conn.sh || { log "connector failed"; exit 1; }
COM="--src $S --allow $DT/duplex_full/allowed_banned_ids_v4.json --receiver $QW --url http://127.0.0.1:8202 --client-dir $D/connector
 --sender-mem 0:14,1:12 --map-device cuda:1 --live name --frontend delegate --rows-until request-end --max-s 12"
PA=$D/results-sfcdiv-par-v3; mkdir -p $PA
log "start Parallel latent mapper-tool"
SFC_SET=Parallel BAN_OWN=1 TEXTROWS=rows STREAM_TAIL=1 FAST_MAP=1 python $M/sfc_marker.py run --cond rows $COM --split all \
  --lora $DT/duplex/runs/div_fim3 --map $W/mapper-tool --results $PA --tag=-div5-rows-tail-ct > $PA/log-div5-rows-tail-ct.log 2>&1 \
  && log "Parallel latent done" || log "Parallel latent FAILED"
python $M/load_guard.py $PA/latent-rows-div5-rows-tail-ct.jsonl | tee -a $L
T=$D/tmp-score-v3; rm -rf $T; mkdir $T; cp $PA/latent-rows-div5-rows-tail-ct.jsonl $D/results-sfcdiv-par-v2/latent-rows-div-rows-tail-ct.jsonl \
  $D/results-sfcdiv-par-v2/latent-asr-div-live-full-ct.jsonl $T/
SFC_SET=Parallel python code/fdb-chain/speechfc_latent_vllm.py score --results $T --split all 2>&1 | tail -6 | tee -a $L

# 4 Single test latent with mapper-tool (regression check; the published Single latent is results T1 79.9)
PS=$D/results-sfcdiv-single-v5; mkdir -p $PS
log "start Single latent mapper-tool"
SFC_SET=Single BAN_OWN=1 TEXTROWS=rows STREAM_TAIL=1 FAST_MAP=1 python $M/sfc_marker.py run --cond rows $COM --split test \
  --lora $DT/duplex/runs/div_fim3 --map $W/mapper-tool --results $PS --tag=-div5-rows-tail-ct > $PS/log-div5-rows-tail-ct.log 2>&1 \
  && log "Single latent done" || log "Single latent FAILED"
python $M/load_guard.py $PS/latent-rows-div5-rows-tail-ct.jsonl | tee -a $L
SFC_SET=Single python code/fdb-chain/speechfc_latent_vllm.py score --results $PS --split test 2>&1 | tail -4 | tee -a $L

# 5 Parakeet streaming baselines, fixed setting (stateless, 4.8 s chunks, 4.8 s left, 1.6 s right), ASR server on GPU 4
NE=$B/envs/nemo-asr2/bin/python; LA=$D/live_asr; APORT=8330
asr_up() {
  (cd $LA && CUDA_VISIBLE_DEVICES=4 HF_HOME=$B/hf-baselines setsid $NE live_asr_server.py --pipeline buffered --chunk 4.8 --left 4.8 \
    --right 1.6 --set "streaming.stateful=false" --port $APORT > $LA/server-v5.log 2>&1 < /dev/null &)
  for i in $(seq 120); do curl -s -m 2 -X POST -d '{}' http://127.0.0.1:$APORT/ping > /dev/null && return 0; sleep 5; done; return 1
}
asr_down; asr_up || { log "asr server failed"; exit 1; }
for mode in now flush; do
  SM=$D/results-sfcdiv-par-v5-smoke; mkdir -p $SM
  SFC_SET=Parallel BAN_OWN=1 TEXTROWS=text LIVE_ASR=http://127.0.0.1:$APORT LIVE_ASR_MODE=$mode python $M/sfc_marker.py run --cond asr $COM \
    --split all --limit 3 --lora $DT/duplex/runs/div_fim3 --map $M/div4/mapper-div --results $SM --tag=-div-live-$mode-v5 > $SM/log-$mode.log 2>&1
  python - > $SM/check-$mode.txt 2>&1 <<PY
import json, sys
rs = [json.loads(l) for l in open("$SM/latent-asr-div-live-$mode-v5.jsonl")]
st = [h["steps"][0] for r in rs for h in (r.get("handoffs") or [])[:1]]
for r, s in zip(rs, st): print(r["index"], repr(s.get("asr_text", ""))[:100], s.get("live_asr"))
sys.exit(0 if st and all(s.get("asr_text") for s in st) else 1)
PY
  rc=$?; cat $SM/check-$mode.txt >> $L
  [ $rc = 0 ] || { log "smoke $mode FAILED"; continue; }
  log "start Parallel Parakeet stream $mode"
  SFC_SET=Parallel BAN_OWN=1 TEXTROWS=text LIVE_ASR=http://127.0.0.1:$APORT LIVE_ASR_MODE=$mode python $M/sfc_marker.py run --cond asr $COM \
    --split all --lora $DT/duplex/runs/div_fim3 --map $M/div4/mapper-div --results $D/results-sfcdiv-par-v2 --tag=-div-live-$mode-v5 \
    > $D/results-sfcdiv-par-v2/log-div-live-$mode-v5.log 2>&1 && log "stream $mode done" || log "stream $mode FAILED"
done
asr_down
cp $D/results-sfcdiv-par-v2/latent-asr-div-live-*-v5.jsonl $T/
SFC_SET=Parallel python code/fdb-chain/speechfc_latent_vllm.py score --results $T --split all 2>&1 | tail -8 | tee -a $L
log "v5 ALL DONE"
