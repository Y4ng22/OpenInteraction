#!/bin/bash
# BFCL-Single (Matthew's 478 held-out items) through the FD-Bench live full-duplex latent loop: old mapper, new mapper, Whisper ASR
# (and the text handoff), same items, same frontend (delegate-only, handoff when spawn_thinking is named), same connector vLLM.
# Copy next to fdb_latent_vllm.py's outputs: /local/data/xy2764/fdb-latent/run_speechfc_latent.sh, the .py into code/fdb-chain/.
#   ./run_speechfc_latent.sh smoke     5 dev items per cond (results-sfc-smoke)
#   ./run_speechfc_latent.sh [N]       the test split (first N test items if given), results-sfc-test
# Same GPU handling as after_newmap.sh: our Qwen on 3-6 is stopped, the connector vLLM goes on 5, 6, the frontend on 3, 4,
# and our Qwen is restarted at the end.
B=/local/data/xy2764; D=$B/fdb-latent; cd $D
source $B/envs/minicpmo/bin/activate
export CUDA_VISIBLE_DEVICES=3,4 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
if [ "$1" = smoke ]; then SPLIT=dev; SEL="--limit 5"; RES=$D/results-sfc-smoke; else SPLIT=test; SEL="${1:+--limit $1}"; RES=$D/results-sfc-test; fi
COMMON="--src /local/data/shared/huggingface_cache/hub/models--openbmb--MiniCPM-o-4_5/snapshots/d59117d19ddb8a28a62f1b5f4e3b34ac48d510a4
 --lora $B/delegation-train/duplex/runs/ft_short --allow $B/delegation-train/duplex_full/allowed_banned_ids_v4.json
 --receiver /local/data/shared/huggingface_cache/hub/models--Qwen--Qwen3-14B/snapshots/40c069824f4251a91eefaf281ebe4c544efd3e18
 --url http://127.0.0.1:8202 --client-dir $D/connector --sender-mem 0:14,1:12 --map-device cuda:1
 --live name --frontend delegate --rows-until request-end --max-s 12 --results $RES --split $SPLIT $SEL"
OLD=/local/data/shared/latent-kv-mapper-ms7280; NEW=$B/mapper-ft/mapper-ep1; CODES=$B/mapper-ft/mapper-codes; RB=$B/mapper-ft/mapper-rb
PYF=$D/code/fdb-chain/speechfc_latent_vllm.py
gpu_free() { for g in "$@"; do [ $(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i $g) -lt 500 ] || return 1; done; }

Q=$(cat $B/logs/vllm.pid); kill -- -$(ps -o pgid= -p $Q | tr -d " ") 2>/dev/null; kill $Q 2>/dev/null
for i in $(seq 60); do gpu_free 3 4 5 6 && break; sleep 5; done
./serve_conn.sh || exit 1
run() { local tag=$1; shift; python $PYF run "$@" $COMMON > $D/log-sfc$tag.log 2>&1 && echo "$tag done $(date)" || echo "$tag FAILED $(date)"; }
# about 18 s of wall time per item and route: most important comparison first; mapper-ep1 (superseded by mapper-codes) only in smoke runs
run -rows-codes --cond rows --map $CODES --tag=-codes
run -asr      --cond asr  --map $OLD
run -rows-old --cond rows --map $OLD --tag=-old
[ -d $RB ] && run -rows-rb --cond rows --map $RB --tag=-rb
[ "$1" = smoke ] && run -rows-ep1 --cond rows --map $NEW --tag=-ep1
S=$(cat logs/conn-server.pid); kill -- -$S 2>/dev/null; kill $S 2>/dev/null
for i in $(seq 60); do gpu_free 5 6 && break; sleep 5; done
./restart_vllm.sh
P=/local/data/shared/delegation-data-xy2764/text_handoff/results-forced/frontend/SpeechFC-BFCL-Single/predict-frontend-SpeechFC-BFCL-Single.json
python $PYF score --results $RES --split $SPLIT --ref offline-text-forced=$P --vs latent-asr > $RES/score.log 2>&1
echo "speechfc finished $(date)"
