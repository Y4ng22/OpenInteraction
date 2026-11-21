#!/bin/bash
# The ASR route (token + Whisper transcript) in the same live loop as -name-deleg: delegate-only frontend, the handoff
# starts when spawn_thinking is named, Matthew's settings. Smoke on 2 items, then all 100; then our Qwen back on 3-6.
cd /local/data/xy2764/fdb-latent
Q=$(cat /local/data/xy2764/logs/vllm.pid); kill -- -$(ps -o pgid= -p $Q | tr -d " ") 2>/dev/null; kill $Q 2>/dev/null
for i in $(seq 60); do ok=1; for g in 3 4 5 6; do [ $(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i $g) -lt 500 ] || ok=0; done; [ $ok = 1 ] && break; sleep 5; done
M="--matt --rows-until request-end"
if ./serve_conn.sh; then
  ./run_vllm.sh -asr-smoke asr --live name --variant duplex-delegate $M --limit 2
  if [ $(wc -l < results-vllm-asr-smoke/latent-asr.jsonl) = 2 ] && ! grep -q "\"error\"" results-vllm-asr-smoke/latent-asr.jsonl; then
    ./run_vllm.sh -asr-name-deleg asr --live name --variant duplex-delegate $M
  else echo smoke FAILED; fi
fi
S=$(cat logs/conn-server.pid); kill -- -$S 2>/dev/null; kill $S 2>/dev/null
for i in $(seq 60); do [ $(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i 5) -lt 500 ] && [ $(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i 6) -lt 500 ] && break; sleep 5; done
./restart_vllm.sh; echo asr finished $(date)
