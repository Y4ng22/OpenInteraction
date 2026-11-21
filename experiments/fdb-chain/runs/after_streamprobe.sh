#!/bin/bash
# Streaming ASR (Kyutai STT 1B, words emitted by the handoff moment) with the probe v2 trigger, the same settings as
# -probe2-deleg (latent rows, Matthew mapper): the cell that separates the trigger from what is handed over.
# Second stack (frontend GPUs 0, 1; connector GPUs 2, 7, port 8203) while the BFCL chain holds 3-6.
cd /local/data/xy2764/fdb-latent
M="--matt --rows-until request-end"
P="--live probe --probe $PWD/probe/probe_v2.pkl --probe-checks 3 --probe-log $PWD/probe/probe_L27.pkl"
./serve_conn_b.sh && ./run_vllm_stream_b.sh -asrstream-probe2-deleg asr $P --variant duplex-delegate $M
S=$(cat logs-b/conn-server.pid); kill -- -$S 2>/dev/null; kill $S 2>/dev/null
echo streamprobe finished $(date)
