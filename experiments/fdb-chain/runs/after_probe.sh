#!/bin/bash
# Live delegation-probe experiment (connector already up on 5, 6): rows started when the probe fires at the reply's first
# token, against rows started at the name spawn_thinking and the text handoff at </tool_call>.
# split: the frontend also holds the fast FDB tools (does the probe stay quiet when it uses them?);
# delegate: the frontend holds only spawn_thinking (every request is handed off: the latency comparison).
# Then stop the connector and restart our Qwen on 3-6.
cd /local/data/xy2764/fdb-latent
M="--matt --rows-until request-end"; P="--probe $PWD/probe/probe_L27.pkl"
./run_vllm.sh -probe-split rows --live probe $P --variant duplex-split $M
./run_vllm.sh -probe-deleg rows --live probe $P --variant duplex-delegate $M
./run_vllm.sh -name-deleg rows --live name --variant duplex-delegate $M
./run_vllm.sh -close-deleg text --live close --variant duplex-delegate $M
S=$(cat logs/conn-server.pid); kill -- -$S 2>/dev/null; kill $S 2>/dev/null
for i in $(seq 60); do [ $(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i 5) -lt 500 ] && [ $(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i 6) -lt 500 ] && break; sleep 5; done
./restart_vllm.sh; echo vllm restarted $(date)
