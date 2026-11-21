#!/bin/bash
# Resume of chain_eval2.sh after it was killed at 02:20 on 11-20: restart_vllm.sh had left our Qwen in the chain's own
# process group, so after_streamasr.sh's group kill took the chain down with it. restart_vllm.sh now uses setsid.
cd /local/data/xy2764/fdb-latent
./after_streamasr.sh > streamasr.out 2>&1
./run_speechfc_latent.sh smoke > sfc-smoke.out 2>&1
./run_speechfc_latent.sh > sfc-test.out 2>&1
echo all done $(date) > chain_eval2.done
