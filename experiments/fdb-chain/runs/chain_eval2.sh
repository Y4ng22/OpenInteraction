#!/bin/bash
# After the spelled-code training: FD-Bench with mapper-codes, the streaming-ASR route on FD-Bench, then BFCL-Single
# (smoke, then the 478 test items: old mapper, mapper-ep1, mapper-codes, Whisper ASR). Each step stops/restarts our Qwen.
cd /local/data/xy2764/fdb-latent
until [ -f /local/data/xy2764/mapper-ft/train-codes.done ]; do sleep 60; done
sleep 120
./after_codesmap.sh > codesmap.out 2>&1
until [ -f stream-asr/copied.done ]; do sleep 60; done
./after_streamasr.sh > streamasr.out 2>&1
./run_speechfc_latent.sh smoke > sfc-smoke.out 2>&1
./run_speechfc_latent.sh > sfc-test.out 2>&1
echo all done $(date) > chain_eval2.done
