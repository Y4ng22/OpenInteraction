#!/bin/bash
# Redo after two bugs on 11-20: (1) the first streaming-ASR run still used Whisper (the module-level pipeline patch did
# not take; fdb_stream_asr.py now sets the recognizer on the backend instance); (2) run_speechfc_latent.sh was not
# executable, so BFCL never ran. Order: streaming ASR, gold-transcript reference, BFCL smoke, BFCL test.
cd /local/data/xy2764/fdb-latent
./after_streamasr.sh > streamasr.out 2>&1
./after_gold.sh > gold.out 2>&1
./run_speechfc_latent.sh smoke > sfc-smoke.out 2>&1
./run_speechfc_latent.sh > sfc-test.out 2>&1
echo all done $(date) > chain_eval5.done
