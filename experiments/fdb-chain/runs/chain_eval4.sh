#!/bin/bash
# After chain_eval3 (stream ASR, BFCL): the gold-transcript reference on FD-Bench (after_gold.sh).
cd /local/data/xy2764/fdb-latent
until [ -f chain_eval2.done ]; do sleep 60; done
./after_gold.sh > gold.out 2>&1
touch chain_eval4.done
