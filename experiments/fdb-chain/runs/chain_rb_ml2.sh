#!/bin/bash
# Round 3 (robust speech) on Multilingual, slotted in after the BFCL smoke test: detach chain_eval5 once the smoke test
# has started (its children keep running), wait for the smoke test and the rb rows, train mapper-rb on GPUs 3-6 from
# mapper-codes (2,000 rb train + 1,500 clean replay, 1 epoch), export, FD-Bench with mapper-rb, then the BFCL test with
# all routes (run_speechfc_latent.sh now adds mapper-rb when it exists). Which mapper is "ours" is chosen on dev only
# (rule in rb/SELECTION.txt), not on FD-Bench or BFCL.
cd /local/data/xy2764/fdb-latent
until grep -q "speechfc finished" sfc-smoke.out; do sleep 30; done
./run_speechfc_latent.sh smoke > sfc-smoke2.out 2>&1
until grep -q "speechfc finished" sfc-smoke.out; do sleep 30; done
until [ -f ../mapper-ft/rb/collect.done ]; do sleep 60; done
Q=$(cat /local/data/xy2764/logs/vllm.pid); kill -- -$(ps -o pgid= -p $Q | tr -d " ") 2>/dev/null; kill $Q 2>/dev/null
for i in $(seq 60); do ok=1; for g in 3 4 5 6; do [ $(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i $g) -lt 500 ] || ok=0; done; [ $ok = 1 ] && break; sleep 5; done
cd ../mapper-ft
P=/local/data/xy2764/envs/minicpmo/bin/python
Qw=/local/data/shared/huggingface_cache/hub/models--Qwen--Qwen3-14B/snapshots/40c069824f4251a91eefaf281ebe4c544efd3e18
CUDA_VISIBLE_DEVICES=3,4,5,6 $P train_mapper.py train --init mapper-codes --qwen $Qw --rows rows --teacher teacher-rb --out run-rb --epochs 1 --multi-weight 1 --max-mem 12 --val-every 100 --val-items 150 > run-rb.log 2>&1
$P train_mapper.py export --init mapper-codes --out run-rb --to mapper-rb >> run-rb.log 2>&1 && touch train-rb.done
cd ../fdb-latent
[ -f ../mapper-ft/train-rb.done ] && ./after_rbmap.sh > rbmap.out 2>&1 || ./../fdb-latent/restart_vllm.sh
./run_speechfc_latent.sh > sfc-test.out 2>&1
echo all done $(date) > chain_rb_ml.done
