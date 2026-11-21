#!/bin/bash
# Dev check of two more inputs, both available at the trigger with no extra wait: asr (the Kyutai transcript) and
# codes+asr (mapper-codes rows, then the transcript). Clean 340 dev, 57 code dev, 150 rb dev.
cd ~/mapper-eval/dev-pack
export CUDA_VISIBLE_DEVICES=3 HF_HOME=/local/data/xy2764/hf
/local/data/xy2764/envs/recv/bin/python kyutai_dev.py > kyutai_dev.log 2>&1
/local/data/xy2764/envs/recv/bin/python eval_dev.py --qwen /local/data/xy2764/hf/hub/models--Qwen--Qwen3-14B/snapshots/40c069824f4251a91eefaf281ebe4c544efd3e18 --teacher teacher --rows rows --mapper codes=mapper-codes --asr kyutai_dev.json --out eval_codes.jsonl --max-mem 70 > eval_hyb_clean.log 2>&1
/local/data/xy2764/envs/recv/bin/python eval_dev.py --qwen /local/data/xy2764/hf/hub/models--Qwen--Qwen3-14B/snapshots/40c069824f4251a91eefaf281ebe4c544efd3e18 --teacher teacher-mix --rows rows --keys codedev_keys.txt --final codes/final_with_codes.jsonl --mapper codes=mapper-codes --asr kyutai_dev.json --out eval_codedev.jsonl --max-mem 70 > eval_hyb_codedev.log 2>&1
/local/data/xy2764/envs/recv/bin/python eval_dev.py --qwen /local/data/xy2764/hf/hub/models--Qwen--Qwen3-14B/snapshots/40c069824f4251a91eefaf281ebe4c544efd3e18 --teacher teacher-rb --rows rows --keys rb/rbdev_keys.txt --final final_all.jsonl --mapper codes=mapper-codes --asr kyutai_dev.json --out eval_rbdev.jsonl --max-mem 70 > eval_hyb_rbdev.log 2>&1
touch hybrid.done
