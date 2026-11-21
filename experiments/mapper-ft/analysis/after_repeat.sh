while [ ! -f repeat.json ]; do grep -q Traceback repeat.log && exit 1; sleep 20; done
HF_HOME=/local/data/xy2764/hf CUDA_VISIBLE_DEVICES=0 /local/data/xy2764/envs/recv/bin/python first_call.py --rows fdb-rows --mapper mapper --qwen Qwen/Qwen3-14B --system backend_system_matt.txt --fdb-v3 benchmark_data_v2.json --asr latent-asr.jsonl --repeat repeat.json --out first_call.json > first_call.log 2>&1
