#!/bin/bash
# Streaming ASR for the text-handoff baselines (NVIDIA 2609.19334 / SALMONN-duo style): NVIDIA Parakeet-TDT-0.6B-v3 via NeMo.
# uv env on Multilingual (python3.12 here has no ensurepip); torch matches the driver (CUDA 12.6).
set -x
export UV_CACHE_DIR=/local/data/xy2764/.uvcache
U=/local/data/xy2764/.local/bin/uv; E=/local/data/xy2764/envs/nemo-asr; H=/local/data/xy2764/hf-baselines; mkdir -p $H
$U venv -p /usr/bin/python3.12 $E || exit 1
$U pip install -p $E/bin/python torch==2.8.0 torchaudio==2.8.0 --index-url https://download.pytorch.org/whl/cu126 || exit 1
$U pip install -p $E/bin/python "nemo_toolkit[asr]" soundfile huggingface_hub || exit 1
HF_HOME=$H $E/bin/python -c "from huggingface_hub import snapshot_download as s; print(s('nvidia/parakeet-tdt-0.6b-v3'))" || exit 1
HF_HOME=$H $E/bin/python -c "import nemo.collections.asr as a, torch; print('nemo ok', torch.__version__, torch.cuda.is_available())"
echo "INSTALL DONE"
