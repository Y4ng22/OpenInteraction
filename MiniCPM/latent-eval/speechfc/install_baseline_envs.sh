#!/bin/bash
# Envs for the reproduced baselines (user: "其他文章用什么你就用什么"), Multilingual only, CPU/network only:
#   kyutai  moshi (Kyutai's official streaming inference) + silero-vad; weights kyutai/stt-1b-en_fr (MoshiRAG's 1B streaming ASR)
#   nemo    nemo_toolkit[asr]; weights nvidia/parakeet-tdt-0.6b-v3 (NVIDIA 2609.19334's external ASR)
set -x
E=/local/data/xy2764/envs; H=/local/data/xy2764/hf-baselines; mkdir -p $H
/usr/bin/python3.12 -m venv $E/kyutai && $E/kyutai/bin/pip install -q --upgrade pip && $E/kyutai/bin/pip install -q moshi silero-vad soundfile soxr huggingface_hub \
  && HF_HOME=$H $E/kyutai/bin/python -c "from huggingface_hub import snapshot_download as s; print(s('kyutai/stt-1b-en_fr'))" \
  && $E/kyutai/bin/python -c "import moshi, silero_vad; print('kyutai env ok', moshi.__version__)"
/usr/bin/python3.12 -m venv $E/nemo && $E/nemo/bin/pip install -q --upgrade pip && $E/nemo/bin/pip install -q "nemo_toolkit[asr]" soundfile \
  && HF_HOME=$H $E/nemo/bin/python -c "from huggingface_hub import snapshot_download as s; print(s('nvidia/parakeet-tdt-0.6b-v3'))" \
  && $E/nemo/bin/python -c "import nemo.collections.asr as a; print('nemo env ok')"
echo "INSTALL DONE"
