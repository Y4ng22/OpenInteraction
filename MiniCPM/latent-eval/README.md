# Latent hand-off evaluation (SpeechFCEval)

Scripts for the latent hand-off experiments: MiniCPM-o front end (div_fim3 LoRA + delegation marker) hands off to a
Qwen3-14B back end through latent rows and a KV mapper. They run on the lab server under `/local/data/xy2764`. The
harness (`speechfc_latent_vllm.py`, `sfc_marker.py`) and the mapper trainer (`train_mapper.py`) live there; this folder
keeps the scripts added in the 11/28–11/30 round.

## Layout

- `speechfc/`
  - `prep_toolace.py`: selects ToolACE items for mapper KD in SpeechFCEval's layout and synthesizes them with Kokoro TTS.
    No function names are shared with SpeechFCEval.
  - `teacher_sfc.py`: writes the KD teacher (Qwen3-14B reading the correct text, top-20 log-probs).
  - `run_toolace_rows*.sh`: saves the front end's live rows for the ToolACE items (two GPU lanes).
  - `run_mapper_v5.sh`: trains mapper-tool, then evaluates it on Parallel and Single and runs the Parakeet streaming
    baselines.
  - `run_par_v2*.sh`: Parallel runs: latent, text objective, and the live Parakeet baselines.
  - `run_single_base_b.sh`: the live Parakeet baselines on Single.
  - `run_diag_v2.sh`, `read_rows.py`: read test (do the rows hold the request?).
  - `load_guard.py`: checks every latent load in a run.
  - `call_times.py`: per-call times.
  - `fdb_live_asr.py`: client for the live ASR server.
- `live_asr/`
  - `live_asr_server.py`: live ASR server for Parakeet-TDT-0.6B-v3 (NeMo). Mode `now` streams, `flush` waits for the
    final transcript, `full` runs one pass on the whole turn.
  - NeMo configs and debug scripts.

## Results (Parallel, 372 items, live full duplex)

| Hand-off | Acc. | Median latency (s) |
|---|---|---|
| NVIDIA-style: Parakeet, whole turn | 77.4 | 5.74 |
| Text objective (ft_short front) | 68.0 | 13.41 |
| Latent, mapper-div | 72.8 | 5.49 |
| Latent, mapper-tool | **78.2** | 5.51 |

- Paired on the 370 items every row hands off, mapper-tool vs NVIDIA-style is +35 / −38 (p = 0.82). Against
  mapper-div it is +29 / −9 (p = 0.002).
- mapper-tool continues mapper-div with KD on ToolACE, with no SpeechFCEval data. Its checkpoint was picked on the
  ToolACE and division dev sets.
- Pending: the Single regression check, the Parakeet streaming row, and FD-Bench with mapper-tool.
