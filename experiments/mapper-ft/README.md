# Mapper retraining (mapper v2)

Continues Matthew's `kd-r32-ftd-s1` mapper (frozen ridge map W0 + rank-32 correction A, B) so that Qwen3-14B acts on
the frontend's mapped rows as it does on the correct text. W0 and Qwen3-14B stay frozen; only A, B train.

**Objective.** The teacher is Qwen3-14B reading the correct text of each DelegationSet request (backend prompt with
the item's tools and same-domain decoys; multi-step jobs get simulated tool results); it is run once, greedy, and its
top-20 log-probabilities at every response token are stored (`teacher_hf.py`). The student is the same model with
the user's words replaced by the mapped rows; loss is cross-entropy against the teacher's renormalised top-20 at each
teacher token, averaged per step then over steps (`train_mapper.py`). Only items the teacher gets right are used.

**Rounds.**
1. `mapper-ep1`: DelegationSet train handoffs (3,364 handoff/split + 1,300 call items), rows from the live duplex
   frontend (`collect_rows*.py`, `build_configs.py`).
2. `mapper-codes` (mapper v2, used everywhere else): + 1,752 spelled-code items (`gen_codes.py`, `tts_codes.py`) and
   1,500 replayed round-1 records (`mix_teacher.py`).
3. `mapper-rb` (noise, fillers, speed; `gen_rb.py`, `tts_rb.py`): validation KL never fell below its start, so no
   checkpoint was exported; the rule fixed beforehand is in `SELECTION-rb.txt`.

**Selection** uses DelegationSet dev only (`dev-eval/eval_dev.py`; `kyutai_dev.py` and `patch_eval_asr.py` add the
streaming-transcript conditions). FD-Bench v3 and BFCL-Single are test sets.

| | DelegationSet dev, exact tool set (340) | FD-Bench v3 strict pass (92, probe trigger) | BFCL-Single test (478) |
| --- | --- | --- | --- |
| mapper v1 (`kd-r32-ftd-s1`) | 206 | 32 | 77.6% |
| mapper v2 (`mapper-codes`) | 308 | 40 | 82.0% |
| Correct text / Whisper | 297 (text) | 42 (Whisper, name trigger) | 80.1% (Whisper) |

`analysis/`: the E7 checks on FD-Bench (`qwen_repeat.py`: Qwen repeats the user's words from the rows;
`first_call.py`: first backend step from rows directly, rows repeated first, or Whisper). v1 vs v2: words recovered
0.855 vs 0.850; right first tool acting directly 78 vs 88 of 92 (repeating first: 92 vs 91).

Teacher records, rows and checkpoints are on the servers (`/local/data/xy2764/mapper-ft/`), not in git.
