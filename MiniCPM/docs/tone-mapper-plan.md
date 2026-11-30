# Plan: one mapper that carries prosody, where the same words mean opposite things

Draft, 2026-11-05, revised the same day. Owner: Xinzhuo. For review before any data is built or any training starts.

## Goal

We target the case where **the same words, said differently, mean opposite things**. Examples:

| Cue | Same words | Meaning A | Meaning B |
|---|---|---|---|
| Intonation | "Cancel my three o'clock." | falling: an order, so cancel it | rising: a question, so confirm first |
| Sarcasm | "Great, add another meeting." | sincere: add it | sarcastic: the user doesn't want it |
| Sentence stress | "I didn't say *she* took it." | someone else took it | (stress on *took*) she did something else with it |

In each case the transcript is identical, so a text handoff that passes the words is at chance by construction. Text
can win only if the frontend notices the cue and writes it into the objective. Latent wins if the cue sits in the
frontend's rows and the mapper carries it to Qwen3-14B. This is the result the speed and tool-call work cannot give.

As Matthew suggested, there is **one mapper**. We continue training his `kd-r32-ftd` on a mix of its tool-call data and
the new prosody data, so that the same mapper carries the request and the cue.

## Step 0: measure first, no training

Three questions decide the story:

1. **Do the frontend's rows hold the cue?** Run a linear probe on `ft_short` rows in duplex format, grouped by speaker.
   The labels are the stressed word, question vs order, and sincere vs sarcastic.
2. **Can the frontend say it?**
   - Ask MiniCPM-o (`ft_short`) what the speaker meant, in StressTest's multiple-choice format.
   - Check whether its `spawn_thinking` objectives mention the cue.
   - This sets the strongest text baseline.
3. **Does Qwen get it through today's mapper?** Feed `kd-r32-ftd` rows, ask the same multiple-choice question, and
   compare with text alone (chance) and with the other variant's rows.

Reading the outcome:

- If (1) is high and (2) is low, the claim is that the frontend hears the cue but cannot put it into words, and latent
  passes it on. This is the best case.
- If (2) is high, latent must at least match "text + the frontend's description", and win on speed or on cues the
  frontend leaves out.
- If (1) is low, the cue is lost in the sender, and this line stops for that cue.

The CREMA-D results of 11/03 (emotion) still show that the rows hold tone. But emotion is not a meaning flip, so it is
no longer the target.

## Data

| Data | What | License | Use |
|---|---|---|---|
| StressTest (`slprl/StressTest`) | 218 real recordings, 101 texts, several stress patterns each, with the meaning of each | CC BY-NC 4.0 | test (stress) |
| StressPresso | real Expresso speech, stress annotated | CC BY-NC 4.0 | test (stress) |
| Stress-17K (`slprl/Stress-17K-raw`) | synthetic, ~17K clips, ~4.5K automatically verified | CC BY-NC 4.0 | training (stress) |
| **Prosody-flip handoff set (ours)** | spoken tool requests in pairs: question vs order, sincere vs sarcastic; the correct backend action differs within a pair | ours | training (TTS) and test (recorded by people) |
| Matthew's `kd-r32-ftd` training rows, a subset | ~2,000 clips with teacher answers | ours | tool replay, so tool accuracy holds |
| CREMA-D | emotion, 91 actors | ODbL | optional, already on Coffee |

**Our handoff set.**

- Each pair holds one request in two prosodies with two correct actions. Example: `cancel_event(...)` vs a
  confirmation question to the user.
- Training speech: TTS with style control (for example CosyVoice3's instruct mode). We keep only clips that pass a
  Whisper check and an intonation check (pitch slope at the end).
- Test speech: about 100 pairs recorded by people (us and volunteers), so the test is not synthetic.
- Scored by pair: both halves of a pair must be right.
- The tool domains come from our delegation tool pool.

## Training (planned in any case; step 0 sets the baselines, it does not decide whether we train)

- **Mapper.** Matthew's form, unchanged: frozen ridge base W₀ (`ridge-k8-fineweb+hermes+glaive-zhx4`) plus the rank-32
  correction. We start from `kd-r32-ftd-s1` and keep training. Code: his `train_map.py`, with new teacher sets.
- **Rows.** Duplex format with decoys, as `kd-r32-ftd` uses (his `collect_duplex.py`).
- **Teacher.** Qwen3-14B reads the transcript with the cue written in, then answers. For example:
  - "Cancel my three o'clock? (said as a question)"
  - "I didn't say *she* took it. (stress on 'she')"
  - "Great, add another meeting. (said sarcastically)"
- **Teacher prompts.**
  - Trained: the multiple-choice meaning question; "what does the speaker want, in one sentence"; the handoff itself,
    with the item's tools, where the teacher writes the tool call or asks to confirm.
  - Never trained, evaluation only: "You are a voice assistant. Respond to the user."
- **Student.** The same frozen Qwen3-14B, mapped rows only, no transcript.
- **Loss.** As in `train_map.py`: cross-entropy against the teacher's top-20 distribution. Batches mix prosody clips
  and tool clips (1:1 to start).

## Evaluation (pre-declared, run once)

| Test | Pass if |
|---|---|
| StressTest and StressPresso reasoning (real speech, never trained on) | new mapper above `kd-r32-ftd` and above chance (exact test, α = 0.05) |
| Our handoff set, recorded test pairs | pair accuracy above text handoff and above "text + frontend's description" |
| BFCL-Single dev, 87 handoffs | no significant loss against `kd-r32-ftd` (exact McNemar) |

Text baselines with the cue written in. They show what a text handoff can reach when someone writes the cue down:

- **WhiStress cascade.** StressTest's own baseline: WhiStress (ASR plus stress detection) marks the stressed words,
  and Qwen reads the marked transcript. StressTest reports up to 66.9% on stress reasoning with a text LLM.
- **Oracle tags.** The correct transcript with the correct stress or intonation marked. StressTest reports up to
  86.2%. This is the upper bound for any text route.
- **Text + the frontend's description.** What our fine-tuned frontend itself writes about the cue.

Controls on every test:

- **Rows of the pair's other variant.** The key check: the answer must flip with the rows.
- **Another item's rows.**
- **Text only.**

## Steps and time

| Step | Work | Estimate |
|---|---|---|
| 0 | download StressTest, StressPresso, Stress-17K to Coffee; probe and frontend checks; receiver check once Matthew's files arrive | 1 day |
| 1 | in parallel: Stress-17K rows in duplex format and teacher answers | 1 day |
| 2 | **your review of the training data (split, cue notes, a sample of teacher answers)** | — |
| 3 | train two seeds; StressTest / StressPresso and BFCL dev | 1 day |
| 4 | build the handoff set (TTS training, recorded test), train, evaluate | after the midterm |

For the midterm (11/9–11/11), steps 0 to 3 on stress. The handoff set is the main result for the
paper and comes after. Coffee has 120 GB free on `/local` and GPU 3 idle now.

## Open questions

1. Sarcasm is hard to agree on even for people. Should the handoff set start with question vs order only, the
   clearest flip, and add sarcasm later?
2. Who records the test pairs, and how many speakers? More speakers make the test stronger.
3. Visual and action information come after this, in the same single mapper.

## Related work to position against

- **StressTest** (Yosha, Maimon, Adi; ACL 2026). Speech LMs are near chance on stress meaning; fine-tuning on
  Stress-17K fixes it inside one model. We pass the cue between models instead.
- **VoxParadox** (Pang et al.; ICML 2026). When speech and words conflict, audio LLMs follow the words; cues fade at
  the encoder–LLM interface.
- **Latent Cache Flow** (Rossi, Raghunath, Wu; ICML 2026). Text-to-text latent transfer, no speech.
