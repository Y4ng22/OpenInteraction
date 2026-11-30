# Latent Handoff: presenter notes

"Latent Communication for Real-Time Interaction Models", COMS E6975 mid-term report (Yang and Sun, Fall 2026).

**Deck:** `latent-handoff-deck.html`, 17 slides, about 11 minutes. Same hand-drawn style as the Sim2Real deck. Content comes only from the report, except slides 2–3, which show the return path as KV (back → front, from the branch) and the handoff probe in the walkthrough, and slide 11, which shows the probe as the gate for an early start.
**Controls:** ← / → change slide, ↓ / ↑ step through builds, P pauses the looping walkthroughs (slides 7 and 11); slide 3 plays once and holds its last state, and R or its ↻ replay button replays it; F fullscreen, Home / End. The sidebar jumps to chapters. Builds play on their own, so you never need to step.
**Colors:** blue = latent route (audio KV), red = text route (the objective), yellow = the frontend (MiniCPM-o 4.5), green = the backend (Qwen3-14B), grey = references (Whisper, correct text).
**Corner tags:** "paper's numbers" / "from the paper" = copied from the report; "paper + code" = report claim, with shapes or settings also checked in the code; "schematic" / "illustrative" = drawn to explain, numbers or examples invented where noted.

| Chapter | Slides | Target time |
|---|---|---|
| Intro | 1–2 | 1:15 |
| Architecture | 3 | 1:00 |
| Frontend | 4–5 | 1:15 |
| Method | 6–9 | 2:50 |
| Results | 10–13 | 2:40 |
| Extension | 14–15 | 1:10 |
| Status | 16–17 | 0:50 |

Running clock: about 1:15 at slide 3, 2:05 at slide 4, 3:20 at slide 6, 6:10 at slide 10, 8:50 at slide 14, 10:00 at slide 16.

---

## 1 · Intro

### Slide 1: Intro: Interactive Front ↔ Back Architecture (~35 s)
- The frontend, MiniCPM-o 4.5 (8 B), is a full-duplex speech model. It stays in the conversation and works in one-second units: in each, it listens or speaks a few tokens.
- It calls fast tools itself. Only the backend, Qwen3-14B, calls slow tools and does the long reasoning.
- The question is how the frontend hands a request to the backend. It does this by calling `spawn_thinking`.
- Both models are open-weight, so we can read and write their KV caches. That is what makes a latent channel possible.

### Slide 2: Intro: Text Handoff vs. Latent Handoff (~40 s)
- Today's handoff is text. The frontend first says an acknowledgment, then writes `spawn_thinking` with an objective: one sentence with every value the user said. The backend re-encodes that text.
- The text drops tone, stress and hesitation, and the backend has to wait until the sentence is written.
- Our route: the frontend's audio KV (keys and values at the audio positions) goes through a mapper into the backend's KV. The backend reads no transcript and no written objective.
- And back (dashed arrow): the backend's answer returns the same way, as Qwen's KV mapped into the frontend's cache.
- The example request and objective on the slide are made up.

## 2 · Architecture

### Slide 3: Architecture: One Request, Two Routes (~60 s, walkthrough)
- One made-up request, "What's the humidity in Miami right now?", shown as the user's speech bubble and followed on both routes at once. The clock at the bottom counts from the end of the request. It plays its five steps once and holds the last state; R or the ↻ replay button (top right) plays it again.
- Step 1, the user speaks: their words appear in the bubble, and each one-second unit of audio KV goes through the mapper into the backend's paged cache while they are still talking (the streaming route; 0.4 s of mapping per request). When the user stops, the backend already holds the request, with no transcript.
- Step 2, the frontend responds: acknowledgment first at 1.1 s, so the user hears a reply at once (frontend latency); `spawn_thinking` comes after it, at 4.6 s. Up to here the two routes are identical.
  - The probe (yellow chip, and the top "probe" lane, set apart from the two measured lanes): a linear probe on the frontend's layer-27 state at the first reply token already reads "hand off", about 4 s before the call. When it fires, the backend starts at once on the audio KV it already holds. Its result is held; the harness releases it when the frontend does call `spawn_thinking` (4.6 s), and discards it if no call comes, so a false fire costs only backend time.
  - The probe lane is an estimate, not a measurement: start at the first reply token (1.1 s) plus the latent backend's 1.6 s, so the tool call is ready at about 2.7 s, against 6.2 s (latent) and 8.4 s (text). What was measured, live on FD-Bench v3 (slide 14): the backend starts at 1.3 s instead of 5.7 s at the call name, and the task completes 3.4 s sooner than the objective route. Say "about" when you read the 2.7 s.
  - If asked: on FD-Bench the probe fired on 54 of 92 handoffs; when it does not fire, the request falls back to the latent lane (start at the call name).
- Step 3, latent route: nothing is left to send. Qwen3-14B on vLLM decodes at once, and the tool call comes at 6.2 s.
- Step 4, text route: the frontend first writes the objective (a median 1.95 s more), and the backend re-encodes it as tokens. The same tool call comes at 8.4 s. Latent is 1.9 s sooner (median paired difference, 418 BFCL-Single items).
- Step 5, result and answer: the answer returns as KV too. Qwen3-14B's keys and values at its answer's tokens go through a second, reverse mapper (Qwen → MiniCPM-o: ridge W₀ plus a trained rank-32 correction) into the frontend's tool-response slot, and the frontend says "It's 78% in Miami." in its own words.
  - Result from the branch (back → front, Stage 3, Nov 13), on FD-Bench v3 + VERA, 333 items: the trained mapper delivers 310 and 307 answers (two seeds) against text's 319 and the untrained map's 216; another item's KV delivers 5–7. Seed 0 is not worse than text (p = 0.093), seed 1 is (p = 0.036), so by the declared rule it fails by one seed; the loss is on VERA Factual (90 vs 97).
  - On FD-Bench v3 the answer starts at 9.2 s vs 11.2 s; that timing was measured with the text return. The KV return's own timing is not measured yet.

Suggested line: *"Same request, same frontend, same backend. The only thing that changes is what crosses the gap: audio KV that is already there, or a sentence the frontend still has to write."*

- The clock marks are medians of each step (from slides 11 and 13), so they don't add up exactly. If asked, use the line from slide 11.
- The probe and the KV return are drawn on the same request, but their numbers come from other runs (live FD-Bench v3; back → front Stage 3). The source line says so.
- The request, the objective sentence and the 78% result are made up, as on slide 2. The slide's source line says so.

## 3 · Frontend

### Slide 4: Frontend: Post-Training for Tool Calls (~30 s)
- The released model made no tool call in full-duplex mode. Its duplex decoder blocks 6,965 tokens, including the newline and the brackets that a tool call needs.
- So we post-trained it. 14,017 samples, each with one correct action for the user's last turn: call a fast tool, hand off, ask for a missing value, chat, or call a fast tool and hand off the rest.
- 14,168 tools from ToolACE and When2Call; Qwen3-14B labels each tool fast or slow; six domains appear only in dev and test. An LLM wrote each sample, and a checker plus four fix rounds cleaned them (97.5% correct on a review of 280).
- Kokoro speaks the user turns with 18 voices. 3,229 self-distilled DailyDialog conversations keep the frontend's duplex habits.
- We train a LoRA adapter (rank 16) on this data; the next slide explains the two adapters.

### Slide 5: Frontend: Post-Training Results (~45 s)
**First, say what the three dots are.** The audience has to know this before the numbers mean anything.
- **Released (open circle):** MiniCPM-o 4.5 as published, with no training from us. It makes no tool calls in full duplex, so the three tool rows have no value for it.
- **First adapter (amber):** a LoRA adapter, rank 16, on the frontend's language model. It is trained once on all the data from slide 4: the 12,632 training samples plus the 3,229 self-distilled DailyDialog conversations. Dev loss drops from 1.57 to 0.399. Its flaw: on short requests it often says nothing.
- **`ft_short` (dark dot), our final frontend:** the first adapter, trained further on 1,668 new short or paused requests mixed with 15% of the old data. It is not a new model, just the first adapter with a repair pass. Every later slide uses `ft_short`.

Suggested line: *"The amber dot is our first adapter, trained on all the tool data. It learned to call tools but often ignored short requests, so we trained it a bit more on 1,668 short or paused requests. That's `ft_short`, the dark dot, and it's the frontend we use from here on."*

Then the results:
- On 695 test items whose tools never appear in training, the correct action goes from 16% to 89%. The first adapter and `ft_short` are about equal on the full set (89.6 vs 89.2; exact tool call 74.1 vs 73.9).
- On short requests, the repair pays off: no reply drops from 39.9% to 0.7%, and the correct action rises from 47.8% to 87.0%.
- The cost: it keeps talking after a cut-in more often (21.2% vs 13.5% released, 18.3% for the first adapter). General behavior is unchanged (92–93%).

## 4 · Method

### Slide 6: Method: The Audio KV Message (~40 s)
- One second of speech gives 10 audio positions. At each position, all 36 layers store keys and values: 8 KV heads of dimension 128 each.
- We take the units before the first unit in which the frontend speaks. Everything after that is the frontend's own reply, not the user's request.
- The backend receives no text of the request.

### Slide 7: Method: The KV Mapper (~55 s, walkthrough)
- The two models share a head layout but differ in depth (36 vs 40 layers) and representation. So each backend layer gets its own map, for keys and values separately.
- Step 1: undo RoPE from the keys, so a key no longer depends on its position. Values need no step here: RoPE only ever rotates queries and keys, never values.
- Step 2: backend layer *l* reads 8 frontend layers, concatenated: 8,192 features.
- Step 3: the main path is the closed-form ridge map W₀ of Heo et al. (8,192 × 1,024), frozen.
- Step 4: a rank-32 correction A·B on the normalized input, which is trained.
- Step 5: add the backend mean, re-apply RoPE at the new positions, and write the 1,024 features (8 heads × 128) into layer *l*.
- Heo et al. use this for prefill reuse within one model family. We use it across families, from audio positions, and add the trained correction.
- If asked which 8 layers: the code picks, for each backend layer, the 8 frontend layers that best predict it on their own. The highlighted layers on the slide are illustrative.

### Slide 8: Method: Training the Mapper (~45 s)
- W₀ and the normalization statistics are fit on text that both models read. They share a tokenizer, so each token gives an exact pair of KV vectors (keys without RoPE). 390,000 pairs from FineWeb-Edu, English Hermes tool chats and Chinese Glaive tool chats (weighted ×4).
- But the ridge fit only ever sees text KV, never the KV of speech, so nothing guarantees it maps audio positions well. That is why we add the correction and train it on speech: spoken versions of the same text sources, plus LibriSpeech recordings.
- The correction is trained by distillation. Teacher: Qwen3-14B reads the correct text and answers; we keep its top 20 next tokens. Student: the frozen Qwen3-14B reads the mapped audio KV instead. The loss is cross-entropy against the teacher's top 20, and the gradient flows through the frozen backend into A and B only.
- 9,926 clips. B starts at zero, so training starts exactly at W₀. AdamW 2×10⁻⁴, batch 8, 2 epochs (about 3.4 h on two GPUs); keep the A, B with the lowest KL on 300 unused clips.
- 671 M fixed parameters, 24 M trained. No item comes from the benchmark.

### Slide 9: Method: Splicing into the Backend (~30 s)
- In the backend prompt, the mapped audio KV takes the place of the user's words, with RoPE applied again at their new positions. Qwen3-14B then decodes the tool call with thinking off.
- vLLM only accepts tokens, so we wrote a KV connector that writes the mapped KV into vLLM's paged cache. Both routes then decode on the same server at the same speed.
- Why it matters: the first receiver, on Hugging Face Transformers, took 0.100 s per token against 0.039 s on vLLM, and made the latent route look slower than it is. The connector is bit-identical to the reference splice, also after ten forced restarts.

## 5 · Results

### Slide 10: Results: Tool-Call Accuracy (~40 s)
- SpeechFCEval, BFCL-Single: 100 dev items for every design choice, 478 held-out items for declared tests only. Each request plays through the frontend twice, so speech, decision and objective are identical and only the backend input differs.
- On the 418 items both routes hand off: latent 82.5%, objective 82.8%. Difference −0.2 points, 95% CI −4.2 to +3.8: a tie.
- Both are below a Whisper cascade (85.6%) and the correct text (94.5%).
- The mismatched-message check passes: another request's KV gives 0%, as does no KV.
- The routes disagree on 17% of items, about equally each way, which motivates the hybrid in next steps.

### Slide 11: Results: Handoff Latency (~45 s, walkthrough)
- Medians on the held-out items. The frontend starts its acknowledgment 1.1 s after the request ends and names the tool at 4.6 s. Writing the objective takes a median 1.95 s more.
- The objective route waits for that sentence. The latent route starts at the decision, because it needs no objective. After the start, both backends take about the same time (1.5 and 1.6 s).
- Result: tool call at 6.2 s instead of 8.4 s; 1.9 s sooner (median paired difference), on 413 of 418 items, p < 10⁻⁶⁰. Mapping costs 0.4 s per request and runs while the user speaks.
- Early start (dev only) decodes at the first spoken word and gets the call at 4.63 s, but on its own it also decodes the 12% that are never handed off: 11.6% of backend time wasted.
- The probe is the gate for this (yellow diamond): start early only when the probe reads "hand off" at the first reply token. Live on FD-Bench v3 it fired falsely on only 3 of 93 non-handoff items, and the backend started at 1.3 s (slide 14). The 4.63 s and 11.6% are dev numbers without the probe; the 3 of 93 is the live probe run.
- The marks are medians of each step, so they don't add up exactly.

### Slide 12: Results: Accuracy by Subset (~40 s)
- BFCL-Parallel (English, many calls): latent is 10.1 points worse, the only significant English result. It gets the right number of calls on 300 of 368 (objective 338) and misspells heard names.
- The Chinese subsets look like wins for the KV, but the frontend writes 98% of Chinese objectives in English, which hobbles the text route. Not evidence for the KV.
- SmartInteract failed the declared mismatched-message check (another request's KV got 9 of 435 right, by chance on short commands), so we don't use its accuracy.
- Time saved holds everywhere: 1.5 to 7.3 s, faster on 97.6–99.8% of items.
- Only BFCL-Single and one pooled test over the other four were declared before the runs.

### Slide 13: Results: End-to-End Loop (~35 s)
- The full loop. The return path is "verbatim": the backend's answer is written into the frontend's KV cache between two one-second steps, as if the frontend had said it, and the frontend then speaks it. Without a return path the frontend relayed 7% of tool values; with verbatim, 97%. This path is still text.
- FD-Bench v3 and VERA Factual have the same answer length in both routes, so they show the handoff gain directly: 9.2 vs 11.2 s and 7.2 vs 9.2 s.
- FD-Bench accuracy leans to the objective (46 vs 52 of 75), not significant (p = 0.18). VERA Factual is near zero for both because the backend has no web search.
- VERA Science and Math also start sooner, but the latent backend writes shorter reasoning (1,026 vs 1,743 tokens on Science), so most of that gap is not the handoff.

## 6 · Extension

### Slide 14: Extension: Early Handoff Probe (~40 s)
- The frontend writes its call after the acknowledgment, a median of 22 tokens (4 s) after its reply starts.
- A linear probe on the hidden state at the first token of the reply already predicts the handoff: AUC 0.79, 0.94, 0.97, 0.97 at layers 9, 18, 27, 36 (we use 27). Three-way (hand off, own tool, talk): 90% vs 40% for the majority class.
- When the probe fires, the backend starts speculatively. The harness releases the result only if the frontend then calls `spawn_thinking`; otherwise it discards it.
- Live on FD-Bench v3: the backend starts at 1.3 s instead of 5.7 s (call name) or 7.5 s (objective). The task completes 3.4 s sooner than with the objective route, with about the same pass counts. The probe fired on 54 of 92 handoffs and falsely on 3 of 93 other items.

### Slide 15: Extension: Tone in the Audio KV (~30 s)
- Probes on the frontend's KV rows read emotion at 0.73 (chance 0.17) and the stressed word at 0.99 (chance 0.19), above acoustic features and text.
- But the cues go unused. Asked how the speaker sounds, the frontend is right on 0.18–0.21. It picks the meaning of a stressed sentence on 57.3% (chance 50%), against 67.9% from text with the stressed word marked. Through the current mapper, the backend reads emotion at 0.27.
- Next for RQ2: train the mapper on stress, and build items where tone changes the correct action.

## 7 · Status

### Slide 16: Status: Research Questions (~30 s)
- RQ1 alignment: partly. A tie on English single calls, 10 points behind on many calls, both routes below Whisper.
- RQ2 information: partly. The KV has the cues; the frontend doesn't say them and the mapper passes little.
- RQ3 efficiency: yes for the handoff direction. The return direction is not started.
- We write each main test before the run. Three results changed once we looked: a gain from more data was a low first seed; the latent route was faster only against equally slow code; SmartInteract failed the check.

### Slide 17: Status: Next Steps and Timeline (~20 s)
- By Nov 22: fix the English objectives for Chinese requests in frontend training; get the decision earlier (threshold 0.5 gives 71 of 92 with 8 false fires in 93; probe each acknowledgment token; layer-25 KV rows at AUC 0.98; a trained handoff token if needed).
- By Dec 6: fine detail (train on many-call and unusual-value requests, try audio KV plus objective); add the KV of later speech when the user keeps talking; an objective-route fallback under load (above 16 sessions the connector can lose a stored prompt); RQ2 tone items.
- Then: SmartInteract with a baseline that can call tools, why the latent backend reasons less on VERA, and sending the answer back as KV. Final report.

---

## How the claims were checked

Every number on the slides is from the report. I checked what I could against the `latent-comm` branch of `Latent-OpenInteraction` (commit `dc9adfd`), read with `git show` without touching the checkout.

**Matches the code or the run logs**

| Claim | Where |
|---|---|
| 36 frontend layers, 40 backend layers, 8 KV heads × 128 | `experiments/latent-kv-transfer/common.py` |
| 8 frontend layers per backend layer; W₀ ridge; keys mapped without RoPE | `fit_map.py`, `train_map.py` |
| Rank 32, AdamW 2×10⁻⁴, batch 8, 2 epochs, validation every 200 steps on 300 clips | `train_map.py` defaults |
| B starts at zero; loss is cross-entropy against the teacher's renormalized top 20 | `train_map.py` |
| 671 M and 24 M parameters | 40 × 2 × 8,192 × 1,024 = 671 M; 40 × 2 × (8,192 × 32 + 32 × 1,024) = 23.6 M |
| 9,926 clips; about 390K calibration tokens | `latent-kv-transfer/README.md` |
| Held-out: 345 vs 346 of 418 (82.5 / 82.8%), +36 / −37, McNemar p = 1.0; 6.20 vs 8.43 s; 413 of 418 faster; Wilcoxon p = 1.7e-66; median paired difference 1.94 s | README, held-out live test |
| Dev: early start 4.63 s, streaming 6.25 s, objective 8.45 s; 11.6% wasted decode | README, connector live test |
| Table 5 counts (228 vs 265 of 368; 88 vs 59 of 200; 13 vs 8 of 85; 9 of 435 wrong-KV hits); 98% of Chinese objectives in English; 300 of 368 right call counts | README, rest of SpeechFCEval |
| Table 6 (9.17 / 11.17 s, 7.18 / 9.17 s, 46 vs 52, p = 0.18, 47 / 81 s, 131 / 183 s, 1,026 vs 1,743 tokens, wrong KV 0 and 1) | `experiments/e2e-bench/README.md` |
| Return path 7% → 97% of tool values | `STATUS.md`, return-path bench |
| 0.100 vs 0.039 s per token; bit-identical after 10 forced restarts; prompt eviction above 16 sessions | README, connector results |
| First mappers: W₀ 78% vs Whisper 86% (dev); 88.1% vs 86.4% held-out | `STATUS.md` |
| `ft_short` 89.2% correct action (620 of 695) and 73.9% exact calls (198 of 268) | README (quoted as Xinzhuo's figures) |

**In the report but not in the branch, so checked against the paper only:** the frontend training data and most of Table 1 (§3.1), the handoff probe and Table 2 (§3.2), the harness additions (§3.3), the tone probes and Table 3 (§3.4), the 10 audio positions per second, and the 0.4 s / 1.95 s / 1.5 s / 1.6 s latency breakdown. The source tags on slides 4, 14 and 15 say so.

**Worth knowing before questions**
- The code chooses each backend layer's 8 frontend layers by how well each predicts that layer alone. The report doesn't say how they're chosen, so slide 7 marks its layer choice as illustrative.
- The branch records a second, pre-declared SmartInteract check (Nov 9) with two independent pairings, which SmartInteract passed. The report still excludes SmartInteract's accuracy ("we may reverse this decision"), and so does the deck.
- Saved time per subset (Table 5) is a median paired difference; it is not the difference of the two medians, which is why ACEBench-Single shows 2.8 s while its medians differ by about 3.2 s.
