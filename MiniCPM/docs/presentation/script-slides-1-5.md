# Script: slides 1–5 (Xinzhuo)

Spoken script, English to say, Chinese alongside. 635 English words: about 4:53 at a relaxed 130 words a minute, about 4:55 with pauses. Hard limit 4:00.

| Slide | Words | Time | Running clock |
|---|---|---|---|
| 1 · Interaction model and the handoff | 115 | 0:55 | 0:55 |
| 2 · Text vs latent | 81 | 0:35 | 1:30 |
| 3 · One request, two routes | 231 | 1:50 | 3:20 |
| 4 · Post-training | 161 | 1:15 | 4:35 |
| 5 · Results | 47 | 0:20 | 4:55 |

---

## Slide 1 · Interaction model and the handoff (0:55)

> We work on interaction models. The user interacts with a frontend model, either chatting or giving it tasks. If a task is simple, the frontend calls the tool itself; if it's complex, it delegates it to a backend model. Here the frontend is MiniCPM-o, a full-duplex speech model, and the backend is Qwen3-14B.
>
> Normally, this delegation is a function call, `spawn_thinking`, and it passes text. Our approach is to communicate in latent space instead of handing off text, which saves one round of encoding and decoding. All the models we use are open-weight, which is why we can use their KV caches directly. So what's the difference between a text handoff and a latent one?

> 我们做的是交互模型。用户跟前台模型交互，支持闲聊也支持发布任务。如果任务简单，前台自己调工具；任务复杂，就委派给后台模型去做。这里前台是 MiniCPM-o，全双工语音模型；后台是 Qwen3-14B。
>
> 通常情况下，这个委派是一个 function call，`spawn_thinking`，并且传的是文字。我们的做法是使用 latent 进行 communication，不用文字交接。这样可以省去一组encode和decode的过程。我们用的模型都是开源权重，所以才能直接用它们的 KV cache。那文字交接和 latent 交接到底差在哪？（翻到下一页）

## Slide 2 · Text vs latent (0:35)

*(Answers the question slide 1 ends on.)*

> Here's the text handoff. The frontend first says "sure, let me check," then writes one sentence summarizing what the user said, and the backend reads it and reasons from it. This loses some information, and the backend can only start once it has the whole sentence.
>
> Our approach: we map the frontend's KV at the audio positions into the backend's KV, and the backend reads it directly. No transcript, and no written delegation objective. The answer comes back the same way.

> 文字交接是这样的：前台先说一句"好，我查一下"，再写一句话，把用户说的内容summary一下写进去，后台读这句话进行推理。这样会丢掉一些信息，而且后台得收到完整的这句话之后才能工作。
>
> 我们的做法：把前台在音频位置上的 KV 映射成后台的 KV，后台直接读。没有转写，也不用写委派目标。答案也用同样的方式传回来。

## Slide 3 · One request, two routes (1:50)

> Let's follow one request: "What's the humidity in Miami right now?" The clock starts when the user stops.
>
> While they speak, each second of audio KV is already mapped into the backend, so when they stop, the backend already has the request.
>
> The frontend replies at 1.1 seconds. In the text version, to keep the frontend's latency low, it first says "sure, let me check," and the tool call comes later: it starts at 4.6 seconds, the whole objective has to be written before anything goes to the backend, and the backend reads it again, so the tool call comes at 8.4. The latent version can cut the call off at the tool name: the frontend outputs `spawn_thinking` first and hands off right there, with nothing else to send. That costs only about 0.3 seconds before it says "sure, let me check." The backend starts right away, and the tool call is ready at about 3 seconds, about 5 seconds sooner.
>
> The probe lane on top is even earlier. We trained a probe that reads the frontend's hidden states to decide whether to hand off, which also saves the time of writing the tool name. The backend starts at the frontend's first reply token, and if no call comes, the result is simply dropped. Finally, the tool result comes back as KV through a second mapper, and the frontend says it.

> 跟着一个请求走："迈阿密现在湿度多少？"时钟从用户说完开始算。
>
> 用户说话的时候，每一秒的音频 KV 就已经映射进后台了，所以用户一说完，后台手里已经有这个请求。
>
> 前台 1.1 秒开口。文本版为了前台的延迟，先说"好，我查一下"，工具调用放在后面：4.6 秒才开始写，要把objective写完才能发到后端，后台再读一遍，8.4 秒才出工具调用。latent版可以在工具名截断：前台先输出 spawn_thinking 就向后台委派，不需要额外传信息，只多花大约 0.3 秒，然后再说"好，我查一下"。后台马上开始，大约 3 秒出工具调用，快了大约 5 秒。
>
> 最上面的 probe 那条更早，我们训练了一个probe去感测hidden states来判断是否要委派，这样还能省去写工具名称的时间。当前台模型回复第一个 token 时就让后台开始，如果最后没有调用，结果直接丢掉。最后，工具结果通过第二个 mapper 以 KV 传回前台，前台把它说出来。

## Slide 4 · Post-training (1:15)

> But first, a problem: the released MiniCPM-o never calls a tool in full-duplex mode. Its decoder blocks 6,965 tokens that a tool call needs, and it can't tell fast tools from slow ones either. So we post-trained it. We built about 14,000 samples, each with one correct action: call a fast tool, hand off, ask for a missing value, or just chat. We synthesized them with TTS in 18 voices, and added normal conversations, that is, self-distillation, so it keeps its duplex habits.
>
> You might ask how it tells fast tools from slow ones. Learning that boundary directly is hard, because the same tool can take different amounts of time in different settings. So we give the frontend a list of fast tools and the backend a list of slow tools. Instead of judging fast versus slow, the frontend learns whether it can finish the task with the fast tools it has; if it can't, it hands off to the backend.

> 但一开始有个问题：发布版的 MiniCPM-o 在全双工模式下从来不调工具，它的解码器把工具调用要用的 6965 个 token 屏蔽了。并且他也不会区分快慢工具。所以我们做了后训练：构建了大约 14,000 条样本，每条只有一个正确动作：调快工具、交给后台、追问缺的信息，或者正常聊天。用 18 种不同音色 TTS 合成，再加普通对话，也就是自蒸馏，让它保住全双工的习惯。
>
> 当然你们也许会问如何区分快工具，直接泛化这个边界很难，因为同一个工具在不同场景下耗时不一样，所以我们给前台指定快工具list，后台给慢工具list，训练目标从判断快慢工具改为训练前台是否能够根据手中的快工具列表来完成任务，如果工具不够不能完成就委派给后台。

## Slide 5 · Results (0:20)

> On tools it never saw, the correct action goes from 16 to 89 percent, and tool-call accuracy stays about the same. On short requests, "no reply" drops from 40 percent to under 1. The cost: it talks over a cut-in a bit more, 21 versus 13 percent.

> 在没见过的工具上，正确动作从 16% 到 89%。调用工具的准确率几乎不变。短请求上，"不回复"从 40% 降到不到 1%。代价是用户插话时它更容易继续说，21% 对 13%。
