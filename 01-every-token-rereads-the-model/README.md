# Chapter 1 · Why your GPU is mostly waiting

▶ **Watch the video:** [Give Me 17 Minutes, and LLM Inference Will Finally Click Forever](https://youtu.be/X-WnkWJU6bI) (Inference 101 on YouTube)

![Chapter 1 board: every token re-reads the whole model](board.png)

[Open in Excalidraw](https://excalidraw.com/#url=https://raw.githubusercontent.com/iamAbhi-916/inference-101/master/01-every-token-rereads-the-model/board.excalidraw) to explore or edit your own copy of the board.

*Inference from first principles. Board sections are tagged like (board ②).*

---

## Scene 0 · A number that should bother you (board ①)

An H100 does about **989 trillion** floating-point operations every second (dense BF16).

Llama-3-8B has about **8 billion** weights. To produce one token, each weight is multiplied once and added once, so that's two operations per weight, or about **16 billion operations per token**.

Divide one by the other:

> 989 trillion ÷ 16 billion ≈ **61,000 tokens per second.**

Now run that model on that GPU for one user. The best you can *possibly* get, even with perfect software, is about **209 tokens per second**.

Not 61,000. Somewhere between the spec sheet and reality, a factor of about **295** disappeared.

> **Pause and ponder.** The GPU is clearly not slow at math. So what *else* has to happen before a single multiplication can take place?

---

## Scene 1 · What a model actually is (board ②)

Strip away the mystique and a model is a pile of numbers: **8.03 billion** of them. Stored in BF16, each takes 2 bytes:

> 8.03 B × 2 bytes ≈ **16 GB**

Those 16 GB live in the GPU's main memory, called **HBM**. Picture it as a **pantry**: huge (80 GB) but *off the counter*.

The math happens in the **Tensor Cores**. Picture a **chef**: blindingly fast, but able to cook only what is on the counter right now.

Between the pantry and the counter there is a **door**. On an H100, that door moves **3.35 TB per second**. That sounds enormous. Hold that thought.

Why not keep all the ingredients on the counter? Because the counter is tiny. The chip's fast on-chip memory is tens of megabytes (about 50 MB of L2 cache). The model is 16 *gigabytes*, roughly 300× too big.

---

## Scene 2 · Generating text is a loop (board ③)

Here is what happens when you hit Enter:

1. Your prompt becomes tokens.
2. A **forward pass** pushes them through all 32 layers.
3. Out come **128,256 scores**, one per word in the vocabulary.
4. Pick one token, append it, and **go back to step 2**.

The crucial detail is step 4. Token *n+1* depends on token *n*, so you can't compute them in parallel. **One pass gives you one token.**

And every pass uses every weight. So for every single token, all 16 GB have to come through the door *again*.

> **Pause and ponder.** You now have everything you need to solve the puzzle. Time the two jobs: carrying versus cooking.

---

## Scene 3 · Time the two jobs (board ④)

**Carrying** the ingredients:

> 16 GB ÷ 3.35 TB/s ≈ **4.8 ms**

**Cooking** them:

> 16 GFLOP ÷ 989 TFLOP/s ≈ **0.016 ms**

Draw those as two bars and one is about **300× longer** than the other. The chef works for 0.016 ms, then stands around for the rest of the 4.8 ms waiting for the next delivery. The cores are idle **99.7%** of the time.

One token every 4.8 ms works out to 1 ÷ 0.0048 ≈ **209 tokens/second**. That's the ceiling from Scene 0. The missing 295× was never lost in the math. It was lost **in the doorway**.

---

## Scene 4 · Give the ratio a name (board ④, roofline in ⑤)

What matters isn't how fast the chef is, or how wide the door is, but **how much cooking you get per delivery**:

> **arithmetic intensity** = operations ÷ bytes moved

For decode, each 2-byte weight feeds 2 operations, giving **≈ 1 operation per byte**.

How much does the H100 *need* to keep its chef busy?

> 989 TFLOP/s ÷ 3.35 TB/s ≈ **295 operations per byte**

That's the GPU's **balance point**.
- Below 295, the door is the limit: **memory-bound**.
- Above 295, the chef is the limit: **compute-bound**.

Plot speed against intensity and you get the **roofline**: a slope (memory-bound) that hits a flat ceiling (compute-bound) at 295.

Look at that number again. **295** is the factor that vanished in Scene 0. That's no coincidence. The gap between "math says" and "reality" *is* the gap between what the hardware wants (295) and what decode gives it (1).

---

## Scene 5 · The twist: the prompt is fast (board ⑤)

There's one moment when the chef *is* busy. When you send a 1,000-token prompt, all 1,000 tokens are known up front, so nothing has to wait for anything. One trip through the door serves **1,000 tokens at once**:

> intensity ≈ **1,000 operations per byte**, well past 295, so **compute-bound**
>
> 1,000 × 16 GFLOP ÷ 989 TFLOP/s ≈ **16 ms** for the whole prompt

So every request has two very different phases:

| Phase | What happens | Reuse per weight read | Bound by | Sets |
|---|---|---|---|---|
| **Prefill** | read the whole prompt | ×1,000 | compute | **TTFT** (time to first token) |
| **Decode** | write one token at a time | ×1 | memory | **TPOT** (time per output token) |

That's why the answer starts quickly and then *drips* out.

### One catch: both phases share the GPU (board ⑤, bottom row)

On a normal server, prefill and decode run on the same GPUs. Say several users are mid-answer, each getting a token every 4.8 ms, and a new 1,000-token prompt arrives. If the scheduler runs that prefill first, every one of those users waits for it:

> 16 ms (prefill) + 4.8 ms (their decode step) ≈ **21 ms** for that token, instead of 4.8 ms

(Ideal numbers, assuming the whole prefill runs before the next decode step. Real schedulers soften this by splitting the prompt into chunks, called chunked prefill.)

There's a second problem. Prefill is compute-bound and decode is memory-bound, so they want different setups (how many GPUs, how to split the model). On shared GPUs you can only tune for one.

The fix is to give each phase its own GPUs. Prefill GPUs read the prompt and build the KV cache, then ship it to decode GPUs that only generate tokens. The price is moving that KV cache between GPUs. This is **prefill/decode (P/D) disaggregation**, and it gets its own chapter (Ch 15). DistServe reports up to 7.4× more requests served within latency targets.

---

## Scene 6 · Watch it on a clock (board ⑥)

Put three lanes on a timeline: the door (HBM reads), the chef (Tensor Cores), and the user's screen.

- **0–16 ms (prefill):** the chef is busy the whole time. The user sees nothing yet. That's TTFT.
- **After that (decode):** the door is busy in solid 4.8 ms blocks. The chef shows up as thin slivers, 0.016 ms each. One token reaches the screen every 4.8 ms.

During decode, the chef is busy **0.3%** of the time. Everything else in this course is about that picture.

---

## Scene 7 · The rule, and the map (board ④ rule bar, board ⑦)

Everything above collapses into one inequality:

> **time per token ≥ bytes moved ÷ bandwidth**

So there are only two ways to go faster:

> **Move fewer bytes, or reuse each byte for more tokens.**

Every technique on your list attacks one piece of that:

| Lever | Chapter | Problem it answers |
|---|---|---|
| Fewer bytes per weight | **Ch 2** FP32 → FP16/BF16, **Ch 3** INT8/INT4 | each weight is too fat |
| Don't redo past work | **Ch 4** KV cache, **Ch 5** prompt caching | recomputing old tokens and shared prefixes |
| More tokens per read | **Ch 6** batching, **Ch 8** speculative decoding | one trip through the door serves only one token |
| What users feel | **Ch 7** latency vs throughput, streaming; **Ch 15** prefill/decode disaggregation | TTFT vs TPOT vs total tok/s; prefill stalling decode |
| Cheaper attention | **Ch 9** FlashAttention, **Ch 10** sparse attention + RoPE | attention grows with context |
| Bigger than one GPU | **Ch 11** sharding + MoE | 70B × 2 B = 140 GB > 80 GB |
| Fewer weights per token | **Ch 12** distillation + pruning | the model itself is too big |
| What the model knows | **Ch 13** RAG, **Ch 14** LoRA/QLoRA | knowledge, not speed |

Here's a teaser for batching. If 64 users each need their next token, one trip through the door can serve all 64, giving an intensity of about 64. That's *still* below 295, so each step still takes about 4.8 ms, but now it produces 64 tokens. That's why batching is nearly free for latency, until the per-user KV cache starts eating the door too (Ch 4, Ch 6).

---

## Honesty box

All speeds here are **ideal ceilings at batch 1**. Real servers land lower: kernels don't hit 100% of bandwidth, attention also reads the KV cache, and there's launch and scheduling overhead. The *shape* of the argument doesn't change.

---

## Exercises

1. Does Llama-3-70B in BF16 fit on one H100?
   <details><summary>Answer</summary>70B × 2 B = 140 GB, which is more than 80 GB. It doesn't fit, so you shard it (Ch 11) or quantize it (Ch 3).</details>
2. Quantize Llama-3-8B to INT4 (0.5 bytes per weight). What's the new ideal decode ceiling?
   <details><summary>Answer</summary>8.03 B × 0.5 B ≈ 4 GB, and 4 GB ÷ 3.35 TB/s ≈ 1.2 ms, so about 830 tok/s. That's 4× the ceiling, from the *same* chef. (Ideal: ignores dequantization and KV reads.)</details>
3. Decode 64 users in one batch. Is it memory-bound or compute-bound, and what's the total throughput?
   <details><summary>Answer</summary>Intensity ≈ 64, which is below 295, so it's still memory-bound. About 4.8 ms per step × 64 tokens gives roughly 13,000 tok/s total (ideal, ignoring KV-cache reads).</details>

---

## Interview one-liners (board ⑧)

- **Why is decode memory-bound?** About 1 FLOP per byte, versus the 295 an H100 needs.
- **Max tok/s for 8B on an H100?** 16 GB ÷ 3.35 TB/s ≈ 4.8 ms, so about 209 tok/s at batch 1.
- **Why is prefill fast per token?** The weights are read once and used 1,000×.
- **Does batching hurt latency?** Barely, as long as you're still memory-bound.
- **Does 70B fit on one H100?** No: 140 GB > 80 GB.
- **TTFT vs TPOT?** Prefill sets TTFT; decode sets TPOT.
- **Why split prefill and decode?** On shared GPUs a long prefill stalls everyone's decode, and the two phases want different setups.
- **What does that split cost?** The KV cache has to move from the prefill GPUs to the decode GPUs.

---

## Next · Chapter 2

The most obvious lever is to make each number smaller. FP32 → FP16 halves the bytes. So why did the industry pick **BF16**, a format with *less* precision than FP16?

> Hint: the problem was never precision.

Read on: [Chapter 2 · Why BF16 beat FP16](../02-why-bf16-beat-fp16/)

---

*Sources: NVIDIA H100 SXM datasheet (989 TFLOP/s dense BF16, 3.35 TB/s HBM3, 80 GB, 50 MB L2); Llama-3-8B config (8.03B params, 32 layers, 128,256-token vocab); DistServe (Zhong et al., OSDI 2024) for P/D disaggregation; framing after Faradawn Yang's "Roofline Analysis for GPU" lecture.*
