# Chapter 6 · Batching: more tokens out of every read

▶ **Watch the video:** [Give Me 13 Minutes, and Batching Will Click Forever](https://youtu.be/Yu74llseang) (Inference 101 on YouTube)

![Chapter 6: the whole board from the video](board.png)

*The whole board from the video, one section per scene. Inference from first principles. Lever 3: get more tokens out of every read, part 1. Every source cited here is also shown on screen in the video.*

---

## Scene 0 · Same model, same GPU, 23× the tokens

Anyscale served **OPT-13B** on one **A100 40GB**, 1,000 requests with 512-token prompts, answers up to 1,536 tokens long:

| How requests were grouped | Throughput |
|---|---|
| Static batching (Hugging Face Pipelines) | **81** tokens/s |
| Continuous batching (Ray Serve) | **650** tokens/s (**8×**) |
| Continuous batching + memory tricks (vLLM) | **1,898** tokens/s (**23×**) |

Same model, same GPU, same requests. The big change: how requests are grouped. That's batching.

---

## Scene 1 · Recap: how a model writes

- A **token** is a word or a piece of a word.
- **Decode:** the answer is written one token at a time.
- For **every** new token, the GPU reads **every weight** from memory: Llama 3 8B in 16-bit = **16 GB** per token.
- It also reads the **KV cache**: the saved keys and values of earlier tokens (Chapter 4).
- **Throughput:** tokens per second, all users combined. **Latency:** how long one user waits for their tokens.

---

## Scene 2 · The puzzle

One H100, one user, Llama 3 8B.

- H100 SXM memory bandwidth: **3.35 TB/s** (NVIDIA spec sheet).
- 16 GB ÷ 3.35 TB/s ≈ **4.8 ms** per token ≈ **209 tokens/s**.
- Math per token ≈ 2 × 8B = **16 GFLOP** (a FLOP = one multiply or add). At 989 TFLOPS that's **0.016 ms**: the math units sit idle ~99.7% of the read.

64 users arrive. Taking turns, user 64 waits 64 reads per token. How do we serve all 64 without making anyone wait?

---

## Scene 3 · Batching: one read, many tokens

The weights are the same for every user. Read each weight **once**, multiply it by 64 users' numbers in the same step.

- Dev analogy: one `INSERT` with 64 rows instead of 64 round trips. The round trip is the expensive part.
- The read still takes ~4.8 ms, but now makes 64 tokens: 64 × 209 ≈ **13,000 tokens/s** (ideal ceiling, weights only).
- 📌 **Batching shares the weight read.**

---

## Scene 4 · Wall 1: compute

- H100 SXM: **1,979 TFLOPS** FP16/BF16 Tensor Core *with sparsity* → **~989 TFLOPS** dense.
- Ratio: 989 TFLOPS ÷ 3.35 TB/s ≈ **295 FLOPs per byte**. Each weight byte feeds ~1 FLOP per user (2 FLOPs per 2-byte weight), so the math catches up with the read at **~300 users**.
- Below that, decode is **memory-bound** and batching is almost free. Above it, it's **compute-bound**: more users → slower steps, flat throughput.

---

## Scene 5 · Wall 2: memory (usually first)

The weights are shared; the **KV cache is per user**.

- Llama 3 8B (Llama 3 paper, Table 3): 32 layers × 8 KV heads × 128 dims × 2 (K and V) × 2 bytes ≈ **128 KB per token**.
- H100: 80 GB − 16 GB weights = **64 GB** for KV caches.
- 2,000-token chats: ~0.26 GB per user → **~240 users** fit. 8,000-token chats: ~1.07 GB → **~60 users**.
- Each user's cache is read every step too. 64 users × 2,000 tokens ≈ **16.8 GB** of KV on top of 16 GB of weights → step ≈ **9.8 ms** → ≈ **6,500 tokens/s**, half the ideal.
- 📌 **Batching shares the weights, not the KV cache.** That's why vLLM's PagedAttention stores KV in small blocks with almost no waste.

---

## Scene 6 · Static batching waits for the slowest

Group requests, run them together, return when **all** are done (like `Promise.all`).

- Answers differ in length; finished requests leave empty slots until the longest one ends.
  Anyscale: *"the GPU will be underutilized until the last sequence in the batch finishes generation."*
- New requests can't join. Orca (OSDI '22): *"requests that have finished earlier than other requests in a batch cannot return to the client, while newly arrived requests have to wait until the current batch completely finishes."*
- That's the **81 tokens/s** row.

---

## Scene 7 · Continuous batching

Schedule every **step** (iteration), not every request. Orca calls it **iteration-level scheduling**.

- After each step, finished requests leave and waiting ones take their seats. Dev analogy: a worker pool.
- Orca: **36.9×** throughput vs NVIDIA FasterTransformer at the same latency (GPT-3 175B).
- Anyscale: **8×** over static batching; **23×** with vLLM's memory optimizations.
- Every modern engine does it: vLLM, SGLang, TensorRT-LLM, TGI.

---

## Scene 8 · Chunked prefill

New users bring prompts. Prefill of a **10,000-token** prompt ≈ 10,000 × 16 GFLOP = **160 TFLOP** ≈ **160 ms** at 989 TFLOPS (ideal). In the same step as everyone's decode, every stream freezes.

- **Chunked prefill:** split the prompt into chunks (e.g. 512 tokens ≈ 8 ms of math) and run one chunk per step alongside the decodes.
- Sarathi-Serve (OSDI '24): *"chunked-prefills which splits a prefill request into near equal sized chunks and creates stall-free schedules that adds new requests in a batch without pausing ongoing decodes."*
- vLLM V1: chunked prefill is **on by default**; the scheduler **prioritizes decode requests**; a smaller `max_num_batched_tokens` gives better inter-token latency.
- Each step gets a bit slower; nobody freezes.

---

## Scene 9 · The map

| Problem | Fix |
|---|---|
| One read → one token | Batching: one read → many tokens |
| Math wall (~300 users on H100) | Stay memory-bound; more GPUs |
| KV memory wall (often first) | PagedAttention, shorter contexts, quantized KV |
| Batch waits for the slowest | Continuous batching |
| Long prompt freezes streams | Chunked prefill |

---

## Honesty box

- All throughput numbers here are **ideal** (memory-bound model, peak bandwidth, peak FLOPS). Real engines reach maybe 60–80% of bandwidth, and attention math grows with context.
- "~300 users" is where weight-read time equals math time for the dense FLOP peak; real kernels hit it earlier.
- Anyscale's numbers are one benchmark (OPT-13B, A100 40GB, mid-2023). Engines have improved since; the ratios are the lesson.
- Sarathi-Serve has Microsoft Research authors; it's cited here only as the published source of the technique. Views are my own.

---

## Exercises

1. 32 users, 4,000-token chats, Llama 3 8B on H100. KV bytes read per step? Step time? Total tokens/s?
2. How many 8K-token users fit if the KV cache is stored in 8-bit instead of 16-bit?
3. A 20,000-token prompt arrives. With 512-token chunks, how many steps until its first token?

---

## Interview one-liners

- **NVIDIA:** batch of 64 barely slower than 1? → decode is memory-bound; the batch shares one weight read; the extra math is tiny.
- **Google:** bigger batches stop helping? → compute wall (~300 users on H100) and KV memory wall (capacity + reads); memory usually first.
- **Anthropic:** batch starts full, GPU idle, users queue? → static batching waits for the longest answer; use continuous (iteration-level) batching.
- **Meta:** one long prompt freezes everyone's stream? → its prefill (~160 ms for 10K tokens) runs in one step; use chunked prefill.

---

## Next · Chapter 7

Same H100, 2,000-token chats. 8 users: ~5.4 ms per step, **185 tokens/s per user**, ~1,500 total. 128 users: ~14.8 ms per step, **68 tokens/s per user**, ~8,600 total. Why do providers pick the second? ~6× the tokens per GPU-hour → ~6× cheaper per token. Where the line is (time to first token, time per output token, targets) is Chapter 7: latency vs throughput.

---

## Sources

- Anyscale, "How continuous batching enables 23x throughput in LLM inference while reducing p50 latency" (Daniel et al., 2023): https://www.anyscale.com/blog/continuous-batching-llm-inference
- Yu et al., "Orca: A Distributed Serving System for Transformer-Based Generative Models", OSDI '22: https://www.usenix.org/conference/osdi22/presentation/yu
- Agrawal et al., "Taming Throughput-Latency Tradeoff in LLM Inference with Sarathi-Serve", OSDI '24: https://arxiv.org/abs/2403.02310
- vLLM docs, Optimization and tuning (chunked prefill): https://docs.vllm.ai/en/latest/configuration/optimization/
- NVIDIA H100 spec sheet: https://www.nvidia.com/en-us/data-center/h100/
- Meta, "The Llama 3 Herd of Models", Table 3: https://arxiv.org/abs/2407.21783
