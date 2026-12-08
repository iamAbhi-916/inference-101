# Chapter 4 · The KV cache: why long chats eat memory

▶ **Watch the video:** [Give Me 15 Minutes, and the KV Cache Will Click Forever](https://youtu.be/4VN9v-0G8UI) (Inference 101 on YouTube)

![Chapter 4: the whole board from the video](board.png)

*The whole board from the video, one section per scene. Inference from first principles. Lever 2: don't redo past work. Every source cited here is also shown on screen in the video.*

---

## Scene 0 · A 16 GB model, 16 GB of notes

Llama 3.1 8B in BF16 is about **16 GB**. It supports up to **128K tokens** (131,072) of context.

At full context, one conversation's **KV cache** is **16 GiB** (about **17 GB**): bigger than the model itself, for one user.

Without that cache, writing 1,000 tokens would take **500,500** token passes instead of **1,000**: about **500×** more work.

---

## Scene 1 · The goal

Chapter 1: decode writes **one token per step**, and each step runs the whole model once. Chapter 3 ended with a puzzle: in a long chat, a 4-bit model gets slower and runs out of memory, though the weights never change. Something grows. This chapter is about what grows, and why it's worth it.

---

## Scene 2 · The puzzle: the loop redoes work

Every new token depends on every token before it. The naive loop feeds the **whole** text back in each step:

> token 1: 1 pass · token 2: 2 passes · … · token 1,000: 1,000 passes
>
> total = 1 + 2 + … + 1,000 = **500,500** token passes

But tokens 1…999 didn't change between steps.

> **Pause and ponder.** What exactly is being recomputed, and do we need to?

---

## Scene 3 · Attention in dev terms

In every layer, each token makes three vectors (128 numbers per head):

- **query (Q):** what this token is looking for
- **key (K):** a label: what this token contains
- **value (V):** the content it hands over if picked

Like a search: the new token's **query** is compared (a dot product) with every earlier token's **key**, the scores go through **softmax** (turn into weights that add up to 1), and the output is the weighted mix of their **values**.

Example: in "The cat sat on the mat because **it** was tired", the query of *it* scores highest against the key of *cat*.

---

## Scene 4 · Why caching is free

Attention in these models is **causal**: a token only looks backward. So when token 6 arrives, the keys and values of tokens 1–5 are **exactly the same** as before. Like git history: past commits never change.

So compute each token's K and V **once** and save them, in every layer. That's the **KV cache**. (Queries aren't saved: only the newest token's query is ever needed.)

---

## Scene 5 · One decode step with the cache

1. Run only the **new** token through the layers.
2. In each layer, compute its Q, K, V and **append** K and V to the cache.
3. Its query attends over **all cached keys**, mixing **all cached values**.
4. Out comes the next token.

1,000 tokens now cost **1,000** passes, not 500,500. **Prefill** (Ch 1) computes the cache for the whole prompt at once; **decode** appends one row per step.

It's memoization: **trade memory for compute.**

---

## Scene 6 · How big is it?

> KV bytes per token = 2 (K and V) × layers × KV heads × head size × bytes per number

Llama 3 8B (32 layers, 8 KV heads, 128 per head, BF16):

> 2 × 32 × 8 × 128 × 2 = **131,072 bytes = 128 KiB per token**

| Context | KV cache (one user) |
|---|---|
| 8K tokens | **1 GiB** |
| 32K | 4 GiB |
| 128K | **16 GiB** ≈ the whole BF16 model |

---

## Scene 7 · The cache decides how many users fit

H100: 80 GB. BF16 weights: 16 GB. Left for caches: about **64 GB**.

> 64 GB ÷ 1.07 GB (8K context) ≈ **59 users** · ÷ 17.2 GB (128K) ≈ **3 users**

(Ideal; real engines also reserve memory for activations.)

---

## Scene 8 · And how fast each token is

Decode reads **all the weights plus that user's whole KV cache** for every token (Ch 1's rule: time ≥ bytes ÷ bandwidth):

| Context | Bytes per token | Time | Ideal decode |
|---|---|---|---|
| 2K | 16.1 + 0.27 GB | 4.9 ms | ~205 tok/s |
| 32K | 16.1 + 4.3 GB | 6.1 ms | ~165 tok/s |
| 128K | 16.1 + 17.2 GB | **9.9 ms** | **~101 tok/s** |

At 128K, the cache doubles the bytes, so each token takes twice as long. That's Chapter 3's puzzle. With 4-bit weights (4.5 GB), the cache overtakes the weights already at about 32K.

---

## Scene 9 · Memory waste

Early engines reserved one **contiguous** chunk per request, sized for the **maximum** length, because they couldn't know the answer's length in advance. Most of it stayed empty. The vLLM paper (Kwon et al., SOSP 2023) measured existing systems: only **20.4%–38.2%** of KV cache memory held actual token data.

Like a restaurant that blocks a 50-seat table for every party, just in case.

---

## Scene 10 · PagedAttention

Borrow the operating system's trick, **virtual memory**:

- split each cache into small fixed **blocks** (vLLM's default is 16 tokens; paper §7.2)
- allocate a block only when it's needed
- a **block table** maps each request's logical blocks to physical blocks anywhere in GPU memory

Waste is at most part of the last block ("near-zero waste", in the paper's words), and vLLM got **2–4×** the throughput of FasterTransformer and Orca at the same latency. Blocks can also be **shared** between requests with the same prefix (Ch 5).

---

## Scene 11 · Shrink it 1: fewer KV heads

- **MHA** (multi-head attention): every query head has its own K and V. Llama 2 7B: 32 KV heads → **512 KiB per token**.
- **MQA** (multi-query, Shazeer 2019): all query heads share **one** K/V head.
- **GQA** (grouped-query, Ainslie et al. 2023): groups share. Llama 3 8B: 32 query heads, **8** KV heads → **128 KiB**, 4× smaller, with quality close to MHA.

---

## Scene 12 · Shrink it 2–4: fewer bytes, compress, fewer tokens

- **Fewer bytes:** FP8 KV cache (Ch 2/3): 128 → **64 KiB** per token.
- **Compress:** DeepSeek-V2's **multi-head latent attention (MLA)** stores one small latent vector per token and rebuilds K and V from it: **93.3%** smaller KV cache than DeepSeek 67B, up to **5.76×** generation throughput.
- **Fewer tokens:** Mistral 7B's **sliding window** keeps only the last **4,096** tokens per layer: **8×** less cache at 32K tokens, without hurting quality (per the paper). More in Ch 10.

---

## Scene 13 · The map

- Model design: GQA, MLA, sliding windows.
- Serving engine: paging (vLLM), FP8 KV.
- Reuse across requests → **Ch 5 prompt caching**.
- Many users at once → **Ch 6 batching**.
- Very long context → **Ch 10**.
- Moving the cache between GPUs → **Ch 15 prefill/decode disaggregation**.

---

## Patterns

1. **The past doesn't change → cache it** (memoization).
2. **Trade memory for compute.**
3. **KV bytes = 2 × layers × KV heads × head size × bytes × tokens.**
4. **The cache decides how many users fit and how fast long chats run.**
5. **Shrink it four ways:** fewer heads, fewer bytes, fewer tokens, less waste.

---

## Honesty box

- Token rates are ideal batch-1 ceilings on an H100 (3.35 TB/s), counting weights + KV reads only.
- 1 GiB = 1.074 GB; the table mixes them where the source does (KV sizes in GiB, bandwidth in GB/s).
- User counts ignore activation memory and engine overhead.
- The 500,500 count is token passes through the model, not exact FLOPs (attention over n tokens also grows with n).

---

## Exercises

1. KV cache per token for a model with 80 layers, 8 KV heads, head size 128, in BF16?
   <details><summary>Answer</summary>2 × 80 × 8 × 128 × 2 = 327,680 bytes = 320 KiB. (That's Llama 3 70B.)</details>
2. Same model, 32K-token chat: how big is the cache?
   <details><summary>Answer</summary>320 KiB × 32,768 = 10 GiB per user.</details>
3. Why don't we cache the queries?
   <details><summary>Answer</summary>Only the newest token's query is used; past queries are never needed again.</details>

---

## Interview one-liners

- **What is the KV cache?** Saved keys and values of past tokens, per layer, so decode only computes the new token.
- **Why can you cache K and V?** Causal attention: past tokens never see the future, so their K and V never change.
- **KV size formula?** 2 × layers × KV heads × head dim × bytes × tokens.
- **Why do long contexts slow decode?** Each token reads the weights plus the whole cache.
- **MHA vs MQA vs GQA?** KV heads = query heads / 1 / a few groups.
- **What does PagedAttention fix?** Over-reservation and fragmentation: allocate small blocks on demand.

---

## Next · Chapter 5

Every request to your chatbot starts with the same 2,000-token system prompt, and every request computes its KV cache from scratch. Keep that prefix's cache and reuse it: **prompt (prefix) caching**. Anthropic bills cached prompt reads at **0.1×** the normal input price (less on some newer models).

---

*Sources: Meta, "The Llama 3 Herd of Models" (2024), Table 3 (Llama 3 8B: 32 layers, model dimension 4,096, 32 attention heads, 8 KV heads); Meta Llama 3.1 model card (128K context); Llama 2 7B `config.json`; Vaswani et al., "Attention Is All You Need" (2017); Kwon et al., "Efficient Memory Management for Large Language Model Serving with PagedAttention" (SOSP 2023), Fig. 2, abstract and §7.2; Shazeer, "Fast Transformer Decoding: One Write-Head is All You Need" (2019); Ainslie et al., "GQA" (EMNLP 2023); DeepSeek-AI, "DeepSeek-V2" (2024); Jiang et al., "Mistral 7B" (2023), Table 1; vLLM docs (FP8 KV cache); Anthropic prompt caching docs; NVIDIA H100 product page (3.35 TB/s).*
