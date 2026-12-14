# Chapter 5 · Prompt caching: don't reread what you've already read

▶ **Watch the video:** [Give Me 14 Minutes, and Prompt Caching Will Click Forever](https://youtu.be/DrOxlniy1eg) (Inference 101 on YouTube)

![Chapter 5: the whole board from the video](board.png)

*The whole board from the video, one section per scene. Inference from first principles. Lever 2: don't redo past work, part 2. Every source cited here is also shown on screen in the video.*

---

## Scene 0 · The same book, five times faster

Anthropic sent Claude a **100,000-token** book and asked a question. Time to the first word: **11.5 s**. With the book cached: **2.4 s** (−79%), and **90%** cheaper. Same model, same book, same question. The model just didn't reread the book.

---

## Scene 1 · How a model reads a prompt

- A **token** is a chunk of text, about ¾ of a word.
- **Prefill:** the whole prompt goes through the model at once. For every token, in every layer, the model saves a **key** and a **value** (two lists of numbers). Those saved notes are the **KV cache**.
- **Decode:** the answer is written one token at a time; each new token reads the saved notes instead of redoing past work.
- **Time to first token (TTFT):** how long you wait before the first word appears. For a long prompt, that wait is mostly prefill.

---

## Scene 2 · The puzzle

A chatbot starts every request with the same **2,000-token** system prompt (rules, tone, tools). Every request runs prefill on those same 2,000 tokens and builds the same KV cache from scratch, then throws it away.

> **Pause and ponder.** What could we skip?

---

## Scene 3 · Why reuse is safe

Attention only looks **backward**: a token's key and value depend only on **that token and the tokens before it**.

So two requests that start with the same 2,000 tokens compute **identical** keys and values for those tokens. Compute them once, keep them, and reuse them. That's **prefix caching** (engines) or **prompt caching** (APIs).

---

## Scene 4 · Why it must be an exact prefix

Change one early token (a timestamp, a user name) and every key and value **after** it changes too: from layer 2 on, each token's K and V mix in the tokens before it. So a cache match runs from the first token and **stops at the first difference**.

> **Rule:** static content first, dynamic content last. Never reorder or edit the beginning.

---

## Scene 5 · How an engine finds a match: hashed blocks

vLLM splits each request's KV cache into blocks of 16 tokens. A block is **uniquely identified by its own tokens plus all the tokens before it**, so its id is a hash of (parent block's hash, this block's tokens): a chain.

A new request hashes its blocks in order, looks each one up in a table, reuses every hit, and stops at the first miss. Only the rest goes through prefill.

---

## Scene 6 · Conversations form a tree

Many requests share a trunk (the system prompt) and branch into different users and turns. SGLang's **RadixAttention** keeps all KV caches in a **radix tree** as an LRU cache. When memory fills up it **evicts the least recently used leaf first**, and never evicts nodes a running request is using (reference counts). SGLang reports up to **6.4×** higher throughput.

---

## Scene 7 · It saves memory too

Llama 3 8B saves 2 × 32 layers × 8 KV heads × 128 numbers × 2 bytes = **128 KB per token** (Meta's Llama 3 paper, Table 3).

> 2,000-token system prompt → about **0.26 GB** of KV cache
>
> 100 users, each with a private copy → about **26 GB** · one shared copy → **0.26 GB**

---

## Scene 8 · Where it pays off

- Multi-turn chat: turn *n*'s prefix is the whole conversation so far; only the new message needs prefill.
- Agents: tool definitions + a growing history.
- Long documents and few-shot examples reused across questions.
- Several answers sampled for one prompt.

---

## Scene 9 · Prompt caching in APIs

- **Anthropic** (explicit, `cache_control`): cache writes cost **1.25×** the base input price (5-minute TTL; 2× for 1 hour), cache reads **0.1×**. The cache lives 5 minutes and is refreshed for free each time it's used. It covers tools → system → messages, in that order.
- **OpenAI** (automatic): prompts longer than **1,024** tokens; the longest previously computed prefix, in 128-token steps. Launched at a **50%** discount (GPT-4o: $2.50 → $1.25 per million input tokens).
- Break-even (Anthropic): 1 write + 1 read = 1.25 + 0.1 = **1.35×** vs **2×** without caching → cheaper from the second request.

---

## Scene 10 · What breaks it

1. Dynamic content at the top (a timestamp, a request id).
2. Editing or reordering the beginning (tools, system prompt).
3. Waiting longer than the TTL, or eviction under memory pressure.
4. Landing on a different GPU.

---

## Scene 11 · Cache-aware routing

Each GPU (or replica) has its own cache. A round-robin load balancer scatters requests with the same prefix across GPUs, so each GPU rarely sees a repeat. Fix: route by a hash of the first tokens so the same prefix lands on the same GPU. OpenAI's docs say its routing depends on "a hash of the initial tokens".

---

## Scene 12 · The map

- Engines: vLLM automatic prefix caching (hashed blocks), SGLang RadixAttention (radix tree).
- APIs: Anthropic (explicit breakpoints), OpenAI (automatic).
- Clusters: cache-aware routing.
- Next: **Ch 6 batching**.

---

## Honesty box

- The Anthropic latency and cost numbers are Anthropic's own measurements from the launch article (August 2024); your results depend on prompt length and hit rate.
- Pricing multipliers change by model; check the provider's current pricing page.
- 0.26 GB uses 1 GB = 10⁹ bytes and a 16-bit cache; the 100-user comparison ignores everything else in GPU memory.
- The batching numbers at the end are ideal batch ceilings on an H100 (weights only).

---

## Exercises

1. Your prompt is `[timestamp][5K system prompt][user message]`. What's the cache hit, and how do you fix it?
   <details><summary>Answer</summary>Nothing after the timestamp matches, so ~0. Move the timestamp after the system prompt (or drop it): static first, dynamic last.</details>
2. 10,000-token system prompt, 1,000 requests within 5 minutes, $3 per million input tokens. Cost of the system prompt with and without Anthropic-style caching (write 1.25×, read 0.1×)?
   <details><summary>Answer</summary>Without: 10M tokens → $30. With: 12,500 + 999 × 1,000 ≈ 1.01M token-equivalents → about $3. About 10× cheaper.</details>
3. Why can't you reuse the KV cache of a paragraph that appears in the middle of two different prompts?
   <details><summary>Answer</summary>Its keys and values depend on everything before it (and its position), which differs between the prompts.</details>

---

## Interview one-liners

- **What is prefix/prompt caching?** Reusing the KV cache of a shared prompt prefix across requests, so prefill only runs on the new part.
- **Why is it safe?** Causal attention: a token's K and V depend only on it and the tokens before it.
- **Why only a prefix?** One changed token changes every K and V after it.
- **How do engines find matches?** Chained block hashes (vLLM) or a radix tree (SGLang), with LRU eviction and reference counts.
- **How do you get hits in a cluster?** Cache-aware routing: same prefix → same GPU.
- **How do you design prompts for it?** Static first, dynamic last; keep tools and system prompt byte-identical.

---

## Next · Chapter 6

Writing one token for one user, an H100 reads all **16 GB** of Llama 3 8B's weights through its **3.35 TB/s** memory gate: about **4.8 ms**, ~209 tokens per second. Batch 64 users into each step and every weight read serves 64 tokens: about **13,000 tokens per second** in total (ideal). That's **batching**.

---

*Sources: Anthropic, "Prompt caching with Claude" (claude.com/resources/articles/prompt-caching), latency and cost table; Anthropic prompt caching docs (pricing multipliers, 5-minute lifetime, tools → system → messages); OpenAI, "Prompt Caching in the API" (Oct 2024: 50% discount, prompts longer than 1,024 tokens, longest prefix in 128-token increments); OpenAI prompt caching guide (KV tensors, routing by a hash of the initial tokens); vLLM docs, Automatic Prefix Caching design (block hash = parent hash + block tokens; LRU eviction; reference counts); Zheng et al., "SGLang: Efficient Execution of Structured Language Model Programs" (2023; RadixAttention, LRU leaf eviction, up to 6.4× throughput); Meta, "The Llama 3 Herd of Models" (2024), Table 3; NVIDIA H100 product page (3.35 TB/s).*
