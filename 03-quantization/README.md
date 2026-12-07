# Chapter 3 · Quantization: how 16 values per weight can be enough

▶ **Watch the video:** [Give Me 21 Minutes, and Quantization Will Finally Click Forever](https://youtu.be/5U3BWiKSsa8) (Inference 101 on YouTube)

![Chapter 3: the whole board from the video](board.png)

*The whole board from the video, one section per scene. Inference from first principles. Fewer bytes, part 2 of 2: part 1 ([Chapter 2](../02-why-bf16-beat-fp16/)) changed the **type** of each number; this chapter **compresses** it. Every source cited here is also shown on screen in the video.*

---

## Scene 0 · A model in a third of the space

llama.cpp's own benchmark of Llama-3.1-8B, same machine, same model:

| Format | Bits per weight | Size | Writing speed (text generation) | Reading speed (prompt processing) |
|---|---|---|---|---|
| F16 | 16.0 | 14.96 GiB | 29 tok/s | 923 tok/s |
| Q8_0 | 8.5 | 7.95 GiB | 51 tok/s | 865 tok/s |
| Q4_K_M | 4.89 | 4.58 GiB | **72 tok/s** | 822 tok/s |

A third of the size, about **2.5×** faster at writing. And in a Q4 model, each weight is one of only **16** values.

---

## Scene 1 · The goal: where the speed limit comes from

No earlier chapter needed. A GPU keeps the model's weights (its ~8 billion learned numbers for Llama-3-8B) in its main memory, **HBM** (80 GB on an H100). The math happens on the chip, next to a tiny, fast memory called **SRAM** (like a CPU cache). Between HBM and the chip is a **gate**, and to write even one token every weight must pass through it. NVIDIA's H100 SXM spec sheet gives the gate's speed: **3.35 TB/s** GPU memory bandwidth.

> **time per token ≥ bytes moved ÷ 3.35 TB/s.** Fewer bytes per weight → more tokens per second.

Today's models store each weight in **BF16**: 16 bits = 2 bytes. 8 B × 2 bytes = 16 GB; 16 GB ÷ 3.35 TB/s ≈ 4.8 ms → about **209 tok/s**. Changing the type (fewer bits) was part 1 (Chapter 2). This is part 2: **compression**.

---

## Scene 1b · How many whole numbers fit in a few bits?

Quantization stores each weight as a small **integer** (a whole number) plus a little shared information to turn it back into a decimal.

Count the patterns: 1 bit → 2, 2 bits → 4, and every extra bit doubles them, so 4 bits → 2⁴ = **16** and 8 bits → 2⁸ = **256**. Split them: half for negatives, half for zero and the positives. Zero takes one of the positive slots, so the top is always one less than the bottom:

| | Patterns | Range | Bytes per weight | Llama-3-8B | Ideal decode (H100, batch 1) |
|---|---|---|---|---|---|
| BF16 | — | — | 2 | 16 GB | ~209 tok/s (4.8 ms) |
| INT8 | 256 | −128 … 127 | 1 | 8 GB | ~417 tok/s (2.4 ms) |
| INT4 | 16 | −8 … 7 | ½ (two per byte) | 4 GB | ~830 tok/s (1.2 ms) |

Same gate, a quarter of the bytes, four times the ceiling.

---

## Scene 2 · The puzzle

Weights are small decimals: 0.12, −0.50, 0.03. INT4 holds whole numbers from −8 to 7. Cast directly and 0.12 → 0, −0.50 → 0 (or −1), 0.03 → 0. Almost every weight becomes zero, and the model is dead.

> **Pause and ponder.** How do you squeeze billions of decimals into 16 whole numbers and keep the model working?

---

## Scene 3 · The intuition: an integer plus a unit

You already do this when you store money as **integer paise** (or cents): ₹12.34 is stored as `1234`, and everyone agrees the unit is 0.01. The integer is small and exact; the unit turns it back into a decimal.

Quantization does the same, except **you choose the unit** (the **scale**) so the integers fit:

> **real value ≈ integer × scale**

---

## Scene 4 · Absmax quantization, by hand

Take four weights: **0.12, −0.50, 0.03, 0.81**.

**The picture:** INT8 is a ruler with ticks from −127 to 127. Stretch it until its last tick lands on the biggest weight (0.81); the gap between two ticks is the **scale**. Every weight snaps to its nearest tick, and you store only the tick numbers plus the one scale. To read a weight back, multiply its tick by the scale. INT4 is the same ruler with only 15 ticks, so every gap is about 18× wider. The arithmetic behind the picture:

**INT8** (use −127…127):

1. Scale = biggest magnitude ÷ 127 = 0.81 ÷ 127 = **0.00638**
2. Divide and round: 18.8 → **19**, −78.4 → **−78**, 4.7 → **5**, 127 → **127**
3. Store four 1-byte integers plus one scale.
4. Read back (dequantize): 19 × 0.00638 = **0.1212**, −0.4975, 0.0319, 0.81

Every error is below half a step (0.0032).

**INT4** (use −7…7; −8 stays unused so zero sits in the middle):

1. Scale = 0.81 ÷ 7 = **0.1157**
2. Divide and round: 1.04 → **1**, −4.32 → **−4**, 0.26 → **0**, 7 → **7**
3. Read back: 0.1157, **−0.463**, **0**, 0.81

Coarser: −0.50 is 7% off, and 0.03 vanished. This method is called **absmax** (symmetric) quantization with **round-to-nearest (RTN)**.

---

## Scene 5 · What breaks: one outlier

Now one weight is huge: **0.12, −0.50, 0.03, 8.0**.

> scale = 8.0 ÷ 7 = 1.143 → 0.12 → **0**, −0.50 → **0**, 0.03 → **0**, 8.0 → 7

One giant stretched the ruler, and everyone else rounded to zero. Like measuring ants with a ruler marked only in metres because one giraffe is in the group.

LLMs really have giants. LLM.int8() (Dettmers et al., 2022) found **systematic outlier features** that appear in all transformer layers from about **6.7B** parameters; regular 8-bit methods fail at that scale. (A **feature** is one slot in the list of numbers that flows between layers.) Only about **0.1%** of feature dimensions are outliers, but a shared scale has to fit them, and that crushes everyone else.

---

## Scene 6 · Fix 1: smaller groups

Share a scale among fewer weights, so a giant only hurts its own group:

- **per-tensor:** one scale for the whole matrix (millions of weights)
- **per-channel:** one scale per row
- **per-group:** one scale per 32, 64, or 128 weights

**Perplexity** measures how surprised a model is by the real next word. Think of your phone's keyboard suggesting the next word after "the cat sat on the ___": a good model stacks its bets on a few words (*mat*, *floor*, *sofa*), so it is choosing between a handful; a broken model spreads its bets thin over thousands of words, so it is basically guessing. Averaged over a long text, perplexity is roughly how many words the model is torn between at each step. Lower is better. Llama-3-8B in 16 bits scores **6.1** on WikiText2 (Huang et al., 2024, Table 1):

| Round-to-nearest | One scale per row | Groups of 128 |
|---|---|---|
| 8-bit | 6.2 | — |
| 4-bit | 8.7 | 8.5 |
| 3-bit | **2,200** (broken) | **27.9** |

The fewer the bits, the more the group size matters.

---

## Scene 7 · The cost: metadata isn't free

Each group carries its own scale, usually a 16-bit number: a label on the box. Spread that label over the 32 weights in the group and each weight pays an extra half bit. So "4-bit" with groups of 32 really costs **4.5 bits** per weight.

> bits per weight = 4 + 16 ÷ group size

- groups of 32: 4 + 0.5 = **4.5** bits. That's llama.cpp's **Q4_0** exactly (and Q8_0 = 8.5).
- groups of 128: 4 + 0.125 = **4.125** bits (GPTQ and AWQ defaults).

Llama-3-8B at 4.5 bits: 8.03 B × 4.5 ÷ 8 = **4.5 GB** → 1.35 ms → **~740 tok/s**, not 830. Smaller groups buy quality with bytes.

---

## Scene 8 · Still goes wrong: lopsided groups

If a group is **0.20, 0.35, 0.62, 0.90** (all positive), absmax wastes every negative level. **Asymmetric** quantization stores the group's **minimum** too (a "zero point") and spreads all 16 levels from min to max:

> scale = (0.90 − 0.20) ÷ 15 = 0.0467 → levels 0, 3, 9, 15

Worst error falls from 0.057 to 0.010. llama.cpp's **Q4_1** stores a scale and a minimum per 32 weights (5 bits per weight).

---

## Scene 9 · Why 16 levels are enough

1. **Weights are bell-shaped around zero.** Most are tiny and only a few are big, so the levels land where most weights are. QLoRA (Dettmers et al., 2023) builds a whole 4-bit format, **NF4**, on this shape: its 16 levels are quantiles of a normal curve, denser near zero (−1, −0.696, −0.525, −0.395, −0.284, −0.185, −0.091, 0, 0.080, 0.161, 0.246, 0.338, 0.441, 0.563, 0.723, 1).
2. **Errors cancel.** Each output is a sum of thousands of weight × input products (4,096 in many Llama-3-8B layers). Rounding errors point up and down at random, like rounding every item on a shopping bill to the nearest dollar: 3.49 → 3, 1.75 → 2, 4.20 → 4, 2.60 → 3, 0.99 → 1. Each item is off, but the total (13.03 → 13) is off by only 0.03.
3. **Blur, not crash.** A weight that's a little off blurs the output; a number that falls off the end of a format breaks it. Quantization is controlled blur, and the scale keeps the range.

---

## Scene 9b · When quantization happens

- **Pre-training:** the model learns its weights from scratch on trillions of tokens, in 16-bit formats like BF16. No 4-bit here.
- **Post-training quantization (PTQ),** the most common case: take the finished weights, pick a scale per group, round, done. Plain rounding needs no data; smarter methods (GPTQ, AWQ) use a small **calibration set**, a few hundred snippets of real text.
- **Quantization-aware training (QAT):** round the weights on the fly while the model trains, so it learns to live with the rounding. Costs extra training, holds up better at very low bits. OpenAI's gpt-oss model card says the models were **post-trained with MXFP4 quantization** of the MoE weights.
- **Fine-tuning with QLoRA:** keep the big base model frozen in 4 bits and train small extra layers (**adapters**) in 16 bits on top. That's how people fine-tune big models on one GPU.
- **Inference:** the quantized model reads every weight for every token. That's where the speed comes from.

One rule across all of it: **every time you change the format, measure the quality again.**

---

## Scene 10 · Smarter rounding

Round-to-nearest treats each weight alone. Two famous fixes:

- **GPTQ** (Frantar et al., 2022). Think of splitting a restaurant bill of $3.40 + $3.30 + $3.30: if you round your share down to $3, the next person carries the 0.40 and pays $4, the last pays $3, and the total still comes to $10. GPTQ does that with weights: round one column, measure the error it caused in the layer's output, and nudge the not-yet-rounded columns to cancel it, using a small calibration set (~128 snippets). It quantized 175B-parameter models in about **4 GPU hours**.
- **AWQ** (Lin et al., 2023, MLSys 2024): weights aren't equally important. Protecting about **1%** of salient weights greatly reduces error, and you find them from the **activations** (the numbers flowing into the layer), not the weights: a weight multiplied by big inputs matters more. AWQ scales those channels **up** before rounding (finer steps) and scales their inputs **down** by the same amount, so the math doesn't change: (2w)·(x/2) = w·x.

Llama-3-8B, WikiText2 perplexity, groups of 128:

| | 4-bit | 3-bit | 2-bit |
|---|---|---|---|
| RTN | 8.5 | 27.9 | 1,900 |
| GPTQ | **6.5** | 8.2 | 210 |
| AWQ | **6.6** | 8.2 | 1.7 million |

FP16 is 6.1. Four bits is the sweet spot; below three, it breaks.

---

## Scene 11 · Where the speed comes from

A model works in two phases:

- **Prefill** reads your whole prompt at once. Each weight that passes the gate is used for hundreds of tokens, so the chip's math is the bottleneck: **compute-bound**.
- **Decode** writes the answer one token at a time. Every token pulls every weight through the gate again and does a little math with it: **memory-bound**.

Most 4-bit setups are **weight-only** (e.g. W4A16): weights are stored in 4 bits, but the math still runs in BF16. The **kernel** (the GPU function that does the multiply) reads one byte, splits it into two 4-bit numbers, multiplies each by its group's scale, and gets two BF16 weights right inside the chip (**dequantize on the fly**). For example 1011 → −5 and 0110 → 6, × 0.012 → −0.060 and 0.072.

- Decode → fewer bytes = faster: 29 → 72 tok/s in llama.cpp's table.
- Prefill → no faster, even slightly slower from the unpacking: 923 → 822 tok/s.
- Writing got 2.5× faster, not the 3.3× byte ratio, because unpacking isn't free.

---

## Scene 11b · W8A8 and the accumulator

To speed up prefill too, quantize the **activations** as well: **W8A8**, 8-bit weights and 8-bit activations (INT8 or FP8). An H100 runs 8-bit math at about **1,979** trillion dense operations per second, twice its BF16 rate (989).

The catch is the **adding**. Each output of a matrix multiply is a dot product: multiply pairs and keep a running total, the **accumulator**.

- Biggest INT8 product: 127 × 127 = 16,129 (about 16,000).
- 4,096 of them: up to about **66 million**.
- A 16-bit integer tops out at 32,767: it would overflow on the **third** product (48,387).
- So the hardware multiplies in INT8 but keeps the running total in **32-bit** integers (past 2 billion). At the very end, one multiply by the two scales turns the total back into a decimal.

Activations are where the giants live, so **SmoothQuant** moves that difficulty from the activations into the weights before quantizing. On Llama-3-8B, W8A8 scores **6.3** (16-bit: 6.1); W4A4 collapses (about 4,300).

---

## Scene 12 · Formats in the wild

| Format | What it is | Bits/weight | Where |
|---|---|---|---|
| Q8_0 | INT8, groups of 32, FP16 scale | 8.5 | llama.cpp |
| Q4_K_M | 4-bit k-quant mix (some tensors 6-bit) | 4.89 | llama.cpp, Ollama |
| GPTQ / AWQ | INT4, groups of 128, calibrated | ~4.1 | vLLM, TensorRT-LLM |
| FP8 | 8-bit float + per-tensor scale | 8 | H100 serving |
| MXFP4 | 32 FP4 values + one shared 8-bit power-of-two scale | 4.25 | gpt-oss MoE weights |

MXFP4 is an open industry standard (OCP MX): a group of 32 sharing one power-of-two scale. gpt-oss uses it for most of its weights, which lets **gpt-oss-120b** fit on a single 80 GB GPU. Notice the pattern in all of them: **a small group of weights sharing one scale.**

---

## Scene 13 · The map

- **Weights** → INT4 / INT8 / FP8 (this chapter)
- **KV cache** → FP8 / INT8 (Chapter 4)
- **Activations** → FP8 W8A8 when compute-bound (batching, Chapter 6)
- **Running totals** stay in 32 bits (the accumulator), and fragile steps like softmax stay in higher precision

The pattern: shrink what's big and mostly read; keep the small, sensitive math wide.

---

## Patterns

1. **Integer + scale.** Store small integers; share the unit.
2. **One giant ruins a shared ruler.** Shrink the group.
3. **Metadata isn't free:** bits per weight = bits + scale bits ÷ group size.
4. **Weight-only speeds up memory-bound decode, not compute-bound prefill.**
5. **4 bits is the sweet spot;** smarter rounding beats plain rounding.

---

## Honesty box

- Token rates marked "ideal" are batch-1 ceilings (H100, 3.35 TB/s, weight reads only).
- llama.cpp's table doesn't name its hardware; use it for ratios, not absolute speeds.
- Perplexity numbers are from one study (Huang et al., 2024, WikiText2, 2,048-token context). Other tasks and models move differently.
- Group sizes and bit counts above ignore small extras (some formats also store minimums or super-block scales).

---

## Exercises

1. Quantize 0.40, −0.10, 0.27, −0.70 to INT4 with absmax.
   <details><summary>Answer</summary>Scale = 0.70 ÷ 7 = 0.1. Integers 4, −1, 3 (2.7 rounds up), −7. Read back 0.4, −0.1, 0.3, −0.7. Worst error 0.03.</details>
2. Llama-3-70B at BF16 and at INT4 with groups of 128: how big, and does it fit one 80 GB GPU?
   <details><summary>Answer</summary>70 B × 2 B = 140 GB (no). 70 B × 4.125 ÷ 8 ≈ 36 GB (yes, with room left for the KV cache).</details>
3. Why can INT4 weight-only make prefill slower?
   <details><summary>Answer</summary>Prefill is compute-bound. The math still runs in BF16, and now the kernel also has to unpack every weight.</details>

---

## Interview one-liners

- **Quantization formula?** q = round(w ÷ scale), scale = max|w| ÷ qmax; read back q × scale.
- **Why groups?** One outlier stretches a shared scale and zeroes its neighbours.
- **Bits per weight for INT4, group 32, FP16 scale?** 4 + 16/32 = 4.5.
- **Symmetric vs asymmetric?** Asymmetric adds a zero point (minimum) for lopsided ranges.
- **GPTQ vs AWQ?** GPTQ compensates rounding error column by column; AWQ protects salient channels found from activations.
- **Why does weight-only INT4 speed up decode but not prefill?** Decode is memory-bound; prefill is compute-bound and still multiplies in BF16.
- **Why does an INT8 matmul accumulate in INT32?** 127 × 127 × 4,096 ≈ 66 million; INT16 (max 32,767) overflows on the third product.

---

## Next · Chapter 4

Even with 4-bit weights, a long chat gets slower and eventually runs out of memory. The weights didn't grow. **What did?** The **KV cache**: to write each new word, the model looks back at every earlier token, so it keeps saved notes (keys and values) for every token in every layer. For Llama-3-8B:

> 2 (keys + values) × 32 layers × 8 KV heads × 128 numbers × 2 bytes = **131,072 bytes ≈ 128 KB per token**

- 1,000 tokens ≈ 131 MB; 8,000 tokens ≈ 1 GB, for one user.
- 20 users at 8,000 tokens each ≈ **21 GB** of notes, against a 4.5 GB 4-bit model: more than four times over.

How the KV cache works, and how to shrink it, is Chapter 4.

---

*Sources: llama.cpp `tools/quantize/README.md` (Llama-3.1-8B bits/weight, sizes, prompt processing and text generation speeds); Huang et al., "How Good Are Low-bit Quantized LLaMA3 Models? An Empirical Study" (2024), Table 1; Dettmers et al., "LLM.int8()" (NeurIPS 2022); Dettmers et al., "QLoRA" (2023); Frantar et al., "GPTQ" (ICLR 2023); Lin et al., "AWQ" (MLSys 2024); Xiao et al., "SmoothQuant" (ICML 2023); OCP Microscaling Formats (MX) v1.0 spec; OpenAI gpt-oss-120b model card (MXFP4 MoE weights, single 80 GB GPU); llama.cpp k-quants PR #1684; NVIDIA H100 product page and SXM datasheet (3.35 TB/s; 989 BF16 and 1,979 INT8/FP8 dense); Llama-3-8B `config.json`; bitsandbytes NF4 table.*
