# Chapter 2 · Number formats: why BF16 beat FP16

![Chapter 2 board: why BF16 beat FP16](board.png)

[Open in Excalidraw](https://excalidraw.com/#url=https://raw.githubusercontent.com/iamAbhi-916/inference-101/master/02-why-bf16-beat-fp16/board.excalidraw) to explore or edit your own copy of the board.

*Inference from first principles. Board sections are tagged like (board ②).*

---

## Scene 0 · A choice that looks wrong (board ①)

Chapter 1 ended with one rule: **time per token ≥ bytes moved ÷ bandwidth.** So the cheapest speed-up is to make every weight smaller.

Store Llama-3-8B in 32-bit floats (4 bytes each) and it weighs:

> 8.03 B × 4 bytes ≈ **32 GB**, so 32 GB ÷ 3.35 TB/s ≈ 9.6 ms per token, or about **104 tok/s**

Switch to a 16-bit format (2 bytes each) and it halves:

> 8.03 B × 2 bytes ≈ **16 GB**, so 4.8 ms per token, or about **209 tok/s**

Same model, same GPU, twice as fast. (Ideal batch-1 ceilings, as in Chapter 1.)

But there are two popular 16-bit formats:

- **FP16** keeps about **3.3** significant digits.
- **BF16** keeps about **2.4**.

Both take 2 bytes. Both run at the same 989 TFLOP/s on an H100. And the industry picked **BF16**, the *less* precise one. Llama-3-8B ships in it.

> **Pause and ponder.** If both cost the same, why would anyone choose fewer digits?

---

## Scene 1 · What a float actually stores (board ②)

You already know floating point from school. It's scientific notation:

> 6.02 × 10²³

That number has three parts:

- a **sign** (+ or −),
- an **exponent** (23), which sets how big or small the number is,
- a **mantissa** (6.02), which holds the actual digits.

A computer does the same thing in binary: **± 1.mantissa × 2^exponent**.

Here's the picture to keep for the rest of the chapter:

- The **exponent is a zoom.** More exponent bits let you zoom further out (huge numbers) and further in (tiny numbers). Call that **reach**, or **range**.
- The **mantissa is the tick marks.** More mantissa bits put more ticks between each power of two. Call that **precision**.

Every format splits its bits between those two jobs:

| Format | Sign | Exponent (reach) | Mantissa (ticks) | Total |
|---|---|---|---|---|
| FP32 | 1 | 8 | 23 | 32 bits |
| FP16 | 1 | **5** | **10** | 16 bits |
| BF16 | 1 | **8** | **7** | 16 bits |

Look at BF16's row. It has *exactly* FP32's exponent. BF16 is just **the top half of FP32**: keep the first 16 bits, drop the other 16. FP16 uses the same 16 bits but trades 3 exponent bits for 3 more mantissa bits.

---

## Scene 2 · Reach versus ticks (board ③)

**Reach.** Put every format on a number line, from 10⁻⁴⁰ up to 10⁴⁰ (board ③, top):

- FP32 and BF16 cover about **10⁻³⁸ to 3.4 × 10³⁸**.
- FP16 covers about **6 × 10⁻⁸ to 65,504**. That's it. Anything bigger becomes **inf** (infinity). Anything smaller becomes **0**.

FP16's whole range is a short stub in the middle of BF16's.

**Ticks.** Now zoom into the gap between 1 and 2:

- FP16 has 2¹⁰ = **1,024** steps, about 0.00098 apart.
- BF16 has 2⁷ = **128** steps, about 0.0078 apart, which is 8× coarser.

Try storing 0.1:

> FP16 gives 0.09998 (0.024% off). BF16 gives 0.1001 (0.098% off).

So on precision, FP16 really is better.

> **Pause and ponder.** One format blurs numbers a little. The other has a hard wall at 65,504. Which would you rather have inside a neural network?

---

## Scene 3 · What actually breaks (board ④)

Watch what happens at FP16's walls.

**Overflow** means a result too big to store:

> 300 × 300 = 90,000, which is more than 65,504, so the result is **inf**

One large activation is enough. Then inf − inf = **NaN** ("not a number"), the loss turns into NaN, and the training run dies.

**Underflow** means a result too small to store:

> a gradient of 10⁻⁸ is below FP16's floor of about 6 × 10⁻⁸, so it becomes **0**

A **gradient** is the nudge that tells a weight how to change. If it rounds to zero, that weight stops learning. In the original mixed-precision paper, about **5%** of one model's weight gradients were that small. In FP16, they simply vanished.

Now compare BF16's failure: 0.1 becomes 0.1001. That's a blur, not a crash.

That's the answer to the puzzle:

> **Range failures crash. Precision failures only blur.**

Neural networks shrug off a little noise; they are trained on noisy data anyway. They can't shrug off an inf. This idea has a name: **dynamic range**, the span between the smallest and largest number you can represent. BF16 won because it kept FP32's dynamic range.

---

## Scene 4 · FP16 needs a babysitter (board ⑤)

People *did* train in FP16. It needed extra machinery called **loss scaling**:

1. Multiply the loss by a big number S before computing gradients. PyTorch starts at **S = 65,536**. That shifts every gradient up and out of the underflow zone.
2. Divide the gradients by S again before updating the weights.
3. If any gradient became inf, skip that step and halve S.

It works, but it's a babysitter you have to run on every step.

BF16 needs none of that. Its range already matches FP32's, so gradients fit and activations fit. Converting from FP32 means dropping the low 16 bits, with rounding. Google, which designed BF16 for its TPUs, also notes a hardware bonus: a multiplier's size grows roughly with the *square* of the mantissa width, so a BF16 multiplier needs about half the silicon of an FP16 one.

**Why this matters for inference.** A model trained in BF16 learns activations that fit *BF16's* range, not FP16's. Hugging Face's debugging guide shows mT5 running in FP16 with activations around **62,700**, a hair below the wall. One more operation pushed them past 65,504 and they became inf. So the safe default when you serve a model is to **use the dtype it was trained in**. Llama-3-8B's `config.json` says `"torch_dtype": "bfloat16"`.

---

## Scene 5 · Still goes wrong: BF16 blurs small updates (board ④ bottom row, board ⑦)

Coarse ticks have a cost. Near 1.0, BF16's ticks are 0.0078 apart. Add 0.001:

> 1 + 0.001 = **1** in BF16

0.001 is less than half a tick, so it rounds away. Do that 1,000 times and you still have 1, not 2.

So the *sums* stay in FP32:

- Hardware multiplies in BF16 but **accumulates in FP32**. Google's TPUs work this way, and so do GPU Tensor Cores.
- Training keeps an **FP32 master copy** of the weights for the updates.
- Fragile steps such as softmax and RMSNorm are upcast to FP32 inside the layer. Hugging Face's Llama code does exactly that.

That gives board ⑦: **each tensor picks its own format.** Weights and the KV cache sit in BF16 because they are big and only need to be read. Running sums and normalizations use FP32 because they are small and sensitive.

---

## Scene 6 · The family (board ⑥)

| Format | Bits (s/exp/mant) | Llama-3-8B size | Max value | Digits | Ideal decode, batch 1 | H100 dense TFLOP/s |
|---|---|---|---|---|---|---|
| FP32 | 1/8/23 | 32 GB | 3.4 × 10³⁸ | 7.2 | ~104 tok/s | 67 |
| FP16 | 1/5/10 | 16 GB | **65,504** | 3.3 | ~209 tok/s | 989 |
| BF16 | 1/8/7 | 16 GB | 3.4 × 10³⁸ | 2.4 | ~209 tok/s | 989 |
| FP8 E4M3 | 1/4/3 | 8 GB | **448** | 1.2 | ~417 tok/s | 1,979 |
| FP8 E5M2 | 1/5/2 | 8 GB | 57,344 | 0.9 | ~417 tok/s | 1,979 |

The pattern continues below 16 bits. **FP8** halves the bytes again, but its reach is tiny: E4M3 tops out at 448. You can't just cast weights into it. You need a **scale factor** per tensor to fit the numbers into range. That's quantization, and it's Chapter 3.

---

## Honesty box

- Token rates are **ideal batch-1 ceilings** from Chapter 1. They count weight reads only and ignore kernel overhead and KV-cache reads.
- "Digits" is log₁₀(2^(mantissa + 1)), a rule of thumb for significant figures.
- FP16's floor of 6 × 10⁻⁸ uses **subnormals**, extra-small values with fewer ticks. Its smallest full-precision value is about 6.1 × 10⁻⁵. Some BF16 hardware (TPUs, per Google) flushes subnormals to zero.
- The TFLOP/s figures are H100 SXM **dense** numbers; the datasheet's Tensor Core headline numbers assume 2:4 sparsity and are 2× higher.

---

## Exercises

1. What is 256 × 256 in FP16?
   <details><summary>Answer</summary>65,536, which is more than 65,504, so it's inf. A perfectly ordinary-looking multiplication overflows.</details>
2. Llama-3-70B in FP32, BF16, and FP8: how big are the weights, and which fit on one 80 GB H100?
   <details><summary>Answer</summary>70B × 4 B = 280 GB, × 2 B = 140 GB, × 1 B = 70 GB. Only FP8 fits, and that's before you leave room for the KV cache (Ch 4).</details>
3. Start a BF16 value at 1.0 and add 0.001 to it 1,000 times. What do you get? What if the running sum is FP32?
   <details><summary>Answer</summary>BF16: still 1.0, because every addition rounds back down. FP32: about 2.0. That's why accumulators stay FP32.</details>

---

## Interview one-liners (board ⑧)

- **FP16 vs BF16 bit split?** 1/5/10 vs 1/8/7 (sign/exponent/mantissa).
- **Why did BF16 win?** It has FP32's range, so there's no loss scaling and no overflow.
- **FP16's max value?** 65,504. Even 300 × 300 overflows.
- **What does loss scaling fix?** Tiny gradients that would underflow to zero in FP16.
- **Why keep FP32 accumulators?** In BF16, 1 + 0.001 = 1, so small updates vanish.
- **FP32 → BF16 conversion?** Keep the top 16 bits and round.
- **Serve a BF16-trained model in FP16?** Risky: activations may overflow.
- **Why does 16-bit double decode speed?** Half the bytes per token (Ch 1).

---

## Next · Chapter 3

BF16 halved FP32. FP8 halves it again. INT4 halves it twice more: Llama-3-8B shrinks to about **4 GB**, for an ideal ceiling of about **830 tok/s**. But an INT4 weight can take only **16** different values.

> How can a model survive with 16 values per weight? Hint: it's all in the scale factor.

---

*Sources: format limits computed with NumPy and ml_dtypes; NVIDIA H100 SXM datasheet (dense FP32 67, BF16/FP16 989, FP8 1,979 TFLOP/s; 3.35 TB/s); Micikevicius et al., "Mixed Precision Training" (ICLR 2018); PyTorch `GradScaler` docs (init_scale 2¹⁶); Google Cloud blog, "BFloat16: The secret to high performance on Cloud TPUs" (2019); Hugging Face Transformers debugging guide (mT5 FP16 overflow); Llama-3-8B `config.json`; Hugging Face Llama modeling code (FP32 RMSNorm and softmax); Micikevicius et al., "FP8 Formats for Deep Learning" (2022).*
