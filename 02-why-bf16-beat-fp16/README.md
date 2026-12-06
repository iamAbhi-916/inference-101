# Chapter 2 · How LLMs store weights: number formats, and why BF16 beat FP16

▶ **Watch the video:** [Give Me 32 Minutes, and How LLMs Store Weights Will Finally Click](https://youtu.be/VXfOZigKB6Q) (Inference 101 on YouTube)

![Chapter 2 board: why BF16 beat FP16](board.png)

[Open in Excalidraw](https://excalidraw.com/#url=https://raw.githubusercontent.com/iamAbhi-916/inference-101/master/02-why-bf16-beat-fp16/board.excalidraw) to explore or edit your own copy of the board.

*Inference from first principles. Board sections are tagged like (board ②). Every source cited here is also shown on screen in the video.*

---

## Scene 0 · A choice that looks wrong (board ①)

Chapter 1 ended with one rule: **time per token ≥ bytes moved ÷ bandwidth.** So the cheapest speed-up is to make every weight smaller.

**Where the bandwidth comes from (no need to have watched Ch 1).** A GPU keeps the model's weights in its main memory, **HBM** (high bandwidth memory): 80 GB on an H100. The math happens in the compute cores on the chip, next to a small, very fast **SRAM** (like a CPU cache: tens of MB, hundreds of times too small for the model). Between HBM and the chip is a boundary, a **gate**, and every weight must cross it for every token. NVIDIA's H100 SXM spec sheet gives the gate's speed: **GPU memory bandwidth 3.35 TB/s** (3,350 GB every second). That's the denominator in the rule.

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

**Working out the ceiling from the bits** (nothing to memorise):

1. FP16's exponent has 5 bits → 2⁵ = **32 patterns**. About half are tiny powers (2⁻¹⁴ … 2⁻¹), half big ones (2⁰ … 2¹⁵); the top pattern is saved for inf and NaN. Biggest zoom: **2¹⁵ = 32,768**.
2. The mantissa is 1.something. All 10 bits set → 1.1111111111₂ = 2 − 1/1,024, one tick short of 2.
3. So the max is almost 2 × 32,768 = 65,536. At that zoom one tick is 32,768 ÷ 1,024 = **32**, so the max is **65,536 − 32 = 65,504**.
4. BF16 (8 exponent bits): 2⁸ = 256 patterns → biggest zoom 2¹²⁷ → × 2 ≈ **3.4 × 10³⁸**.

Rule of thumb: **ceiling ≈ 2^(biggest zoom) × 2.** The floor works the same way downward: FP16 bottoms out near 6 × 10⁻⁸ (2⁻²⁴, using subnormals), BF16 near 10⁻³⁸.

**Ticks.** Now zoom into the gap between 1 and 2:

- FP16 has 2¹⁰ = **1,024** steps, about 0.00098 apart.
- BF16 has 2⁷ = **128** steps, about 0.0078 apart, which is 8× coarser.

Try storing 0.1:

> FP16 gives 0.09998 (0.024% off). BF16 gives 0.1001 (0.098% off).

So on precision, FP16 really is better.

> **Pause and ponder.** One format blurs numbers a little. The other has a hard wall at 65,504. Which would you rather have inside a neural network?

---

## Scene 3 · What actually breaks (board ④)

Watch what happens at FP16's walls. First, where the numbers live: **training** is a loop. An example flows forward through the layers; the value handed from one layer to the next is an **activation** (like a local variable passed between functions). The model's guess is compared with the right answer; the **loss** is one score of how wrong it was. Walking backwards, each weight gets a **gradient**: a nudge saying which way to move it and by how much. Apply the nudges, repeat millions of times. Activations can get big, gradients can get tiny, and both must fit in the format.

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

1. Multiply the loss by a big number S before computing gradients. PyTorch's `GradScaler` starts at **S = 65,536** (`init_scale=65536.0`). Every gradient is multiplied too: a 10⁻⁸ gradient becomes about 0.00066, well above FP16's floor.
2. Divide the gradients by S again, in FP32 (where tiny numbers are safe), before updating the weights.
3. If any gradient became inf, skip that step and halve S (`backoff_factor=0.5`).

It works, but it's a babysitter you have to run on every step, and it can't save an activation that overflows (300 × 300 is still inf).

BF16 needs none of that. Its range already matches FP32's, so gradients fit and activations fit (300 × 300 = 90,112 in BF16: 0.1% off, but finite). Converting from FP32 means dropping the low 16 bits, with rounding.

**The hardware bonus.** Multiply 23 × 45 on paper and you multiply every digit by every digit: 2 × 2 = 4 small products, then add them up. A chip multiplies mantissas the same way in binary: a nested loop over the bits of each, where every (i, j) step is its own tiny circuit, laid out as a grid. So a multiplier's size grows roughly with the **square** of the mantissa width. FP16 multiplies 11-bit mantissas (10 stored + the implicit leading 1): 11 × 11 = **121** cells. BF16 multiplies 8-bit ones: 8 × 8 = **64**. Google, which designed BF16 for its TPUs, says exactly this: a BF16 multiplier is about half the size of an FP16 one and eight times smaller than an FP32 one.

**Where formats show up in a model's life.** *Pre-training* (learning weights from scratch on trillions of tokens) and *post-training* (fine-tuning to follow instructions) both run the training loop: BF16 math, FP32 sums and master weights. *Inference* only reads the weights, and every token pulls them through the gate, so fewer bytes means more speed. The catch: the weights and activations grew up in BF16's range. It's like migrating a database column from a 64-bit to a 16-bit integer: every row above 32,767 breaks. Changing a trained model's format is the same kind of migration.

**Why this matters for inference.** Hugging Face's debugging guide shows mT5 running in FP16 with activations around **62,700** (6.27e+04), a hair below the wall. One more operation pushed them past 65,504 and they became inf. So the safe default when you serve a model is to **use the dtype it was trained in**. Llama-3-8B's `config.json` says `"torch_dtype": "bfloat16"`. You'll meet this rule again in Ch 3 (quantization) and later in fine-tuning: change the format, then measure.

---

## Scene 5 · Still goes wrong: BF16 blurs small updates (board ④ bottom row, board ⑦)

Coarse ticks have a cost. Near 1.0, BF16's ticks are 0.0078 apart. Add 0.001:

> 1 + 0.001 = **1** in BF16

0.001 is less than half a tick (the halfway point is 1.0039), so it rounds back to 1. Do that 1,000 times and you still have 1, not 2.

**The accumulator.** An accumulator is just a running total: `total = 0; for x in items: total += x`. A matrix multiply is full of them: each output is a dot product (multiply pairs, add them up), and in Llama-3-8B a typical output adds up 4,096 products. Keep that total in BF16 and add 0.001 a thousand times: the total grows, but so does the gap between its ticks. Near 0.5 the gap is 0.0039, half a gap is bigger than 0.001, and every new addition rounds away. **The total gets stuck at exactly 0.5 after 384 additions** (true answer: 1). In FP32 (ticks 65,536× finer) it reaches 0.99999.

**Master weights.** The same thing happens to the weights themselves during training. So training keeps an FP32 master copy. A weight at 1 nudged by 0.001 each step: the FP32 master goes 1.001, 1.002, 1.003, 1.004; the BF16 copy stays 1, 1, 1, then jumps to 1.0078 at step 4 (1.004 is past the halfway point). Nothing is lost: the nudges pile up in FP32 until they show in BF16. This is the first technique in the mixed precision paper (section 3.1).

**Softmax.** Softmax turns scores into probabilities that add up to 1: raise *e* to each score, divide by the sum. Scores 2, 1, 0.1 → 7.39, 2.72, 1.11 → ÷ 11.2 → 66%, 24%, 10%. It's fragile for two reasons: exponentials explode (e¹² ≈ 163,000, past FP16's 65,504; real code subtracts the max score first, but still), and they magnify small errors (near a score of 10, BF16's ticks are 0.0625 apart, and half a tick in a score moves its probability by about 3%). Its sum is an accumulator too.

So the *sums* stay in FP32:

- Hardware multiplies in BF16 but **accumulates in FP32**. Google's TPUs work this way ("bfloat16 for the multiplication and 32-bit IEEE floating point for accumulation"), and so do GPU Tensor Cores.
- Training keeps an **FP32 master copy** of the weights for the updates.
- Fragile steps such as softmax and RMSNorm are upcast to FP32 inside the layer. Hugging Face's Llama code does exactly that (`softmax(attn_weights, dim=-1, dtype=torch.float32)`).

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
- **Why keep FP32 accumulators?** In BF16, 1 + 0.001 = 1, so small additions vanish: a BF16 running total of 1,000 × 0.001 sticks at 0.5.
- **Why is softmax upcast to FP32?** Exponentials overflow FP16 (e¹² ≈ 163,000) and magnify rounding errors; its sum is a long accumulation.
- **FP32 → BF16 conversion?** Keep the top 16 bits and round.
- **Serve a BF16-trained model in FP16?** Risky: activations may overflow.
- **Why does 16-bit double decode speed?** Half the bytes per token (Ch 1).

---

## Next · Chapter 3

BF16 halved FP32. FP8 halves it again. INT4 halves it twice more: Llama-3-8B shrinks to about **4 GB**, for an ideal ceiling of about **830 tok/s**. But an INT4 weight can take only **16** different values.

> **Is 4 bits enough?** Hint: it's all in the scale factor.

**The answer, worked.** Five weights from one small group: 0.12, −0.05, 0.31, −0.22, 0.08. A 4-bit integer is a whole number from −8 to 7, so stored directly, every one rounds to 0: the group is wiped out. On its own, 4 bits is not enough. Add one shared **scale**: biggest weight ÷ biggest 4-bit value = 0.31 ÷ 7 ≈ 0.044. Divide each weight by it and round: **3, −1, 7, −5, 2**. Read back by multiplying: 3 × 0.044 ≈ 0.13 (true 0.12). The 16 levels now sit exactly where this group's weights live. The scale is the zoom from this chapter, an exponent pulled out of each weight and shared by the group. Real formats share one 16-bit scale per 32 weights (+0.5 bit per weight; llama.cpp's Q4_0 is 4.5 bits). So with a scale per small group, often yes. But one giant in the group (say 8.0 → scale 8 ÷ 7 ≈ 1.14) pushes the small weights back to 0. Fixing that is Chapter 3.

---

*Sources: format limits computed with NumPy and ml_dtypes; NVIDIA H100 SXM datasheet (dense FP32 67, BF16/FP16 989, FP8 1,979 TFLOP/s; 3.35 TB/s); Micikevicius et al., "Mixed Precision Training" (ICLR 2018); PyTorch `GradScaler` docs (init_scale 2¹⁶); Google Cloud blog, "BFloat16: The secret to high performance on Cloud TPUs" (2019); Hugging Face Transformers debugging guide (mT5 FP16 overflow); Llama-3-8B `config.json`; Hugging Face Llama modeling code (FP32 RMSNorm and softmax); Micikevicius et al., "FP8 Formats for Deep Learning" (2022).*
