# Inference 101

LLM inference from first principles. Each chapter starts with a concrete problem, builds the intuition, and only then names the solution. Every chapter has one Excalidraw board, a short write-up, and a video.

▶ **Watch on YouTube:** the [Inference 101 playlist](https://www.youtube.com/playlist?list=PLeVEp3SE0kt0) on [@AbhiBreaksItDown](https://www.youtube.com/@AbhiBreaksItDown). New here? Start with [Chapter 1: why your GPU is mostly waiting](https://youtu.be/X-WnkWJU6bI).

## How to read

- **On GitHub:** open a chapter folder. Its README shows the board as an image, followed by the write-up.
- **In Excalidraw:** use the chapter's "Open in Excalidraw" link. It loads a copy of the board in your browser, so your changes stay with you and never touch this repo.
- **Offline:** drag a chapter's `board.png` into [excalidraw.com](https://excalidraw.com). The image contains the full board.

## Roadmap

Chapter 1 is the root. Each later chapter hangs off one lever from its map (rounded boxes). Dotted arrows are extra prerequisites: Ch 15 ships the KV cache (Ch 4) between GPUs (Ch 11).

```mermaid
flowchart LR
    C1["1 · Every token re-reads<br/>the whole model"]

    C1 --> L1(["Fewer bytes per weight"]) --> C2["2 · How LLMs store weights<br/>FP32 · FP16 · BF16"] --> C3["3 · Quantization<br/>INT8 · INT4"]
    C1 --> L2(["Don't redo past work"]) --> C4["4 · KV cache"] --> C5["5 · Prompt caching"]
    C1 --> L3(["More tokens per read"]) --> C6["6 · Batching"] --> C8["8 · Speculative decoding"]
    C1 --> L4(["What users feel"]) --> C7["7 · Latency vs throughput,<br/>streaming"] --> C15["15 · Prefill/decode<br/>disaggregation"]
    C1 --> L5(["Cheaper attention"]) --> C9["9 · FlashAttention"] --> C10["10 · Long context<br/>sparse attention, RoPE"]
    C1 --> L6(["Bigger than one GPU"]) --> C11["11 · Sharding + MoE"]
    C1 --> L7(["Fewer weights per token"]) --> C12["12 · Distillation + pruning"]
    C1 --> L8(["What the model knows"]) --> C13["13 · RAG"] --> C14["14 · Fine-tuning<br/>LoRA, QLoRA"]

    C4 -.-> C15
    C11 -.-> C15

    %% Status: move a chapter id to the matching class line.
    class C1,C2,C3,C4,C5,C6 done
    class C7 wip
    class C8,C9,C10,C11,C12,C13,C14,C15 planned
    class L1,L2,L3,L4,L5,L6,L7,L8 lever
    classDef done fill:#b2f2bb,stroke:#2f9e44,color:#1e1e1e
    classDef wip fill:#ffd8a8,stroke:#e8590c,color:#1e1e1e
    classDef planned fill:#e9ecef,stroke:#868e96,color:#1e1e1e
    classDef lever fill:#ffffff,stroke:#1e1e1e,color:#1e1e1e,stroke-dasharray:4 3
```

Green = done (notes + video) · orange = in progress · grey = planned.

| # | Chapter | Notes | Video |
|---|---|---|---|
| 1 | Every token re-reads the whole model | [Notes](01-every-token-rereads-the-model/) | [Watch](https://youtu.be/X-WnkWJU6bI) |
| 2 | How LLMs store weights: why BF16 beat FP16 | [Notes](02-why-bf16-beat-fp16/) | [Watch](https://youtu.be/VXfOZigKB6Q) |
| 3 | Quantization: how 16 values per weight can be enough | [Notes](03-quantization/) | [Watch](https://youtu.be/5U3BWiKSsa8) |
| 4 | The KV cache: why long chats eat memory | [Notes](04-kv-cache/) | [Watch](https://youtu.be/4VN9v-0G8UI) |
| 5 | Prompt caching: don't reread what you've already read | [Notes](05-prompt-caching/) | [Watch](https://youtu.be/DrOxlniy1eg) |
| 6 | Batching: more tokens out of every read | [Notes](06-batching/) | [Watch](https://youtu.be/Yu74llseang) |

## License

Text and diagrams are licensed under [CC BY 4.0](LICENSE). You may share and adapt them, including commercially, as long as you credit **Abhijeet Jha ([@iamAbhi-916](https://github.com/iamAbhi-916))** and link back to this repo.
