# Qwen3-0.6B From Scratch (with KV Cache)

This is a from-scratch PyTorch implementation of the **Qwen3-0.6B** language model, complete with a terminal chat interface, thinking mode (`/think`), and a custom KV cache for faster text generation.

No `transformers` model wrappers are used here—the attention mechanism, rotary embeddings, normalization layers, feed-forward blocks, sampling logic, and KV cache are all written from scratch.

---

## Model Architecture

At its core, Qwen3-0.6B is a decoder-only Transformer with **28 layers** and a vocabulary of **151,936 tokens**. Here is how data flows through the model from start to finish:

```text
Input Token IDs
      │
      ▼
Token Embeddings (151,936 → 1024)
      │
      ▼
┌───────────────────────────────────────┐
│        28 × Transformer Block         │
│                                       │
│  1. RMSNorm                           │
│  2. Grouped Query Attention (GQA)     │
│     • QK-Norm (RMSNorm on Q and K)    │
│     • RoPE (Rotary Position Emb.)     │
│     • KV Cache                        │
│  3. Residual Connection (+)           │
│                                       │
│  4. RMSNorm                           │
│  5. SwiGLU Feed-Forward Network       │
│  6. Residual Connection (+)           │
└───────────────────────────────────────┘
      │
      ▼
Final RMSNorm
      │
      ▼
Output Linear Head (1024 → 151,936)  ← weight-tied with Token Embeddings
```

### Key Building Blocks

- **RMSNorm (`qwen3/norm.py`):** Instead of standard LayerNorm, Qwen3 uses Root Mean Square Normalization. It skips subtracting the mean, making it simpler and faster while keeping training and inference stable. Computations are upcast to `float32` internally to avoid precision loss in `bfloat16`.
- **Grouped Query Attention (`qwen3/attention.py`):** The model has **16 query heads**, but only **8 key/value groups** (each KV group is shared by 2 query heads). This cuts the memory needed for attention keys and values in half without hurting output quality.
- **QK-Norm (`qwen3/attention.py`):** Before applying positional rotations, both Queries and Keys pass through their own `RMSNorm` layers to keep attention scores from blowing up.
- **RoPE (`qwen3/rope.py`):** Rotary Position Embeddings encode word order by rotating Query and Key vectors based on their position in the sequence (with a base frequency of `1,000,000` to support long contexts up to `40,960` tokens).
- **SwiGLU Feed-Forward (`qwen3/feedforward.py`):** Each block expands the `1024`-dim vector to `3072` using two parallel linear layers (a gate with SiLU activation multiplied by an up-projection) and projects it back down to `1024`.
- **Sampling (`qwen3/generate.py`):** Uses Temperature scaling, Top-k, Top-p (nucleus) filtering, and optional Presence Penalty so the model generates natural text without getting stuck in repetition loops.

---

## Why I Added a KV Cache

Without a KV cache, generating text is very wasteful. Every time the model predicts a new word, you have to feed the **entire conversation** back through all 28 layers from scratch.

When the model is generating word #100, it ends up recalculating the Keys (`K`) and Values (`V`) for words #1 through #99—even though those past words never change. As the reply gets longer, generation gets slower and slower.

With a **KV Cache (`qwen3/kv_cache.py`)**, generation is split into two steps:

1. **Prefill:** Run the user's prompt through the model once and save each layer's `K` and `V` tensors in memory.
2. **Decode:** On every next step, feed **only the 1 newly generated token** into the model. Compute its `K` and `V`, append them to the saved cache, and run attention against the full history.

Because we store the keys _after_ RoPE and _before_ expanding the 8 KV groups to 16 heads, the cache stays small and every decode step does the same small amount of work—keeping speed steady even on long replies.

---

## Speed Comparison: No Cache vs. KV Cache

Benchmarked on **Apple Silicon (MPS)** using `torch.bfloat16`, greedy decoding (`temperature=0.0`), and a 24-token prompt:

| New Tokens | No Cache Time | No Cache Speed | KV Cache Time | KV Cache Speed |  Speedup  |
| :--------: | :-----------: | :------------: | :-----------: | :------------: | :-------: |
|   **32**   |    2.97 s     |  10.78 tok/s   |    1.30 s     |  24.61 tok/s   | **2.28x** |
|   **64**   |    7.09 s     |   9.03 tok/s   |    2.58 s     |  24.81 tok/s   | **2.75x** |
|  **128**   |    18.53 s    |   6.91 tok/s   |    5.12 s     |  25.00 tok/s   | **3.62x** |
|  **256**   |    56.45 s    |   4.53 tok/s   |    10.46 s    |  24.47 tok/s   | **5.40x** |

**Takeaway:** Without a cache, throughput drops by more than half as the response grows (`10.78` → `4.53 tok/s`). With the KV cache, generation stays flat at **~24.5–25 tok/s**, cutting a 256-token response from almost a minute down to **10.5 seconds**.

---

## How to Run

### 1. Clone the Repo & Install Dependencies

```bash
git clone <https://github.com/deathblade007/qwen-3>
cd qwen-3
```

Make sure you have Python 3.10+ and install the required packages:

```bash
pip install torch safetensors tokenizers huggingface_hub
```

### 2. Download the Qwen3-0.6B Weights

Run the weight download script to pull the official `Qwen/Qwen3-0.6B` safetensors and tokenizer files:

```bash
python3 download_weights.py
```

### 3. Start the Terminal Chat

```bash
python3 chat.py
```

Once inside the chat, you can use these built-in commands:

- `/think` — Toggle Qwen3's step-by-step reasoning mode (`<think>...</think>`) ON or OFF.
- `/clear` — Reset the conversation history.
- `/max <n>` — Change the maximum number of tokens generated per reply (default: `512`).
- `/exit` — Quit the chat (you can also press `Ctrl+C` mid-reply to stop generation).

### 4. Run the KV Cache Benchmark

To reproduce the speed comparison table on your own machine:

```bash
python3 benchmark_kv_cache.py
```

You can also customize the token lengths or device:

```bash
python3 benchmark_kv_cache.py --tokens 32 64 128 256 512
python3 benchmark_kv_cache.py --device cpu --tokens 32
```
