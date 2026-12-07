# tinystories-transformer

A decoder-only, character-level language model implemented in PyTorch and trained on [TinyStories](https://huggingface.co/datasets/roneneldan/TinyStories). Implements custom attention, transformer blocks, training, and generation, with performance profiling and KV cache optimization. No pretrained weights or high-level model libraries.

## Highlights

- **Built:** character tokenizer, causal multi-head self-attention (with mask tests), MLP and LayerNorm blocks, training loop with TensorBoard tracking, and text generation.
- **Trained:** 1,244,767-parameter model, validation loss **0.772**.
- **KV cache, verified correct:** cached and uncached generation produce bit-identical output (`torch.equal` = True).
- **4.17× faster CPU generation** at 240 new characters with the cache; per-character cost stays flat at ~4.8 ms.
- **Profiling finding:** on an NVIDIA L4 the model is launch-bound (forward time is flat from 32 to 256 tokens), so the cache gives only ~1.18×, and the CPU ends up generating about 2× faster than the GPU.

Sample output (prompt: `Once upon a time`):

> Once upon a time, there was a bucked named Tim who was very stubborn, he was very patient. He knew he had never went to investigate...

## Model

| Component | Details |
|---|---|
| Tokenizer | Character-level, 95 IDs (94 characters + unknown) |
| Embeddings | Token embedding + learned absolute position embedding, width 128 |
| Blocks | 6 pre-norm blocks: LayerNorm → 4-head causal self-attention (head size 32, scaled by √32) → residual; LayerNorm → MLP 128-512-128 with ReLU → residual |
| Output | Final LayerNorm → linear layer to 95 logits |
| Size / context | 1,244,767 parameters; 256-character context |

**Parameter count, checked against the code:**

| Part | Parameters |
|---|---|
| Token embeddings (95 × 128) | 12,160 |
| Position embeddings (256 × 128) | 32,768 |
| 6 blocks × 197,888 | 1,187,328 |
| Final LayerNorm | 256 |
| Output layer (128 × 95 + 95) | 12,255 |
| **Total** | **1,244,767** |

Each block: 2 LayerNorms (512), Q/K/V without bias (49,152), output projection (16,512), MLP (131,712).

## Training

TinyStories `train[:1%]`, batch size 32, 5,000 steps, AdamW, linear warmup + cosine learning-rate decay (peak 6e-3). Final validation loss: **0.772**.

## KV cache

In a causal decoder, a character's key and value vectors in every layer depend only on that character and the ones before it, so appending text never changes them. The cache stores each head's keys and values; every generation step then processes only the newest character, appends its k and v, and lets its query attend over everything stored. Queries are not cached, since only the newest one is ever used.

- **Head:** concatenates cached k/v with the new rows along the time dimension; the causal mask is applied only on the prompt pass.
- **MultiHeadAttention / Block:** each head gets its own cache. The MLP needs none, since it acts on each position independently.
- **TinyLM.forward:** a manual loop over blocks replaces `nn.Sequential` (which passes only one tensor); positions use `arange(start_pos, start_pos + T)` so a single new character gets its real position.
- **Backward compatible:** new arguments default to `None`, so training and the original `generate` are unchanged.
- **Cache size at full context:** 6 layers × 4 heads × 2 (k, v) × 256 × 32 values ≈ 1.5 MB.

### Correctness

- **Single head:** 9 characters, then the 10th from the cache, matches one 10-character pass (max difference 6e-7, float32 rounding; `allclose(atol=1e-6)`).
- **End to end:** with the same seed, `generate` and `generate_cached` produce identical 216-character outputs.

## Benchmarks

Google Colab, NVIDIA L4 and the same runtime's CPU, batch size 1, prompt `Once upon a time`. GPU calls are wrapped in `torch.cuda.synchronize()` and timed with `time.perf_counter()` under `torch.no_grad()`; untimed warm-up runs come first (the first forward pass took 394.6 ms vs. 11.6 ms afterwards). Results are medians of 3 runs.

| New chars | CPU uncached | CPU cached | CPU speedup | L4 uncached | L4 cached | L4 speedup |
|---|---|---|---|---|---|---|
| 50 | 427 ms | 350 ms | 1.22× | 591 ms | 501 ms | 1.18× |
| 100 | 1121 ms | 478 ms | 2.34× | 1192 ms | 1001 ms | 1.19× |
| 200 | 3245 ms | 963 ms | 3.37× | 2366 ms | 1994 ms | 1.19× |
| 240 | 4899 ms | 1175 ms | **4.17×** | 2819 ms | 2453 ms | 1.15× |

**Forward pass vs. input length on the L4 (before the cache):**

| Input length | 32 | 64 | 128 | 256 |
|---|---|---|---|---|
| Median time (ms) | 11.92 | 11.93 | 12.08 | 11.77 |

## Analysis

- **Why the CPU speedup grows:** uncached, the step at context length *t* reprocesses all *t* characters, so per-character cost climbs with context. Cached, each step processes one character plus a single 1 × *t* row of attention scores, so the cost stays nearly flat.
- **Why the L4 barely benefits:** a forward pass launches a few hundred small GPU operations, each with a fixed launch cost, and at this model size those costs outweigh the arithmetic. Cached and uncached steps launch about the same number of operations, so removing math only trims ~2 ms from a ~12 ms step.
- **Why the CPU beats the GPU here:** one character per step is very little math, and the CPU has little fixed cost per operation. This reverses for larger models, longer contexts or batched generation.


Full write-up: ['https://github.com/mesmer138-ship-it/tinystories-transformer/blob/main/tinystories_transformer_report.pdf'](https://github.com/mesmer138-ship-it/tinystories-transformer/blob/main/tinystories_transformer_report.pdf)
