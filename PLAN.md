# Tessera: plan (draft, 2026-12-01)

Name: **Tessera** (a mosaic tile: many devices make one model). Packages: crate/npm `tessera-llm`
(`tessera` and `tessera-engine` are taken), GitHub `otissy/tessera`. License: **MIT OR Apache-2.0** (dual, Rust standard).
The user first wanted "AnyLLM"; that clashes with Mozilla's any-llm, so Tessera was picked.

Goal (user): an open-source LLM inference engine written **fully from scratch in Rust** that replaces Ollama,
LM Studio, llama.cpp and the rest, is compatible with all of them, and is faster, on **both CPU and GPU**.
Research behind this plan: `research/1-engines.md`, `2-speed.md`, `3-moe-quant.md`, `4-compat.md`
(4 Haiku research agents, web sources listed in each; many speed numbers are self-reported, marked there).

## The angle (where we can win)
Nobody does all of these at once:
1. **Big models on small PCs.** MoE experts placed over GPU / RAM / SSD automatically (Strata, KTransformers and
   llama.cpp `-ot exps=CPU` do parts of it by hand).
2. **Adapts while running.** No engine re-balances CPU/GPU placement when the GPU gets busy (a game) or several
   requests share the machine. We chunk prefill / KV cache / attention between CPU and GPU at runtime.
3. **Fast for one user AND many.** Ollama queues requests one by one; vLLM batches but needs a big GPU. We do
   continuous batching + paged KV cache on consumer machines.
4. **Drop-in for every API and every model folder.** OpenAI, Ollama, Anthropic, LM Studio, llama.cpp server;
   reads GGUF and safetensors and the model folders people already have.
5. **Automatic setup.** Picks quant, placement, context and SSD streaming by itself from free VRAM/RAM/disk.

## One model over several devices (user 2026-12-01: "LM Link is nice but it doesn't combine for one inference device")
LM Studio's LM Link (0.4.6, Feb 2026, over Tailscale) only lets you use a model that runs on ONE other machine.
We pool devices into one engine: PC + laptop + server (+ phone later) run one model together.
- Pipeline split: each device holds some layers (or MoE experts), sized to its VRAM/RAM; only small activations
  cross the network per token, so normal home LAN / Tailscale works.
- MoE expert split: experts spread over devices; the router sends each token to the device holding the expert.
- Speculative decoding across devices: the small drafter (MTP/DFlash) runs on the weak device, the big verifier
  on the strong one.
- Auto-discovery on the LAN, encrypted links (Noise/TLS or over Tailscale), a device dropping out = its layers
  move back to the others.
- Prior art to study and beat: exo, llama.cpp RPC backend, distributed-llama, Petals.
- **Android as a pool member (nice to have, user 2026-12-01):** the same Rust engine built for aarch64 Android
  (ARM NEON / dot-product / i8mm CPU kernels, Vulkan GPU later; NPU only if a portable path exists). A phone joins
  the pool for a few layers or as the drafter, and can also run small models on its own. Respect battery and heat:
  only when charging / cool unless the user says otherwise. Same idea later for iPhone (Metal), which can't run
  background servers as freely.
Build after step 5 (it reuses the CPU/GPU/SSD placement planner: a remote device is just another tier).

## Status (2026-12-01, end of day 1)
Done: GGUF (all versions/types), tokenizers, CPU engine (AVX2 int8 kernels, pool, batching, tune), archs llama /
qwen2 / qwen3 / qwen3moe / gemma3 (CI parity with llama.cpp on 5 models), CUDA (whole pass, dp4a, CUDA Graphs,
tensor-core prompts, attention2, GPU/CPU layer split), Vulkan (matrix path + whole pass via device addresses,
lavapipe-tested).
RTX 3050 laptop, Qwen3-0.6B Q4_K_M: generate 104-109 tok/s (llama.cpp 149-158), prompt 1,287 tok/s (7,330).
CPU (8 threads): generate ~25 tok/s (llama.cpp ~28), prompt ~56 (416).
Next, in order: flash-decoding attention; MoE layers on the GPU; Vulkan kernel speed (subgroups, integer dot);
CPU prompt speed (tiled GEMM); more architectures (phi3, gemma2, gpt-oss, deepseek2, glm4, granite, olmo2...);
then the API server (step 3).

## Status (2026-12-01, later)
Done since: every llama.cpp pre-tokenizer name (cl100k, o200k, DeepSeek V3, Kimi, tekken, GPT-2 family) with a
Unicode 18 table, checked against the real regexes; archs gemma2, phi3 (Phi-4), granite, olmo2, smollm3 (parity
uses llama.cpp's exact tokens via llama-server); CUDA: recorded pass replayed per token (position in GPU memory),
flash attention (prompt + a decode kernel with key splits), f16 KV cache, fused steps (add+norm+8-bit copy,
qkv_post, gate+up+GLU, q/k/v in one launch), MoE layers on the GPU (route / expert products by id / combine, not yet
tried on a real MoE file), GPU profiler (TESSERA_CUDA_PROFILE=1), host timing laps (TESSERA_PROFILE=1).
RTX 3050, Qwen3-0.6B Q4_K_M after a 512 prompt: generate 120-126 tok/s (llama.cpp 149 after a prompt, 177 from empty),
prompt 1,900 tok/s (llama.cpp 8,749). Host time per token is ~1%: the rest is GPU kernels.
CPU (8 threads): prompt 57 tok/s (llama.cpp 429), generate 22-30 (40). Norms/quantising of a batch now threaded.
Next: measure the f16 cache + decode kernel + fusions; prompt attention and GEMM on tensor cores (mma); CPU GEMM
with register blocking (or repacked rows like llama.cpp's Q4_K 8x8); hybrid MoE (attention on GPU, experts on CPU)
for MoE models bigger than VRAM; Vulkan speed; API server.

## Status (2026-12-01, evening)
Same-moment RTX 3050 numbers vs llama.cpp b12870 (generation = 128 tokens after a 512-token prompt):
- Qwen3-0.6B Q4_K_M: generation 195 vs 210 (93%), prompt 5,450-6,150 vs 10,620.
- Qwen3.5-0.8B Q8_0: generation 155 vs 150 (103%), prompt 4,890 vs 8,300.
- CPU, Qwen3-0.6B Q4_K_M, 8 threads: generation 64-67 vs 63.5 (ahead), prompt 322 vs 593.
Added since: Qwen 3.5 (gated delta-net + gated attention; CPU and CUDA, matches llama.cpp token for token),
qwen35moe (CPU; shared expert), IQ1_S/IQ2_XXS/IQ2_XS/IQ2_S/IQ3_XXS/IQ3_S integer CPU kernels, MoE GPU kernels checked on
stories15M_MOE, MoE placement "per-token weights first, experts last" for models bigger than VRAM, tensor-core
flash attention (head 64/128/256), 128x128 GEMM tiles, int8 tensor-core GEMM (MMQ, opt-in: TESSERA_CUDA_MMQ=1, not
faster yet), CPU AVX2 K-quant overhead cut + rounding fix, 8 tokens per weight pass.
Most downloaded GGUF architectures now (HF): qwen35 (done), qwen4exp (DeepSeek-V4-style: hyper-connections, sparse
indexer attention), qwen35moe (CPU done), gemma4 (per-layer embeddings, shared KV, new tokenizer mode).
Next: MMQ double-buffered/word stores; MTP speculative decoding for Qwen 3.5 (needs 2-8 token dp4a kernels and
delta-net state snapshots); experts-on-CPU inside the GPU graph (per-layer hand-off); gemma4; qwen4exp; gpt-oss.

## GPU (user 2026-12-01: CUDA and Vulkan both at once)
- One backend interface; weights uploaded once in their GGUF block layout; layers that don't fit in VRAM stay on
  the CPU (Strata-style split, chosen automatically from free VRAM; later re-balanced under load).
- CUDA: kernels in CUDA C -> PTX (nvcc in CI, PTX checked in so Windows builds need no toolkit); runtime through the
  NVIDIA driver API loaded at runtime (nvcuda.dll / libcuda.so), no SDK on the user's PC. No GPU in CI: speed and
  correctness runs on the user's RTX 3050 (short runs are OK there).
- Vulkan: GLSL compute -> SPIR-V; hand-written loader bindings; CI checks results on Mesa lavapipe (software Vulkan).
- First milestone: matrix products on the GPU (activations copied per product); then the whole layer on the GPU.

## Self-tuning and fallback (user 2026-12-01)
- `tessera tune` (built): Harness 2's idea applied to speed: try setups on this machine (threads for prompt and
  for generation, tokens per weight pass, batch), keep the fastest, remember per CPU + model, used automatically.
  Next knobs: kernel variants, CPU/GPU split, KV cache type, drafter choice for speculative decoding.
- Provider fallback (from magpie): one OpenAI/Anthropic/Ollama-compatible endpoint that serves locally and can
  fall back to another engine or a cloud plan when the local model is busy or too small.

## Speed features, in order of payoff (research 2-speed.md)
| # | Feature | CPU | GPU | Expected |
|---|---|---|---|---|
| 1 | Quantized decode kernels (decode is memory-bound) | AVX2/AVX-512 dot products | int4/int8, Marlin-style | biggest single-user win (Marlin ~3.9x kernel-level) |
| 2 | Prompt-lookup speculative decoding | yes | yes | free: no model, no VRAM |
| 3 | Draft-model / EAGLE-style speculative decoding | yes | yes | ~1.8-2.4x real use |
| 4 | Prefix cache (RAM + disk) | yes | yes | instant start for long chats |
| 5 | FlashAttention-2-style attention (FA3 is Hopper-only) | - | sm_86 | longer context, less VRAM |
| 6 | KV cache q8 (q4 per-model tested) | yes | yes | ~half KV memory, near-lossless at q8 |
| 7 | CPU/GPU attention split for offloaded KV (NEO / InfiniGen style) | yes | yes | NEO up to 7.5x throughput on small GPUs, less on big |
| 8 | Continuous batching + paged KV | yes | yes | many users at once |

## Speculative decoding family (user 2026-12-01: "dspark, dflash and mtp as well")
One verify engine (target model checks a block or tree of drafted tokens in one pass, exact-match acceptance, so
output is lossless), with plug-in drafters, picked automatically per model:
| Drafter | What it is | Reported (authors' own) | Needs |
|---|---|---|---|
| Prompt lookup / n-gram | copies matching text from the context | free | nothing |
| **MTP** | the model's own Multi-Token Prediction heads (DeepSeek V3/V4, Qwen, GLM...; GGUF `mtp-` sidecar or inside the base file) | the production baseline ("MTP-1") | heads shipped with the model |
| EAGLE-3 | small draft head on target features | ~1.8-2.4x real use | draft weights per model |
| **DFlash** | block-diffusion drafter: proposes a whole block in one pass, target features injected into draft K/V (arXiv 2602.06036, ICML 2026; DFlash 2 exists; in SGLang) | >6x lossless, up to 2.5x over EAGLE-3 | DFlash draft model per target |
| **DSpark** | DeepSeek + PKU: semi-autoregressive drafter (parallel backbone + small sequential head) and confidence-scheduled, load-aware verification (arXiv 2607.05147; deployed in DeepSeek-V4, released for V4 Flash/Pro) | +60-85% per-user speed vs MTP-1 at the same throughput | DSpark drafter per target |
Follow-ups to keep in view: DDTree / DForkTree (draft trees on DFlash), TreeSpark, ForeSpark (+1.77x over DSpark),
AdaSpark (online learning). Our extra: DSpark-style **load-aware scheduling** fits our "shared load" goal: draft more
when the GPU is idle, less when it is busy.
Build order: verify engine + prompt lookup, then MTP, then DFlash, then DSpark scheduling, then EAGLE-3.

**Speculative decoding + 1-bit quants (user 2026-12-01: "mtp etc with q1 quants"):**
- Drafters (MTP heads, DFlash/DSpark drafters, a draft model) can run at Q1/ternary (Q1_0, TQ1_0/TQ2_0, IQ1_S/M):
  tiny and fast, and since the verifier checks every token the OUTPUT STAYS LOSSLESS; low-bit drafts only lower
  the acceptance rate, which we measure per model and pick the best bits automatically.
- **Self-draft**: a Q1/Q2 copy of the SAME model drafts for its Q4/Q8 self (same tokenizer, closely aligned
  guesses); fits the small-PC angle: the Q1 drafter stays in VRAM while the big verifier streams from RAM/SSD/other
  devices, so the slow path runs once per accepted block instead of once per token.
- The verifier can also be low-bit when the user accepts the quality trade-off; then speculative decoding gives
  extra speed on top. Kernels: Q1_0 / TQ1_0 / IQ1 dot products on CPU (AVX2) and GPU.
- Measure: acceptance rate and tok/s per (drafter bits, verifier bits) pair; ship the table.

## Model formats and quants (research 3-moe-quant.md)
- **GGUF, all of it, newest included** (user 2026-12-01). Checked in ggml master today: the file version is still
  **3** (`GGUF_VERSION 3`); "new GGUF" = new things inside v3, which we support too:
  - newest tensor types: MXFP4 (39), NVFP4 (40), Q1_0 (41), Q2_0 (42), F8_E4M3 (43), TQ1_0/TQ2_0 (ternary),
    next to all older ones (F32/F16/BF16, Q4_0..Q8_K, K-quants, I-quants). Unknown future types: clear error, not a crash.
  - split files (`-00001-of-00003.gguf` shards) loaded as one model.
  - sidecar files: `mmproj-` (vision/audio projector) and **`mtp-` (Multi-Token Prediction draft heads)**: free
    speculative decoding for models that ship them, also when the MTP weights sit inside the base file.
  - big-endian files, all metadata types, embedded tokenizer + chat template.
  - FP8/FP4 types: load and run them everywhere (dequantize on the fly on CPU and sm_86); fast paths only where the
    hardware has them.
- First quant kernels: K-quants (Q4_K_M, Q5_K, Q6_K, Q8_0), then I-quants **IQ4_XS, IQ3_XXS/S/M**
  (3-bit: 3.2-3.6 bits per weight, ~0.2-0.6 perplexity worse than Q4_K_M, slower on x86 CPU).
- Then safetensors (FP16/BF16) from Hugging Face.
- No special FP8/FP4 kernels for the RTX 3050 (sm_86 has no fast path), but those files still load and run.
- **IQ3 family is a must** (user 2026-12-01: "i3q" = the IQ3 quant type): IQ3_XXS / IQ3_XS / IQ3_S / IQ3_M, and
  ik_llama.cpp's IQ3_K / IQ3_KS / IQ3_KT (trellis), which are being merged into mainline llama.cpp (PR #19726,
  status to check). Fast IQ3 kernels on CPU (where mainline is slow) and GPU are a place to beat llama.cpp.

## SSD fallback (automatic, research 3-moe-quant.md)
- When VRAM + RAM are too small and disk space is free: stream weights/experts from the SSD with direct I/O
  (FILE_FLAG_NO_BUFFERING / O_DIRECT) + IoRing / io_uring queues + our own expert cache, not plain mmap.
- Honest speeds: dense models from SSD are unusable (~0.4 tok/s for 8B at 2 GB/s). MoE models above ~50 GB with a
  good cache hit rate: ~1-3 tok/s (estimate). A 30B-A3B MoE fits in 64 GB RAM and never needs the SSD.

## Compatibility checklist (research 4-compat.md), build in this order
1. OpenAI `/v1/chat/completions` with SSE streaming, tools, `json_schema`.
2. `/v1/models`, `/v1/embeddings`.
3. Ollama `/api/tags`, `/api/show`, `/api/ps`, `/api/chat` + `/api/generate` (NDJSON), `/api/embed`.
4. Anthropic `/v1/messages` with SSE and `tool_use`.
5. Then `/api/pull`, `/api/create`, `/v1/responses`, llama.cpp `/props` `/slots` `/tokenize`, LM Studio v0/v1.
- Model folders to read: LM Studio `publisher/model/*.gguf`, Hugging Face cache `models--org--name/{blobs,snapshots,refs}`,
  Ollama blobs/manifests (layout from docs; no Ollama models on this PC to check against).
- Chat templates: Jinja in GGUF metadata / tokenizer_config.json. Sampling extras (top_k, min_p, repeat_penalty)
  accepted as extensions on the OpenAI API.

## Build order
1. **CPU core:** tensors, GGUF loader, tokenizer, Q4_K/Q8_0 math (AVX2), Llama + Qwen. Goal: same output as llama.cpp.
2. **CUDA:** matmul + attention kernels for sm_86. Goal: match llama.cpp tok/s on the RTX 3050.
3. **Server:** OpenAI + Ollama APIs, model manager, reads existing model folders.
4. **Speed:** speculative decoding (prompt lookup, MTP, DFlash, DSpark scheduling, EAGLE-3), prefix cache, KV q8, batching.
5. **Small PCs:** automatic CPU/GPU/SSD placement, MoE expert cache, runtime re-balancing under shared load.
6. **Device pooling:** one model over several machines (LAN / Tailscale), drafter on the weak one.
7. **More:** Anthropic + LM Studio APIs, more models (Gemma, Mistral, DeepSeek MoE), Vulkan, Metal, release.

## Rules for this project
- Nothing builds on the PC: builds and tests run on the server / CI. GPU speed tests run on the PC (that's running,
  not building), short and on purpose.
- Every speed claim gets a benchmark against llama.cpp on the same machine, same model, same quant.
- Open source, MIT OR Apache-2.0.

