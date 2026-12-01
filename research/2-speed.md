# Speed techniques for a from-scratch Rust LLM engine (RTX 3050 4 GB laptop, Ryzen 7 5800H, 64 GB RAM)

Scope note: this is a partial search. Figures marked [searched] came from the search results listed in Sources and are the papers' or vendors' own numbers unless noted. Items marked [unverified] come from background knowledge and were not checked in this session.

## 1. Speculative decoding
- **How:** a cheap drafter proposes k tokens; the target model verifies them in one forward pass; accepted tokens are kept. Output distribution is unchanged for sampling-based verification.
- **Variants:** draft model (separate small model); EAGLE-1/2/3 (feature-level drafter reusing target hidden states; EAGLE-3 trains on test-time-style rollouts) [searched]; Medusa (extra decoding heads) [unverified]; lookahead decoding (Jacobi iteration, no drafter) [unverified]; n-gram / prompt-lookup (copies spans from the prompt; zero training, big wins on summarisation/code editing) [unverified]; layer-skip self-speculation [unverified].
- **Measured:** EAGLE-3 paper: up to 6.5x over vanilla decoding in research settings; about 1.4x over EAGLE-2 [searched]. SGLang v0.4.4 batch 1: about 373 vs 158 tok/s (about 2.4x), per a secondary summary [searched]. vLLM study: about 1.8–2.0x end-to-end for AngelSlim-trained EAGLE-style heads [searched]; gains shrink as batch size grows [searched].
- **Cost:** EAGLE heads need training per target model (hours on a server GPU; do not train on the PC per the user's rule). Prompt-lookup costs nothing and is the first thing to build.
- **Engines:** llama.cpp (draft model, n-gram/lookup modes) [unverified]; vLLM and SGLang (EAGLE, Medusa, lookahead) [searched via EAGLE-3 sources].
- **Fit for 4 GB:** a draft model must fit beside the target. Prompt-lookup needs no VRAM.

## 2. Continuous batching, PagedAttention, chunked prefill
- **How:** paged KV blocks remove fragmentation; continuous batching admits requests each step; chunked prefill splits long prompts so decode is not stalled.
- **Speedup:** mostly throughput under concurrency; single-user gain is small [unverified]. Chunked prefill mainly lowers time-to-first-token for other requests [unverified].
- **Cost:** medium. Needs a block allocator and a scheduler.
- **Engines:** vLLM (PagedAttention), SGLang, llama.cpp (parallel slots, unified KV) [unverified].

## 3. Prefix / prompt caching
- **How:** reuse KV for shared prefixes (RadixAttention in SGLang stores them in a radix tree) [unverified]. Disk or CPU tiers hold KV beyond VRAM.
- **Measured:** LMCache paper: up to 15x throughput on multi-round Q&A with vLLM; secondary review 3.7–6.8x TTFT on multi-round chat, cache hits only [searched]. NFS tier: 59% TTFT cut at 24k context, 9% worse at 8k [searched, a single community post].
- **Single-user value:** high for chat with a long fixed system prompt or re-sent history; zero for first-turn prompts.
- **Cost:** low for in-memory prefix reuse; medium for a disk tier.
- **Engines:** llama.cpp (prompt cache / slot save-restore) [unverified]; SGLang (RadixAttention); vLLM (prefix caching, KV connectors); LMCache as a layer [searched].

## 4. FlashAttention, FlashDecoding, split-K
- **How:** tiled attention with online softmax avoids materialising the score matrix. FlashDecoding splits the KV length across thread blocks to fill the GPU during single-token decode [unverified].
- **Measured:** FA3 reports 1.5–2.0x over FA2 forward on H100 (FP16, up to 740 TFLOP/s) [searched].
- **sm_86 (3050):** FA2 supports Ampere incl. RTX 3090 / sm_86-class parts [searched]. FA3 is built for Hopper (WGMMA, TMA, FP8) and the search did not show Ampere support, so do not plan on FA3 here [searched, sm_86 not explicitly confirmed].
- **Single-user decode:** for short contexts the attention cost is small; split-K/FlashDecoding matters once context is several thousand tokens [unverified].
- **Cost:** a custom attention kernel for sm_86 in CUDA or PTX is hard; start from FA2-style code.

## 5. CUDA graphs, kernel fusion, quantized decode matmul, Marlin
- **Decode is memory-bound:** each token reads all weights. Time per token is roughly weight bytes / bandwidth. A 4-bit model is about 4x fewer bytes than FP16 [unverified arithmetic].
- **Marlin:** FP16xINT4 kernel, about 3.9x vs FP16 at batch up to 16–32 on A10; up to 2.8x end-to-end in vLLM at batch 16 [searched]. Independent competitor paper: Marlin loses up to 20% at batch 64 [searched].
- **CUDA graphs:** remove per-kernel launch overhead; matters most for small models or many small kernels [unverified].
- **Fusion:** fuse norm, RoPE, residual, and dequant-matmul to cut memory trips [unverified].
- **Cost:** Marlin-style kernels are high effort; a simple int4 GEMV for batch 1 is medium.
- **Fit for 4 GB:** a 4-bit 7B model (about 4 GB) does not fit with KV and overhead. Plan for 3–4B at 4-bit, or split layers to RAM.

## 6. KV cache quantization (q8 / q4)
- **q8_0:** close to lossless in several community tests (Qwen KL below 0.04; Gemma more sensitive, KL 0.108–0.377) [searched].
- **q4_0:** mixed. One test found very low output similarity; another found BLEU 1.000 on a hybrid model where only 8 of 32 layers use full attention [searched].
- **No official llama.cpp perplexity table** for q8 vs q4 with flash attention was found [searched gap].
- **Gain:** halves or quarters KV memory, so longer context fits and more KV stays on GPU. Decode speed gain is small unless KV reads dominate.
- **Cost:** low for q8; validate per model.

## 7. CPU decode (AVX2 / AVX-512, threading, NUMA)
- **Bandwidth ceiling:** the 5800H with dual-channel DDR4 is roughly 50 GB/s (computed from DDR4-3200) [unverified]. A 4-bit 7B model (about 4 GB read per token) gives an upper bound of about 10 tok/s before overhead [computed].
- **Why llama.cpp CPU is fast:** quantized dot products in SIMD (AVX2 `maddubs`/`dpbusd`), cache-blocked GEMM, one thread per core with pinned work, and no NUMA issues on a single-socket laptop [unverified].
- **ik_llama.cpp:** claims 150–350% faster prompt processing on AVX2/NEON from IQK kernels; about 1.9x faster MoE inference per secondary report; fused MoE FFN kernels; results vary and can be slower than mainline; prompt processing gains are larger than decode gains [searched, mostly self-reported].
- **Engine plan:** write AVX2 int8 kernels first (AVX-512 is absent on the 5800H); benchmark threads = physical cores (8) [unverified].

## 8. Hybrid CPU+GPU and context chunking (dedicated section, per coordinator request)

### 8a. Results by technique, CPU-only vs GPU vs both
| Technique | CPU-only gain | GPU gain | Notes |
|---|---|---|---|
| Prompt lookup | small to large (no VRAM) | large on repetitive text | Works in both; cheapest first step |
| EAGLE / draft model | verification costs compute | 1.8–2.4x batch 1 (searched) | GPU wins; CPU verify slow |
| Quantized kernels | key for CPU speed | Marlin-class up to ~3.9x kernel | Separate kernel per backend |
| KV q8 | less RAM | less VRAM | Both |
| Prefix cache | fast if RAM tier | fast if VRAM | Biggest for chat |

### 8b. Measured hybrid systems
- **NEO (MLSys 2025):** offloads part of decode attention and KV to host CPU, with asymmetric GPU-CPU pipelining and load-aware scheduling. Up to 7.5x (T4), 26% (A10G), 14% (H100) throughput at similar latency; 79% on A10G with a stronger CPU [searched]. This is the closest match to "chunk attention between CPU and GPU under load."
- **FastDecode:** puts all KV and attention on remote CPUs, sending activations over the network; CPU becomes a bottleneck [searched].
- **InfiniGen (OSDI 2024):** predicts next-layer attention and prefetches only needed KV from CPU memory; up to 3.00x over prior KV management [searched].
- **FlexGen:** GPU/CPU/disk offload with scheduling, 4-bit cache; gains come from larger batches, not per-token attention [searched].
- **PowerInfer:** hot neurons on GPU, cold on CPU, predicted per token; up to 11.69x over llama.cpp (peak) on RTX 4090, average about 7.2x in SOSP slides; baseline was an older llama.cpp [searched, self-reported].
- **LMCache / vLLM KV offload:** CPU and disk tiers for prefix KV; see section 3 [searched].
- **KVPR:** recompute part of KV on GPU while transferring the rest from CPU, asynchronously [searched, ACL Findings 2025].
- **DualPace (arXiv 2610.33501):** decoupled scheduling and cooperative GPU-CPU decode; argues NEO-style admission gates limit host KV use [searched].

### 8c. Adaptive scheduling under shared load
- **Idea:** measure GPU utilisation and free VRAM every few steps; move layers or KV blocks between GPU and RAM when a game or another process takes VRAM; shrink batch and chunk size when the GPU is contended [unverified design; NEO's load-aware scheduler is the closest published precedent].
- **Chunking:** prefill in fixed chunks (for example 512 tokens) so the scheduler can yield to other work; KV blocks paged between VRAM and RAM with pinned memory and async copies over PCIe 3.0 x8 on this laptop [unverified].
- **Risk:** PCIe and RAM bandwidth are shared; on this machine the DDR4 ceiling (about 50 GB/s) is far below VRAM bandwidth, so offloaded attention is slow per token but can raise batch size [computed].
- **Build plan:** start with a fixed split (layers on GPU, rest on CPU, KV in VRAM up to a budget), then add a monitor that re-splits on pressure. Do not claim NEO-level gains without measuring on this laptop.

## Ranked list: what to implement first (single user, 4–12 GB consumer GPU)
1. **Quantized weights with fast batch-1 GPU and CPU kernels** (int4 GEMV on GPU, AVX2 int8 on CPU). Decode is memory-bound; this is the biggest single gain and the base for everything else.
2. **Prompt-lookup (n-gram) speculative decoding.** No VRAM, no training, large wins on edit/summary/code tasks.
3. **Prefix/prompt KV caching** in RAM (and optionally disk). Large TTFT gains for chat.
4. **CUDA graphs and fusion** to remove launch overhead; cheap once kernels exist.
5. **q8 KV cache**, then q4 only after per-model validation.
6. **Layer-split hybrid (GPU layers + CPU layers) with a fixed budget,** then adaptive re-split (NEO/PowerInfer-style) under shared load.
7. **Draft-model or EAGLE-style speculation,** only if training on a server is accepted.
8. **FlashAttention-2-style attention with split-K for long context.** FA3 is out of reach on sm_86.
9. **Continuous batching and paged KV.** Only for multi-user serving; low value for one user.

## Sources
- EAGLE-3 paper: https://arxiv.org/html/2503.01840v3
- AngelSlim toolkit (vLLM speedups): https://arxiv.org/pdf/2602.21233
- Systematic SD study (vLLM): https://arxiv.org/html/2601.11580
- LMSYS EAGLE-3 on Vertex (SGLang): https://lmsys.org/blog/2025-12-01-eagle3-vertex/
- ik_llama.cpp features (DeepWiki): https://deepwiki.com/ikawrakow/ik_llama.cpp/1.1-key-features-and-performance-improvements
- Hugging Face MoE CPU/GPU guide: https://huggingface.co/blog/Doctor-Shotgun/llamacpp-moe-offload-guide
- Marlin paper: https://arxiv.org/html/2408.11743v1
- Marlin (Red Hat overview): https://developers.redhat.com/articles/2024/04/17/how-marlin-pushes-boundaries-mixed-precision-llm-inference
- LMDeploy TurboMind (competitor comparison): https://arxiv.org/pdf/2508.15601
- FlashAttention-3 paper: https://arxiv.org/pdf/2407.08608.pdf
- FlashAttention-3 (Together AI): https://together.ai/blog/flashattention-3
- KV cache quantization (Gemma/Qwen KL study): https://localbench.substack.com/p/kv-cache-quantization-benchmark
- KV cache quantization (community): https://dev.to/kenimo49/kv-cache-quantization-i-stretched-qwen-35bs-context-8x-on-12gb-vram-2o8j
- KV-quant vs recall: https://sanmai.github.io/slop/2026/06/10/kv-quant-recall-report.html
- NEO (MLSys 2025): https://mlsys.org/virtual/2025/3346 and https://arxiv.org/abs/2411.01142
- NEO code: https://github.com/NEO-MLSys25/NEO
- FastDecode: https://arxiv.org/pdf/2403.11421.pdf
- DualPace: https://arxiv.org/pdf/2610.33501
- PowerInfer (arXiv): https://arxiv.org/html/2312.12456v2
- PowerInfer SOSP 2024 slides: https://ipads.se.sjtu.edu.cn/_media/talk/sosp2024_powerinfer_slides.pdf
- InfiniGen (OSDI 2024): https://arxiv.org/pdf/2406.19707
- FlexGen: https://arxiv.org/pdf/2303.06865.pdf
- INF2 near-storage: https://arxiv.org/html/2502.09921v1
- KVPR: https://arxiv.org/html/2411.17089v2
- LMCache paper: https://arxiv.org/pdf/2510.09665
- py-kvcache disk study: https://arxiv.org/pdf/2609.11744
- vLLM KV offloading connector: https://vllm.ai/blog/2026-01-08-kv-offloading-connector
- NetApp NFS KV offload post: https://community.netapp.com/community/discussion/468427/what-kv-cache-offload-to-ordinary-nfs-is-actually-worth

Not searched (background knowledge only, verify before relying on): Medusa, lookahead decoding, RadixAttention details, FlashDecoding paper, CUDA graph gains, llama.cpp threading and NUMA details, DDR4 bandwidth arithmetic.
