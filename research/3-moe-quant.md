# MoE offloading and quantization research (as of 2026-12-01)

Scope: web research only. Nothing was installed or built. Claims marked **[unverified]** come from search snippets or secondary blogs and were not checked against the primary source. Target: RTX 3050 laptop (GA107, sm_86, 4 GB VRAM), 64 GB RAM, NVMe.

## Part A: MoE offloading

### A1. What the systems actually do

- **Strata (stratallm.org):** Not found. The only "Strata" paper in the search results is **Strata (OSDI 2026, arXiv 2508.18572)**, a hierarchical KV-cache system across GPU HBM, CPU RAM and SSD for long-context serving, built on SGLang. It is not an expert-offload system. Reported gains are TTFT (up to 5x vs vLLM+LMCache), not decode speed. Treat any "Strata expert tier" claim as unverified until stratallm.org is checked directly. The closest expert-tier work is the SGLang "SSD Expert Pack" post (GPU cache for the active working set, cold routed experts on NVMe). StrataFlux (arXiv 2611.08363, "memory-hierarchy-native low-bit inference") appeared in search but was not examined.
- **KTransformers (SOSP'25, kvcache-ai):** Hybrid engine. Attention and shared layers run on GPU, routed experts run on CPU with hand-written kernels. Kernel choice depends on arithmetic intensity: AMX (Intel) for prefill, AVX-512 for decode, AVX2/llamafile fallback. The paper says generic AVX-512 leaves AMX underused and that vendor AMX kernels reach about 7% of peak. "Expert Deferral" overlaps CPU expert work with GPU attention; the paper says it raises CPU utilization from below 75% to near 100%. Baseline on DeepSeek-V3/R1 (A100 + 2 Xeons) was about 4.7 tok/s decode with GPU utilization below 30%, which is the problem they fix. Reported consumer-ish figures: about 65 to 101 tok/s on Qwen3-Next-80B with four RTX 4090s and a Xeon, depending on GPU expert ratio (secondary table, **[unverified]**). Marlin appears on the GPU side (FP8 experts), not in the CPU path.
- **PowerInfer (v1, SOSP'24):** Hot/cold neuron split. Hot neurons are pinned on GPU, cold ones computed on CPU, so PCIe transfers are avoided. Abstract reports average 13.20 tok/s and peak 29.08 tok/s on one RTX 4090 across models, up to 11.69x over llama.cpp. The body reports 8.32 tok/s average (16.06 peak) for FP16 on a PC-High 4090. The 13.20 figure is for quantized models. Note this is dense-model neuron sparsity, not expert routing.
- **PowerInfer-2 (phones):** Neuron-cluster offloading from flash. TurboSparse-Mixtral-47B at 11.68 tok/s on a OnePlus 12 (21.2x llama.cpp), and a second passage gives 9.96 tok/s **[unverified which config]**. Limited to 7 GB memory gives 2.13 tok/s. Shows the I/O-bound regime: for Bamboo-7B, 76.7% of LLMFlash time is I/O versus 13.7% for PowerInfer-2. No explicit expert-paging mechanism in the snippets.
- **llama.cpp `-ot exps=CPU` / `--n-cpu-moe`:** Keeps routed expert tensors in system RAM, attention and dense layers on GPU. Community numbers:
  - Qwen3-35B-A3B on 12 GB VRAM: `--n-cpu-moe` 8 to 30 took decode from 17 to 34 tok/s.
  - RTX 4090 with a newer expert cache (`--moe-cache-mib 15000`): 34.8 to 64.4 tok/s decode, but prompt processing fell from 440 to 321 tok/s.
  - RTX 5090, PR author's run: `--cpu-moe` 67.8 tok/s versus 30.8 for default fit.
  - Trade-off: prompt processing suffers when experts are on CPU, because batched prefill moves CPU-assigned weights to GPU above a batch threshold (`GGML_OP_OFFLOAD_MIN_BATCH`) **[unverified detail]**.
- **Expert caching research (2025-2026):**
  - arXiv 2511.05814: expert activation is uneven; an LFU variant beats LRU; speculative preloading tested.
  - FlashMoE (arXiv 2601.17063): learned cache policy mixing recency and frequency; claims up to 51% higher hit rate than LRU/LFU and up to 2.6x speedup **[unverified, self-reported]**.
  - SpecMD (arXiv 2602.03921): benchmark of speculative prefetch plus caching policies; argues expert access breaks LRU/LFU temporal-locality assumptions; proposes "Least-Stale" eviction.
  - ExpertFlow (arXiv 2410.17954): routing-path predictor (claimed up to 95% accuracy) plus cache (claimed 91.96% hit ratio) **[unverified, self-reported]**.
  - Consensus: LRU is weak for MoE; routing-aware prediction plus prefetch helps. Energy caveat: arXiv 2508.06978 finds SSD offload of expert weights greatly increases energy per token versus CPU RAM or HBM.

### A2. Limits

- **PCIe:** PCIe 4.0 x8 on a laptop 3050 gives roughly 12-14 GB/s theoretical, less in practice **[from general knowledge, unverified here]**. Moving expert weights to GPU per token is usually slower than just running them on CPU, which is why KTransformers and llama.cpp keep experts on CPU and only move activations.
- **SSD:** NVMe sequential reads of 3-7 GB/s, but random 4-64 KB expert reads are far slower. Each token reads k experts per layer (for example 8 of 128 in Qwen-class MoE). Cache hit rate decides everything.
- **Router predictability:** Top-k routing is data-dependent; the cache papers above show uneven, non-LRU-friendly access. Speculative prefetch accuracy is the key number to measure.
- **Memory bandwidth on CPU:** Decode of experts on CPU is bound by RAM bandwidth (dual-channel DDR5 around 60-90 GB/s **[general knowledge]**). This sets the ceiling for CPU-side expert decode.

### A3. Dynamic CPU/GPU placement and concurrent work

- llama.cpp `--fit` (recent builds) probes free device memory and picks layers for GPU **[unverified against upstream]**. `-fit off` disables it. Placement is static for the session. A newer per-token expert cache (`--moe-cache-mib`) is the closest to runtime adaptation **[unverified, fork/PR]**.
- KTransformers overlaps CPU expert work with GPU attention (Expert Deferral), which is the concurrency model we need.
- PowerInfer does concurrent hot (GPU) and cold (CPU) neuron compute.
- No system found adapts placement to a game using the GPU or to other requests at runtime. This is a gap we could fill: a scheduler that re-splits layers/experts by measured free VRAM and GPU utilization.

### A4. Suggested measures for our engine
- Keep attention + shared experts on GPU, routed experts on CPU, with an LFU/recency hybrid expert cache in VRAM (size from free VRAM).
- Prefetch the next layer's experts from router output of the previous layer (cheap predictor).
- Batch prefill on GPU, decode experts on CPU.

## Part B: Quantization formats

Bits per weight (bpw), quality and kernel notes. Perplexity values are from secondary sources unless stated; measure on WikiText-2 with `llama-perplexity` before trusting.

| Format | bpw (approx.) | Quality note | GPU decode | CPU decode | Kernel difficulty |
|---|---|---|---|---|---|
| GGUF Q4_K_M | ~4.89 (mintlify docs) | ~+0.18 PPL on Llama-3.1-8B; "<3%" per llama.cpp docs **[unverified]** | Good (mmq/dp4a) | Good, mature AVX2/AVX-512/NEON | Medium; baseline to beat |
| GGUF Q8_0 | ~8.5 | near-lossless | Fast | Fast | Low |
| I-quants IQ2/IQ3/IQ4_XS (importance matrix) | ~2.1-4.3 | Much better than K-quants below 4 bpw per ik_llama discussion | Slower (lookup tables) | Slower on CPU | High (codebook lookups) |
| ik_llama.cpp IQ_K / IQ_KT (trellis) | IQ2_K to IQ5_K; IQ1_KT 1.75 bpw, IQ4_KT 4 | Non-linear mapping; trellis family from QTIP-style encoding; no independent PPL table found | ik fork, CPU-focused | CPU-optimized (fork's main target) | High |
| QTIP (arXiv 2406.11235) | 2-3 bpw | Llama 2-bit WikiText2 PPL ~7.21 vs fp16 6.17 in a third-party table **[unverified]** | Needs decode kernel (codebook via compute) | Hard | High |
| EXL2 | 2-8 mixed (per layer) | Good at 3-4 bpw; mixed-bpw by target avg | Fast on CUDA (ExLlama kernels) | Not a target | Medium-high |
| EXL3 | target avg bpw, trellis/QTIP-like | Plots in exllamav3 doc/exl3.md; values not retrieved | Fast on CUDA, Ampere+ | Not a target | High |
| AWQ | 4 (group 128) | Roughly same as GPTQ/HQQ at 4-bit (HQQ blog table: AWQ g64 5.28 vs HQQ g64 5.30 on Llama-2 PPL column) | Fused dequant GEMM, fast | Weak | Medium |
| GPTQ | 2-8 | Similar to AWQ at 4-bit; worse at 3-bit | Triton/CUDA kernels | Weak | Medium |
| HQQ | 2-8, calibration-free | Quantization in minutes (vs GPTQ on 70B) | Uses existing Marlin/Triton/CUTLASS kernels | Weak | Low-medium |
| BitNet b1.58 (ternary) | 1.58 | Native-trained 2B4T model; quality needs native training, not post-hoc | Not a GPU target | bitnet.cpp: 1.37-5.07x speedup on ARM, 2.37-6.17x on x86 (Microsoft summary, **[unverified]**) | Medium on CPU; needs BitNet-trained model |
| FP8 (E4M3) | 8 | near-lossless | Needs sm_89+ (Ada) or sm_90 tensor cores | Not applicable | Medium |
| MXFP4 / NVFP4 | 4.25 / ~4.5 | NVFP4 aims near-FP8 quality **[unverified]** | Needs Blackwell (sm_100/sm_120) tensor cores; llama.cpp merged generic NVFP4 MMQ (PR #21074), Blackwell MMA path followed | None | High |

Notes on hardware: the RTX 3050 laptop is Ampere (sm_86). It has no FP8 or FP4 tensor cores **[from architecture knowledge, unverified here]**. So FP8/FP4 give no GPU speedup on our target; they only matter for later hardware. INT4/INT8 tensor-core paths and Marlin-style W4A16 kernels are what work on sm_86.

### B1. GGUF file layout (essentials)

- Official spec: ggml repo `docs/gguf.md` (see Sources).
- Header: magic `GGUF`, version (3 current), tensor count, metadata KV count; little-endian; version 3 added big-endian support **[secondary]**.
- Metadata KV block: typed key-value pairs (strings, arrays, integers, floats).
- Tensor info block: name, number of dims, shape, ggml type id, offset into the data section.
- Padding to alignment; default alignment 32 bytes, overridable by `general.alignment`. Tensor data starts at aligned offsets.
- Tensor data: raw block-quantized bytes, memory-mapped in practice.
- Field-type details (tensor name length limit, KV count width) disagree between secondary sources; check the official spec.

### B2. 3-bit family (requested in detail)

| Type | bpw (approx.) | Perplexity vs Q4_K_M | CPU / GPU speed | Source quality |
|---|---|---|---|---|
| GGUF IQ3_XXS | ~3.21 | worst of IQ3s; ~8.20 vs Q4_K_M 7.57 on a 7B-class table (PPL column, not labelled as WikiText-2 in snippet) | Slower than Q4_K_M on x86 CPU per Gist comment | gist + beebopkim benchmark (unverified columns) |
| GGUF IQ3_S | ~3.52 | ~7.79 vs 7.57 | "much slower than Q5_K_M on x86 CPU" (single comment) | same |
| GGUF IQ3_M | ~3.63 | ~7.77 vs 7.57 | ~47 tok/s generation on M1 Max (Metal, not CPU/CUDA) | same |
| ik_llama.cpp IQ3_K / IQ3_KS | ~3-3.5 (not confirmed) | no independent table found; anecdotal "as good as Q4_K" on DeepSeek, not on Qwen3 MoE | ik fork, CPU-targeted; numbers not found | HF discussion (anecdotal) |
| ik_llama.cpp IQ3_KT (trellis) | ~3 (not confirmed) | not found | not found | README only |
| ITQ3_S (arXiv 2603.27914, Mar 2026, single author) | 3 (ternary-coded after FWHT rotation) | "competitive with FP16"; third-party WikiText-2 PPL 6.52 for the Llama-class model tested; llama.cpp IQ3_S without rotation shows 0.89 gap to FP16 on LLaMA-3 8B (per summary) | Claims >1.5x throughput vs 4-bit on RTX 5090; CUDA MMQ + DP4A kernel | Unreviewed preprint; **unverified** |
| "i3q" | n/a | No format by that name found in 2026 search results. Closest real name is ITQ3_S above. | n/a | Not found |

Reading: at 3 bpw the GGUF IQ3 family gives roughly 3.2-3.6 bpw for about 0.2-0.3 PPL worse than Q4_K_M at 4.8-4.9 bpw in the snippets. IQ3 files are smaller, but on CPU they tend to decode slower than Q4_K_M because of the codebook lookups. Only Q4_K_M / IQ4_NL are recommended for CPU decode speed in the sources. For a 4 GB GPU the choice is about fitting the expert pool in RAM, so IQ3 helps only when RAM or VRAM is the binding limit. Measure with `llama-bench` on our target hardware.

### B3. Why the 3-bit family matters for us

- Size effect (our estimate from bpw, not measured): IQ3_M at 3.63 bpw vs Q4_K_M at 4.83 bpw is about 25% smaller. For a 30B-class MoE (~18 GB at Q4_K_M) that is roughly 4-5 GB less expert data, which matters for the VRAM expert cache and the RAM tier. The CPU decode cost is unmeasured.

## C. Streaming weights from SSD when the model does not fit (requested)

### C1. Engines and papers

- **LLM in a Flash (Apple, arXiv 2312.11514):** Keeps weights on flash, uses "windowing" (reuse neurons active in recent tokens) and row-column bundling (contiguous larger reads). Reports models up to 2x DRAM size; speedups over naive loading 4-5x on CPU and 20-25x on GPU in the v1 abstract. v3 snippet gives 4x/7x/20x for CPU/Metal/NVIDIA. Figures differ across versions; check PDF.
- **FlexGen (ICML 2023, arXiv 2303.06865):** Offload-scheduler for weights, KV cache and activations across GPU, CPU RAM and disk, single GPU (T4). Headline: 1 token/s for OPT-175B-class with large effective batch, and 100x higher max throughput than prior offloading. Throughput-oriented (batching), not latency. Disk tier numbers not in snippets.
- **PowerInfer-2 (arXiv 2406.06282):** Flash-resident neuron clusters with a cache; 11.68 tok/s on a phone for TurboSparse-Mixtral-47B (21.2x llama.cpp). Limited memory (7 GB): 2.13 tok/s **[unverified config]**. Mobile flash, not NVMe.
- **llama.cpp mmap (default):** Model file is mmap'd; pages fault in from SSD and sit in the OS page cache. Works for any model size but page-outs thrash under pressure. Community reports: GPT-OSS-120B ~4.5 tok/s on 24 GB MacBook; a 64 GB NVMe machine reached ~8 tok/s on a DeepSeek-class MoE (blog, **[unverified]**). A Jetson Orin Nano (8 GB) streaming a 22 GiB Qwen MoE from SSD reported ~3 tok/s (single report).
- **Strata (OSDI 2026):** KV cache, not weights (see A1).
- **SSD energy caveat:** arXiv 2508.06978 finds SSD expert offload costs about 4.9x energy per token vs HBM for DeepSeek-R1 (and 3.1x vs CPU memory).

### C2. Mechanics: mmap vs direct I/O

- **mmap:** Simplest. Kernel page cache does prefetch (readahead) and eviction. Downsides: page faults stall the decode thread, no control over ordering, and eviction is by the OS (LRU-ish), which is the wrong policy for experts. llama.cpp discussions note mmap can page-thrash when the model exceeds RAM.
- **Direct I/O:** Linux `O_DIRECT`; Windows `FILE_FLAG_NO_BUFFERING` (sector-aligned, sector-multiple buffers). We control the cache, the queue depth and the prefetch order. Needed for a custom expert cache. Costs: we must align reads (weights stored in aligned blocks; the GGUF default alignment of 32 bytes is too small for direct I/O, so align to 4 KiB or more at pack time).
- **Async queue:** Linux io_uring is the standard. On Windows, IoRing is the native analogue (search returned the Windows internals and veltzer comparisons); Microsoft's new NVMe driver for Windows 11 25H2 / Server 2025 is built on IoRing but is preview and not default (secondary report, **[unverified]**). Overlapped I/O (`ReadFile` with `OVERLAPPED` on `NO_BUFFERING` handles) is the safe, well-supported fallback.
- **DirectStorage:** GPU-side decompression API (GDeflate). Useful for compressed weights on DirectX 12 games; not an LLM weight-streaming API. No LLM project using it was found. Official docs: Microsoft DirectStorage overview.
- **GPUDirect Storage:** NVIDIA's NVMe-to-GPU DMA path, Linux-only in practice. Not available on our Windows laptop.

### C3. Bandwidth budget (our calculation, not measured)

Per-token bytes that must come from SSD = active weights not resident in RAM/VRAM. Decode rate ~= SSD_effective_BW / bytes_per_token.

Assumptions: NVMe sequential ~3-7 GB/s (typical Gen4/Gen3 consumer drives, general knowledge); effective for expert-sized random reads ~1-2 GB/s with queue depth; Q4_K_M ~4.9 bpw.

| Model | Active bytes/token (Q4_K_M) | If all streamed from SSD at 2 GB/s effective | Notes |
|---|---|---|---|
| Dense 8B | ~4.9 GB (every layer every token) | ~0.4 tok/s | Dense streaming cannot be cached per token; the whole model is read each token. |
| Dense 70B | ~42 GB | ~0.05 tok/s | Not practical. |
| MoE 30B-A3B (3B active) | ~1.8 GB | ~1.1 tok/s without cache; ~2-4x better with 70-90% expert hit rate in RAM/VRAM | Fits in 64 GB RAM already, so SSD streaming is not needed here. |
| MoE ~200B (say 20B active) | ~12 GB | ~0.2 tok/s without cache; 1-3 tok/s only with high hit rate | Model exceeds RAM; this is where SSD matters. |

Result: with 64 GB RAM, models up to about 50 GB resident never need SSD for decode; the SSD tier matters only for models above that, and for those, MoE with a high expert hit rate is the only way to reach a usable 1-3 tok/s. Dense models are bandwidth-infeasible from SSD beyond ~8B. Prefill of a long prompt needs all experts, so prefill from SSD is slow regardless.

### C4. Design for automatic fallback (recommendation)

1. Pack weights at load time into an engine format with 4 KiB-aligned expert blocks (GGUF default 32-byte alignment is not enough for direct I/O).
2. Tiers: VRAM (attention + shared + hot experts) -> RAM (all experts if they fit) -> SSD (direct I/O, io_uring or IoRing, overlapped Windows reads as fallback).
3. Prefetch next layer's experts from current router output, issued before the current layer's compute finishes; cap in-flight reads at queue depth to saturate the drive.
4. Choose tier at startup by measuring free VRAM, free RAM, free disk space and disk speed, with no user setup; report the expected tok/s before the first token.
5. Never mmap the expert pool for the SSD tier; mmap only for the resident tier.

## Recommendations

1. **Must support first (to load existing GGUF files people have):** GGUF parser (v3, alignment, KV), then block formats Q4_0, Q4_K, Q5_K, Q6_K, Q8_0 (covers most "Q4_K_M" and "Q5_K_M" files, which mix Q4_K/Q6_K), then the I-quants IQ4_XS/IQ3_XXS/IQ2_XXS for importance-matrix files. Dequant-on-the-fly matmul on CPU (AVX2/AVX-512) and CUDA (dp4a/mmq path) first.
2. **Edge candidate:** Runtime-adaptive MoE placement plus CPU/GPU concurrent expert execution, with a cache that is learned from routing statistics (LFU/recency hybrid, prefetch from previous layer's router). None of the surveyed systems adapts to a shared GPU at runtime, and the caching literature shows LRU is weak. This is likely a better edge than any single new quant format.
3. **Quant to add on our own kernels:** a 4-bit W4A16 format with per-group scales that the same kernel serves on CPU (AVX-512 VNNI or AVX2) and on sm_86 CUDA, so one weight file serves both paths. Keep K-quants as the compatibility path. Do not invest in FP8/FP4 for this GPU.
4. **Skip for now:** BitNet ternary (needs a model trained for it) and EXL3 (CUDA-only, high kernel complexity).

## Sources

- stratallm.org: not found in search (no URL)
- SGLang SSD Expert Pack blog: https://lmsys.org/blog/2026-08-29-sglang-ssd-expert-pack/
- SSD offloading energy study (arXiv 2508.06978): https://arxiv.org/abs/2508.06978
- FluxMoE (arXiv 2604.02715): https://arxiv.org/html/2604.02715
- KTransformers SOSP'25 paper: https://madsys.cs.tsinghua.edu.cn/publication/ktransformers-unleashing-the-full-potential-of-cpu/gpu-hybrid-inference-for-moe-models/SOSP25-chen.pdf
- KTransformers project page: https://madsys.cs.tsinghua.edu.cn/publication/ktransformers-unleashing-the-full-potential-of-cpu/gpu-hybrid-inference-for-moe-models/
- KTransformers kt-kernel README: https://raw.githubusercontent.com/kvcache-ai/ktransformers/main/kt-kernel/README.md
- KTransformers releases: https://github.com/kvcache-ai/ktransformers/releases
- LMSYS KTransformers blog: https://lmsys.org/blog/2025-10-22-KTransformers
- PowerInfer (arXiv 2312.12456): https://arxiv.org/abs/2312.12456
- PowerInfer-2 (arXiv 2406.06282): https://arxiv.org/html/2406.06282v3
- llama.cpp MoE offload guide (HF): https://huggingface.co/blog/Doctor-Shotgun/llamacpp-moe-offload-guide
- llama.cpp --n-cpu-moe vs MoE cache (secondary): https://www.developersdigest.tech/blog/llama-cpp-moe-offload-n-cpu-moe-vs-moe-cache-2026
- llama.cpp PR 26563 (expert cache): https://github.com/ggml-org/llama.cpp/pull/26563
- Fit / auto placement discussion #18049: https://gh.r-mj.com/ggml-org/llama.cpp/discussions/18049
- Caching and prefetching in MoE offloading (arXiv 2511.05814): https://arxiv.org/abs/2511.05814
- FlashMoE (arXiv 2601.17063): https://arxiv.org/abs/2601.17063v1
- SpecMD (arXiv 2602.03921): https://arxiv.org/abs/2602.03921
- ExpertFlow (arXiv 2410.17954): https://arxiv.org/abs/2410.17954
- ik_llama.cpp new quants discussion #8: https://github.com/ikawrakow/ik_llama.cpp/discussions/8
- ik_llama.cpp discussion #288: https://github.com/ikawrakow/ik_llama.cpp/discussions/288
- QTIP (arXiv 2406.11235): https://arxiv.org/pdf/2406.11235
- CurveTQ (arXiv 2610.09212): https://arxiv.org/pdf/2610.09212
- ExLlamaV3 EXL3 doc: https://raw.githubusercontent.com/turboderp-org/exllamav3/master/doc/exl3.md
- ExLlamaV3 README: https://github.com/turboderp-org/exllamav3
- AWQ (arXiv 2306.00978): https://arxiv.org/pdf/2306.00978
- HQQ blog: https://mobiusml.github.io/hqq_blog/
- HQQ repo: https://github.com/answerdotai/hqq
- Fast 2-bit inference with async dequant (arXiv 2311.16442): https://arxiv.org/pdf/2311.16442
- Llama 3 quant comparison (GitHub): https://github.com/matt-c1/llama-3-quant-comparison
- Quantization study on llama.cpp configs (arXiv 2601.14277): https://arxiv.org/html/2601.14277v1
- llama.cpp quantization docs (mintlify): https://mintlify.com/ggml-org/llama.cpp/concepts/quantization
- BitNet b1.58 2B4T (arXiv 2504.12285): https://arxiv.org/abs/2504.12285v1
- bitnet.cpp (arXiv 2502.11880): https://arxiv.org/pdf/2502.11880
- llama.cpp NVFP4 MMQ PR 21074: https://github.com/ggml-org/llama.cpp/pull/21074
- NVFP4 vs MXFP4 llama.cpp guide (secondary): https://insiderllm.com/guides/fp4-inference-llamacpp-nvfp4-mxfp4/
- llama.cpp MXFP4 sm_120 issue 19662: https://github.com/ggml-org/llama.cpp/issues/19662
- GGUF spec (ggml repo): https://github.com/ggerganov/ggml/blob/9c2adc4962a3a5d259f10db2171e0df5c83e4b05/docs/gguf.md
- GGUF on Wikipedia: https://en.wikipedia.org/wiki/GGUF
- GGUF format (Mintlify ggml): https://www.mintlify.com/ggml-org/ggml/formats/gguf
- GGUF format (llama.cpp Mintlify): https://mintlify.com/ggml-org/llama.cpp/concepts/gguf-format
- ITQ3_S (arXiv 2603.27914): https://arxiv.org/abs/2603.27914
- StrataFlux (arXiv 2611.08363): https://arxiv.org/pdf/2611.08363
- Strata OSDI 2026 (arXiv 2508.18572): https://arxiv.org/html/2508.18572v1
- Strata OSDI 2026 presentation: https://www.usenix.org/conference/osdi26/presentation/xie-zhiqiang
- IQ quant benchmarks (beebopkim): https://beebopkim.github.io/2024/03/09/Benchmarks-for-lots-of-quantization-types-in-llama-cpp
- IQ quant gist (Artefact2): https://gist.github.com/Artefact2/b5f810600771265fc1e39442288e8ec9
- IQ3_KS discussion (HF, DeepSeek-V3-0324): https://huggingface.co/gghfez/DeepSeek-V3-0324-IQ3_KS/discussions/1
- ik_llama.cpp discussion #8 (IQn_K): https://github.com/ikawrakow/ik_llama.cpp/discussions/8
- Quant guide 2026 (tonisagrista): https://tonisagrista.com/blog/2026/quantization/
- LLM in a Flash (arXiv 2312.11514): https://arxiv.org/abs/2312.11514
- FlexGen (arXiv 2303.06865): https://arxiv.org/abs/2303.06865
- llama.cpp mmap discussion #19883: https://github.com/ggml-org/llama.cpp/discussions/19883
- llama.cpp large-model discussion #20852: https://github.com/ggml-org/llama.cpp/discussions/20852
- Expert streaming on Jetson (DEV): https://dev.to/anyesh/running-a-26b-moe-on-an-8-gb-jetson-by-streaming-experts-from-ssd-2jpf
- Windows IoRing vs io_uring comparison: https://veltzer.github.io/2026/03/29/linux-io_uring-vs-windows-io-a-technical-comparison
- Windows internals (IoRing): https://windows-internals.com/?p=417399
- Microsoft DirectStorage overview: https://learn.microsoft.com/gaming/gdk/docs/features/console/storage/directstorage/directstorage-overview
- Windows NVMe driver on IoRing (report, unverified): https://www.pulse.bot/hardware/news/microsoft-is-fundamentally-redesigning-nvme-drivers-for-windows-initial-tests-show-significant-perfo-c84ac8c9-8316-4cb4-b293-0ca5d98322ed/
