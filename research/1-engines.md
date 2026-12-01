# Landscape of LLM inference engines (as of 2026-12-01)

Web research only. Primary sources were fetched where possible (GitHub READMEs, one llama.cpp benchmark discussion). Items marked **[unverified]** come from search snippets, blogs or self-reported claims that I could not check. Hardware and model are given wherever the source states them.

## 1. Summary table

| Engine | Lang | License | Backends | Key speed tricks | Weaknesses |
|---|---|---|---|---|---|
| llama.cpp (ggml-org) | C/C++ | MIT | CUDA, HIP, Vulkan, Metal, SYCL, OpenCL, CANN, MUSA, CPU SIMD, RPC multi-host (per build docs) | GGUF quants (K-quants, IQ), FlashAttention, CPU/GPU layer split, MoE expert offload (`--n-cpu-moe`, `--cpu-moe`), speculative decoding, grammar sampling | Concurrency is weak by default (flat aggregate throughput); tuning needed for multi-user; README gives no benchmark numbers |
| ik_llama.cpp (fork) | C++ | MIT | CPU AVX2+/NEON, CUDA Turing+ only; README says ROCm, Vulkan, Metal not supported | IQK/trellis quants, fused MoE ops, AVX-512 repacking, tensor overrides, MLA/FlashMLA, MTP/self-speculative decoding, `-sm graph` multi-GPU | Narrow hardware matrix; partial-offload bugs reported; no absolute tok/s in README; claimed speedups self-reported |
| Ollama | Go (with llama.cpp/ggml runner; MLX runner on Mac) | MIT | llama.cpp-based runner, MLX on Apple Silicon; macOS/Windows/Linux/Docker | Wraps llama.cpp/ggml; easy model pull; keeps models loaded | Static per-model memory reservation; concurrency collapses in third-party tests [unverified]; attribution/licence dispute with llama.cpp; mid-2025 switch to own ggml runner blamed for regressions (secondary sources) |
| LM Studio | Closed-source app (not stated on page; treat as closed) [unverified] | Not stated on the page | llama.cpp and MLX runtimes; CUDA/Vulkan/Metal/ROCm per docs [unverified] | Runs llama.cpp/MLX under a GUI | Closed; licence not clear on the fetched page; server/API mode not confirmed on the fetched page |
| vLLM | Python (PyTorch), C++/CUDA/Triton kernels | Apache-2.0 | NVIDIA, AMD, Intel GPUs; x86/ARM CPU; TPU, Gaudi, Ascend, Apple via plugins | PagedAttention, continuous batching, chunked prefill, prefix caching, CUDA graphs, spec. decoding (n-gram, EAGLE, DFlash), FP8/FP4/GPTQ/AWQ/GGUF | Heavy install (Python/PyTorch); needs VRAM for KV cache, so less useful on small cards; single-stream not its strength |
| SGLang | Python, with Rust router and C++/CUDA kernels | Apache-2.0 | NVIDIA (incl. RTX 30/40/50), AMD MI300+, TPU, Intel, Apple (MLX/Metal), Ascend | RadixAttention and prefix caching (per older docs; not on current README), overlap scheduling, expert parallel, KTransformers CPU-GPU hybrid integration | Same Python-stack weight; README gives no numbers; server-first |
| TensorRT-LLM | Python API over C++ runtime | Apache-2.0 | NVIDIA data-centre GPUs (B200, H100/H200, A100, L4); consumer support not stated on current page | Compiled engines, custom attention/GEMM/MoE kernels, FP8/FP4 (NVFP4), speculative decoding | Build/compile step per model and GPU; NVIDIA-only; heavy; consumer RTX support unclear |
| ExLlamaV2 | Python + C++/CUDA | MIT | NVIDIA CUDA only (per third-party comparison) | EXL2 quant, fast single-GPU kernels; model must fully fit in VRAM | No CPU/RAM layer offload; no AMD/Metal/CPU [secondhand]; smaller ecosystem |
| ExLlamaV3 | Python + CUDA kernels | MIT (README) | NVIDIA CUDA; CPU offload for MoE (AVX2/AVX512 support); AMD/ROCm not mentioned | EXL3 format (QTIP-derived trellis quant, bits-per-weight target), fused Viterbi kernel, continuous batching, spec. decoding, TP/EP | Requires CUDA 12.4+, PyTorch 2.6+; Windows needs triton-windows; no bench numbers in README; early preview label in third-party listings |
| mistral.rs | Rust (on Candle), Python SDK | MIT | CUDA (FlashAttention V2/V3), Metal, CPU; multi-GPU NCCL; Vulkan not mentioned | ISQ (in-situ quant of any HF model), GGUF/GPTQ/AWQ/HQQ/FP8, PagedAttention + prefix cache, FlashAttention, continuous batching, multi-model load | Smaller community; self-reported numbers only (B200, vs llama.cpp and vLLM) |
| candle (HF) | Rust | MIT / Apache-2.0 [unverified] | CUDA (NCCL multi-GPU), Metal, CPU, WASM | Pure-Rust tensor framework; GGUF loading; kernels in-repo | Framework, not a turnkey server; quant and kernel coverage narrower than llama.cpp [unverified] |
| Strata (ro99/strata) | C++20 + CUDA | Apache-2.0 | NVIDIA only (CUDA; RTX 3090 SM86, Ada, Blackwell named) | Splits one checkpoint across VRAM, RAM and NVMe; MoE experts stream from RAM; runs shipped FP4/FP8/MXFP4 without requantizing | NVIDIA-only; decode 3.9 tok/s on a large MXFP4 model; SSD-bound models I/O-limited. Note: a second, unrelated "Strata" (Niko1221/Strata, Qwen 125B claim, 60-95 tok/s) exists; numbers differ and are unverified. stratallm.org not found |
| KTransformers (kvcache-ai) | Python + C++ (AMX/AVX kernels) | Apache-2.0 | x86 with AMX/AVX512/AVX2 CPUs plus NVIDIA GPUs; Intel Arc, ROCm, Ascend noted | Hot experts on GPU, cold experts on CPU; AMX/AVX INT4/INT8 MoE kernels; NUMA-aware memory; async CPU-GPU scheduling | Needs specific CPU features for speed; Windows/consumer story unclear; numbers are on 8x L20 server |
| PowerInfer (SJTU IPADS) | C++ (plus CUDA) | MIT | CUDA, ROCm/HIP, CPU; Metal sparse "coming soon" | Hot/cold neuron split, predictor-driven sparse GPU/CPU compute | Requires ReLU-family models (sparsity), so modern SwiGLU LLMs do not benefit; last repo news 2026-01; 127 open issues |
| MLC-LLM | Python API, C++ runtime, TVM compilation | Apache-2.0 | Vulkan, CUDA, ROCm, Metal, WebGPU/WASM, OpenCL (Android), iOS Metal | TVM/MLC ML compilation, runs in browsers and phones | Compile step per model; 307 open issues; slower-moving release cadence [unverified] |

## 2. Per-engine notes

**llama.cpp.** Repository README states MIT and "LLM inference in C/C++" and lists multimodal, HF download, OpenAI-compatible server, GBNF grammars and TTS. The README itself names no backends; the build docs (mirrored) list CUDA, Vulkan, SYCL, HIP, Metal, OpenCL, CANN, MUSA and others. Small-GPU reference numbers come from the llama.cpp CUDA benchmark discussion (llama-bench, Llama 2 7B Q4_0, tg128 and pp512):
- RTX 3060 12 GB: 75.6 tok/s (no FA), 76.9 tok/s (FA); pp512 2138 and 2408.
- RTX 4060 Ti 8 GB: 63.9 / 64.0 tok/s.
- RTX 4050 Laptop 6 GB: 43.7 tok/s (no FA); pp512 1726.
- RTX 3050: not in the discussion. Note these are Q4_0 on a 7B model; Q4_K_M is slower in general.
- Source: https://github.com/ggml-org/llama.cpp/discussions/15013 (verified by fetch). A Vulkan figure of about 60 tok/s for Llama-2 7B Q4_K_M on a 3060 comes from a third-party aggregator [unverified].

MoE offload: on 8 GB and 12 GB cards, `--n-cpu-moe` raises decode speed sharply. Reported examples (blogs, unverified): RTX 3070 Ti, Qwen3.6-35B 8.7 to >40 tok/s; RTX 3060 at 4.5 GB VRAM with `-ncmoe 35`, 19.7 tok/s. The optimum depends on how many layers you move, so a sweep is needed.

**ik_llama.cpp.** README (fetched) states MIT, C++, and a feature list well beyond mainline: IQK and trellis quants (IQ*_KT, TQ*), ternary types, NVFP4_KS, MLA/FlashMLA, Hadamard K/V cache transforms, `-sm graph` multi-GPU, dynamic MoE expert cache, MTP and self-speculative decoding, AVX-512 repacking, ARM NEON. It explicitly does not support ROCm, Vulkan, Metal, or AVX-only CPUs. Its performance claims are relative: up to ~5x MoE token generation on CPU with empty prompt; ~2.6x with `-sm graph` on 2 GPUs; ~9x fewer CPU-to-GPU copies. No absolute tok/s on the README. A mainline issue relays a ~1.9x MoE speedup claim (self-reported, unverified). Known complaints (search snippets): partial GPU offload issues with `--cpu-moe`/`--n-cpu-moe`/tensor overrides, and warnings about some Unsloth `_XL` GGUFs.

**Ollama.** README (fetched) states MIT, Go, a REST API on port 11434, official Python and JS libraries, and llama.cpp listed as a supported backend. Community criticisms (mostly blogs and Reddit/HN threads; treat as allegations):
- Attribution: for over a year the README did not name llama.cpp; a 2024 correction request led to a "Supported Backends" section. Critics say the MIT copyright notice was not included. Ollama's developer says it uses ggml, not llama.cpp (HN; Gigazine 2026-04-17 article on licence).
- Mid-2025 switch to Ollama's own ggml-based engine; critics report regressions and models that work in upstream llama.cpp failing in Ollama.
- Speed: single-stream gaps of about 8-40% vs raw llama.cpp in several blog tests (e.g., Ollama 7.9 tok/s behind at 69 tok/s) [unverified]. One L40S comparison: llama-bench 143 tok/s vs Ollama telemetry 61 tok/s [unverified]. An RTX 4090 test found Ollama matched llama.cpp almost exactly [unverified].
- Concurrency: a Medium article claims Ollama "collapses" to ~41 tok/s aggregate under load while vLLM reached ~793 tok/s (Red Hat 2026, as cited) [unverified; article returned 403 on fetch].
- Defaults: 2048 context default and misleading model names (secondary sources).

**LM Studio.** Fetched homepage states it runs "MLX and llama.cpp under the hood" and describes a Bionic agent product. It did not state licence, server mode, or the GPU backends. One blog reports Ollama adds ~10% overhead and LM Studio ~0.3% over raw llama.cpp on a single consumer GPU [unverified].

**vLLM.** README (fetched): Apache-2.0; NVIDIA/AMD/Intel GPUs, x86/ARM CPUs, plugin backends for TPU, Gaudi, Ascend, Apple. Techniques: PagedAttention, continuous batching, chunked prefill, prefix caching, full CUDA/HIP graphs, speculative decoding (n-gram, suffix, EAGLE, DFlash), FP8/MXFP4/NVFP4/INT4/GPTQ/AWQ/GGUF, FlashAttention/FlashInfer/FlashMLA. README gives no numbers. Original PagedAttention paper: 2-4x throughput vs systems of its time, on datacenter GPUs. Concurrency: a third-party test on consumer hardware claims vLLM 2.8-4.4x llama.cpp aggregate at 64 concurrent requests, and about equal single-stream on an RTX 4090 [unverified]. Red Hat (2025-09-30) reports vLLM throughput rising with concurrency while llama.cpp stays flat (H200 testing) (https://developers.redhat.com/articles/2025/09/30/vllm-or-llamacpp-choosing-right-llm-inference-engine-your-use-case, not fetched directly).

**SGLang.** README (fetched) Apache-2.0; supports RTX 30/40/50, H100/H200/B200, MI300X+, TPU, Intel Arc, Apple via MLX/Metal, Ascend. The fetched README does not mention RadixAttention or the scheduler; those come from older docs [unverified]. KTransformers is integrated (LMSYS, 2025-10-22): up to 4x decode gain in a single-GPU test (vendor blog). README has no numbers.

**TensorRT-LLM.** README (fetched) Apache-2.0; Python API over C++ runtime, speculative decoding, FP8/FP4, custom kernels; target GPUs are data-centre (B200, H100/H200, A100, L4) and Jetson Orin. Consumer RTX support is not stated on the current page. Requires per-model engine builds.

**ExLlamaV2.** Repo MIT. Per third-party comparison (insiderllm, 1.5-1.8x faster than llama.cpp generation when the whole model fits in VRAM [unverified]): NVIDIA only, no CPU/RAM layer offload, EXL2 format. README search snippets only; no official known-issues list was found.

**ExLlamaV3.** README (fetched) MIT; EXL3 QTIP-derived quant with bits-per-weight target; continuous dynamic batching; speculative decoding; TP and expert-parallel; CPU offload for MoE; 2-8 bit cache quant; TabbyAPI recommended server. Requires CUDA 12.4+ and PyTorch 2.6+. Only chart: a Llama 3.1 8B quant benchmark (bpw vs KLD); no tok/s in the README.

**mistral.rs.** README (fetched) MIT; Rust core with Python and Rust SDKs, built on Candle. Backends: CUDA (FlashAttention V2/V3), Metal, CPU, NCCL multi-GPU and multi-node. Quant: ISQ, GGUF, GPTQ, AWQ, HQQ, FP8, BNB, UQFF. Features: PagedAttention with prefix cache, continuous batching, MoE and AnyMoE, MCP client, LoRA/X-LoRA, tool calling, OpenAI and Anthropic APIs, web UI, Prometheus metrics. Self-reported v0.8.2 CUDA numbers on one B200: Gemma 4 E4B Q8 decode 241 tok/s (mistral.rs) vs 194 (llama.cpp); Gemma 4 26B-A4B BF16 decode 160 tok/s vs 220 (vLLM), so vLLM wins there. Data-centre hardware only.

**candle.** Search snippets only (repo not fetched): Rust, CUDA with NCCL, Metal, CPU, WASM examples (Whisper, llama2.c); loads safetensors, npz, ggml, PyTorch files; llama.cpp quant types supported. Treat as a framework and not a server [unverified details].

**Strata (ro99/strata).** README (fetched) Apache-2.0; C++20 + CUDA; NVIDIA only; OpenAI-compatible HTTP and CLI; planner splits one checkpoint across GPU VRAM, host RAM and read-only NVMe; MoE experts stream from RAM; runs MXFP4/NVFP4/FP8 weights as shipped. Stated numbers (hardware and date not all given): Gemma 4 31B fully in VRAM, 29.7 tok/s decode, 669 tok/s prefill at 128 tokens; GLM-5.3-Flash MXFP4 decode 3.88 tok/s; a 1.45 TB model at 38.6 s/step, I/O-bound. stratallm.org was not reached or found. The 60-95 tok/s Qwen-125B-on-12GB claim belongs to a different repo (Niko1221/Strata, MIT) and is unverified.

**KTransformers.** README (fetched) Apache-2.0; CPU kernels for Intel AMX, AVX512, AVX2; NVIDIA GPUs (RTX 4090, L20); Intel Arc, ROCm, Ascend mentioned. Techniques: hot experts on GPU, cold on CPU; INT4/INT8 CPU kernels; NUMA-aware MoE memory; BF16/FP8. README numbers: DeepSeek-R1-0528 FP8 on 8x L20 + Xeon 6454S, 227.9 tok/s total throughput at 8-way concurrency (87.6 output). SOSP'25 paper claims 4.62-19.74x prefill speedup (baseline not confirmed in snippet). Fine-tuning claims (6-12x) are for SFT, not inference.

**PowerInfer.** README (fetched) MIT; CUDA, ROCm/HIP, CPU (x86 AVX2/AVX512, Apple M-series CPU). Technique: hot neurons on GPU, cold on CPU; neuron predictors. Requires ReLU/ReGLU/Squared-ReLU models; modern SwiGLU models do not get the sparsity. Claims (paper, authors' benchmarks): RTX 4090 average 13.2 tok/s, peak 29.1 tok/s on various models; up to 11x vs llama.cpp on Falcon-40B ReLU. Repo ~9.9k stars, 127 open issues, last news 2026-01.

**MLC-LLM.** README (fetched) Apache-2.0; TVM-based ML compilation; backends: Vulkan (AMD/NVIDIA/Intel), ROCm, CUDA, Metal, WebGPU/WASM, iOS Metal, Android OpenCL on Adreno/Mali. 23.5k stars, 307 open issues, 64 open PRs. No tok/s numbers on the page.

## 3. Consumer-GPU speed numbers (with sources)

| Setup | Model | Metric | Value | Source | Status |
|---|---|---|---|---|---|
| RTX 3060 12 GB, llama.cpp CUDA | Llama 2 7B Q4_0 | tg128 / pp512 | 75.6-76.9 / 2138-2408 tok/s | llama.cpp discussion #15013 | Verified (fetched) |
| RTX 4060 Ti 8 GB, llama.cpp CUDA | same | tg128 / pp512 | 63.9-64.0 / 3395-3803 | same | Verified |
| RTX 4050 Laptop 6 GB, llama.cpp CUDA | same | tg128 / pp512 | 43.7 / 1726 | same | Verified |
| RTX 3050 6-8 GB | any | any | No verified number found | search gap | Gap |
| RTX 3060 12 GB, Vulkan, llama.cpp | Llama-2 7B Q4_K_M | tg128 | ~60 tok/s | geerlingguy ai-benchmarks via aggregator | Unverified |
| RTX 3060 12 GB, `-ncmoe 35` | 35B MoE | decode | 19.7 tok/s at 4.5 GB VRAM | jeanfbrito blog (summary) | Unverified |
| RTX 3070 Ti 8 GB | Qwen3.6-35B MoE | decode | 8.7 to >40 tok/s with `--n-cpu-moe` | aggregator summary | Unverified |
| GTX 1660 Ti 6 GB laptop | 35B MoE | decode | 28 tok/s at 128K ctx | aggregator summary | Unverified |
| RTX 4090 24 GB, PowerInfer | various ReLU | decode avg | 13.2 tok/s (peak 29.1) | PowerInfer README/paper | Self-reported |
| RTX 4090, vLLM vs llama.cpp | Qwen2.5-3B | single request | llama.cpp 93.6-100% of vLLM runtime | markaicode (search snippet) | Unverified |
| 8x L20 + Xeon, KTransformers | DeepSeek-R1-0528 FP8 | total / output tok/s, 8 concurrent | 227.9 / 87.6 | KTransformers README | Self-reported |
| B200, mistral.rs v0.8.2 | Gemma 4 E4B Q8 | decode | 241 tok/s vs llama.cpp 194 | mistral.rs README | Self-reported |
| Single RTX 3090, Strata | Gemma 4 31B in VRAM | decode | 29.7 tok/s | ro99/strata README | Self-reported (GPU model in README not confirmed) |

Gap: no source found with RTX 3050 or 4 GB cards and modern MoE models at multi-user load. A proper bench (llama-bench plus a concurrency sweep at 1, 4, 16 users, same GGUF and quant) is the thing a new engine could publish.

## 4. Gaps a new engine could win on

1. **One binary, many backends that work well on small cards.** Mainline llama.cpp is the reference, but its CUDA, Vulkan, and CPU paths are separate, and ik_llama.cpp drops everything but CUDA and CPU. Nobody covers a 6-8 GB laptop GPU plus CPU RAM well with a tuned offload planner.
2. **Automatic offload planning.** `--n-cpu-moe` and `-ot` need manual sweeps. An engine that measures VRAM, RAM and bandwidth and picks expert/layer placement itself (as Strata's planner and KTransformers' placement try, for different hardware) would remove most user tuning.
3. **Real multi-user serving on consumer GPUs.** llama.cpp is flat under concurrency, vLLM needs memory for KV cache and Python stacks. Continuous batching with paged KV and a small footprint, with an OpenAI and Anthropic API, is unclaimed on 8-12 GB cards.
4. **Ollama's gaps.** Easy UX, a model registry, but: attribution and licence friction, backend regressions, static memory reservation, and concurrency. A clean MIT engine with full attribution and a working `pull`/`run` UX would win on trust alone.
5. **Modern MoE architectures.** PowerInfer's sparsity trick does not apply to SwiGLU models, and most engines treat experts as static. Expert caching and streaming (ik_llama dynamic expert cache, Strata NVMe tier) are immature and mostly NVIDIA-only.
6. **Rust.** Only mistral.rs (on Candle) is a serious Rust serving engine, and its numbers are data-centre only. A Rust engine that benchmarks on RTX 3050/3060 and Apple Silicon would be the first.
7. **Honest, reproducible benchmarks.** Most published numbers are self-reported, on different quants and hardware, or from blogs. Publishing a fixed-model, fixed-quant table for 6, 8 and 12 GB cards would be unique.

## 5. Sources

- llama.cpp README: https://github.com/ggml-org/llama.cpp (fetched)
- llama.cpp CUDA benchmark discussion: https://github.com/ggml-org/llama.cpp/discussions/15013 (fetched)
- llama.cpp build docs (mirror): https://raw.githubusercontent.com/ggml-org/llama.cpp/HEAD/docs/build.md (search)
- ik_llama.cpp README: https://github.com/ikawrakow/ik_llama.cpp (fetched)
- ik_llama.cpp MoE offload guide (HF): https://huggingface.co/blog/Doctor-Shotgun/llamacpp-moe-offload-guide (search)
- Ollama README: https://github.com/ollama/ollama (fetched)
- Ollama licence / attribution dispute: https://gigazine.net/gsc_news/en/20260417-ollama-license/ ; https://news.ycombinator.com/item?id=49268552 ; https://sleepingrobots.com/dreams/stop-using-ollama/ (search snippets)
- LM Studio: https://lmstudio.ai/ (fetched; marketing page only)
- vLLM README: https://github.com/vllm-project/vllm (fetched)
- vLLM vs llama.cpp (Red Hat): https://developers.redhat.com/articles/2025/09/30/vllm-or-llamacpp-choosing-right-llm-inference-engine-your-use-case (search)
- SGLang README: https://github.com/sgl-project/sglang (fetched)
- SGLang + KTransformers: https://lmsys.org/blog/2025-10-22-KTransformers (search)
- TensorRT-LLM README: https://github.com/NVIDIA/TensorRT-LLM (fetched)
- ExLlamaV2 README: https://github.com/turboderp-org/exllamav2 (search)
- ExLlamaV2 vs llama.cpp comparison (insiderllm): https://insiderllm.com/guides/exllamav2-vs-llamacpp-speed-comparison/ (search; secondary)
- ExLlamaV3 README: https://github.com/turboderp-org/exllamav3 (fetched)
- mistral.rs README: https://github.com/EricLBuehler/mistral.rs (fetched)
- candle: https://github.com/huggingface/candle (search only; not fetched)
- Strata (ro99): https://github.com/ro99/strata (fetched)
- Strata (Niko1221, unverified): https://github.com/Niko1221/Strata (search)
- KTransformers README: https://github.com/kvcache-ai/ktransformers (fetched)
- KTransformers SOSP'25 paper: https://madsys.cs.tsinghua.edu.cn/publication/ktransformers-unleashing-the-full-potential-of-cpu/gpu-hybrid-inference-for-moe-models/ (search)
- PowerInfer README: https://github.com/SJTU-IPADS/PowerInfer (fetched)
- PowerInfer paper: https://arxiv.org/abs/2312.12456 (search)
- MLC-LLM README: https://github.com/mlc-ai/mlc-llm (fetched)
- Unrelated "Stratum" hardware paper (not the engine): https://arxiv.org/abs/2510.05245
- vLLM vs llama.cpp concurrency (consumer, unverified): https://pub.towardsai.net/i-tested-ollama-vs-vllm-vs-llama-cpp-the-easiest-one-collapses-at-5-concurrent-users-d4f8e0e84886 (403 on fetch; search snippet only)
- RTX 3060 MoE offload (blog, unverified): https://jeanfbrito.github.io/posts/running-qwen3.6-35b-moe-rtx3060-ncmoe/ (search snippet)
- GPT-OSS offload on RTX 3090/5090 (blog): https://www.hardware-corner.net/guides/gpt-oss-offloading-moe-layers/ (search)
