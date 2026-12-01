# Tessera

An LLM inference engine written from scratch in Rust: one engine for CPU and GPU, compatible with the Ollama,
OpenAI, Anthropic and LM Studio APIs, built to run big models on small machines and to pool several devices
(PCs, laptops, phones) into one.

**Status: early.** Step 1 of [the plan](PLAN.md): a correct CPU engine.

```
tessera inspect  model.gguf                 # what is inside a GGUF file
tessera tokenize model.gguf "some text"     # token ids (same as llama.cpp's llama-tokenize --ids)
tessera run      model.gguf "Once upon a"   # generate (greedy by default; --temp, --top-k, --top-p, -n, --ctx)
```

Runs Llama-family, Qwen2 and Qwen3 models in F32/F16/BF16, Q4_0..Q8_0, Q2_K..Q6_K, IQ4_NL and IQ4_XS on the CPU.
CI compares every number format with the `gguf` Python package and the output with llama.cpp on real models.

`tessera inspect`
shows a model's architecture, context length, experts, tensor types (every ggml type, including IQ3, Q1_0, Q2_0,
MXFP4, NVFP4 and F8_E4M3), bits per weight and metadata, and recognises split files and `mmproj-` / `mtp-` sidecars.

## Plan
See [PLAN.md](PLAN.md); the research behind it is in [research/](research/).

## License
Dual-licensed under either of [Apache License 2.0](LICENSE-APACHE) or [MIT](LICENSE-MIT), at your option.
