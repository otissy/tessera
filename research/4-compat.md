# Compatibility surface research (as of 2026-12-01)

Scope: APIs, model-file locations, tokenizers/templates, sampling params, and a drop-in checklist for a from-scratch Rust inference engine. Web research only. Verified = read in an official page this session. Unverified = search snippet, third-party, or background knowledge; marked as such.

## 1. HTTP APIs

### 1.1 OpenAI-style (/v1)
- Verified (OpenAI compatibility page as served by Ollama): `/v1/chat/completions`, `/v1/completions`, `/v1/models`, `/v1/models/{model}`, `/v1/embeddings`, `/v1/responses` (stateless only). Sources: Ollama OpenAI compatibility docs.
- Chat request fields most clients send: `model`, `messages`, `stream`, `stream_options.include_usage`, `temperature`, `top_p`, `max_tokens` (and newer `max_completion_tokens`, unverified here), `stop`, `seed`, `tools`, `tool_choice`, `parallel_tool_calls`, `response_format`, `n`, `logprobs`, `presence_penalty`, `frequency_penalty`.
- Ollama's compat layer lists `tools`, `response_format`, `seed`, `temperature`, `top_p`, `max_tokens`, `stream_options` (include_usage only) as supported; `tool_choice`, `logprobs`, `n` as not supported. Implication: clients that send `tool_choice` or `n` must not get a 4xx from us; accept and ignore, or honour.
- Streaming (unverified here, background knowledge): SSE. Each event is `data: <chunk JSON>` with `object: "chat.completion.chunk"`, `choices[].delta`, and the stream ends with `data: [DONE]`. Tool call deltas arrive as `delta.tool_calls[]` with `index`, and the `arguments` string is streamed in fragments.
- Responses API (`/v1/responses`): verified that it uses typed semantic events. Names confirmed on the OpenAI streaming reference: `response.created`, `response.output_text.delta`, `response.completed`, `error`. Other names seen in the SDK union (unverified as wire strings): `response.in_progress`, `response.output_item.added/done`, `response.content_part.added/done`, `response.output_text.done`, `response.function_call_arguments.delta/done`, `response.failed`. Ollama added `/v1/responses` in v0.13.3 per a search snippet (unverified).

### 1.2 Ollama native
Verified from ollama `docs/api.md` (raw GitHub) this session:
- Endpoints: `POST /api/generate` (model; prompt, suffix, images, think, format, options, system, template, stream, raw, keep_alive; `context` deprecated), `POST /api/chat` (model, messages; tools, think, format, options, stream, keep_alive), `POST /api/create`, `HEAD|POST /api/blobs/:digest`, `GET /api/tags`, `POST /api/show` (model, verbose), `POST /api/copy`, `DELETE /api/delete`, `POST /api/pull` (model, insecure, stream), `POST /api/push`, `POST /api/embed` (model, input, truncate default true, options, keep_alive, dimensions), `GET /api/ps`, `POST /api/embeddings` (deprecated), `GET /api/version`.
- Streaming: streaming endpoints return a series of JSON objects, one per chunk. The page does not name the framing; it is NDJSON in practice (background knowledge; search snippet agrees). `"stream": false` returns one object. Durations are in nanoseconds.
- `keep_alive`: default `5m`; a duration string or number. Empty `prompt` (generate) or empty `messages` (chat) preloads; `keep_alive: 0` with empty input unloads.
- `options`: `temperature`, `top_p`, `top_k`, `min_p`, `repeat_penalty`, `repeat_last_n`, `presence_penalty`, `frequency_penalty`, `penalize_newline`, `seed`, `num_ctx`, `num_predict`, `num_keep`, `num_batch`, `stop`, `num_gpu`, `main_gpu`, `use_mmap`, `num_thread`, `numa`. `typical_p` deprecated.
- `format`: `"json"` or a JSON Schema object. Result appears as a string in `response` or `message.content`. Verified on the structured outputs page: `format` is the schema field on `/api/chat`; `response_format` on the OpenAI route; Ollama cloud does not support it.
- `think`: boolean or `"low" | "medium" | "high" | "max"`; thinking appears in `message.thinking`.
- Tools (`/api/chat`): request `tools: [{type:"function", function:{name, description, parameters}}]`. Response `message.tool_calls: [{function:{name, arguments: <object>}}]`. Note: `arguments` is an OBJECT here, but a STRING in the OpenAI format. Return results with `role:"tool"`, `content`, `tool_name`.
- `/api/ps` lists loaded models with VRAM size; `/api/tags` lists disk models.

### 1.3 Anthropic Messages API
- Verified (platform.claude.com streaming doc): `stream: true` gives SSE. Event types: `message_start`, `content_block_start`, `content_block_delta`, `content_block_stop`, `message_delta`, `message_stop`, `ping`, `error` (the `error` event and `ping` are the ones I confirmed in the page text; the others are standard and I did not read their full text this session).
- Delta types seen in the doc: `text_delta`, `input_json_delta` (`partial_json` string, accumulate and parse at `content_block_stop`), `thinking_delta`, `signature_delta`. Tool-use block: `content_block` of type `tool_use` with `id`, `name`, `input`; the final `input` is always an object.
- `stop_reason` values in `message_delta` (`end_turn`, `max_tokens`, `stop_sequence`, `tool_use`; background knowledge, unverified this session).
- Streams can fail after HTTP 200, so an `error` event must be honoured (third-party note; consistent with the doc's `error` event).
- Auth header `x-api-key` plus `anthropic-version` (background knowledge). Clients like Claude Code send these; our server must accept them and ignore unknown beta headers.

### 1.4 llama.cpp server (ggml-org/llama.cpp tools/server/README.md)
Verified this session:
- `GET /health` (503 while loading, 200 ready); `POST /completion` (native); `POST /tokenize`; `POST /detokenize`; `GET /props` (and `POST /props` with `--props`); `GET /slots`; `GET /metrics` (with `--metrics`); `POST /v1/chat/completions`; `POST /v1/completions`; `POST /v1/embeddings`; `GET /v1/models`; `POST /v1/responses`; `POST /embedding`; `POST /infill`; `POST /apply-template` (renders messages to a prompt string without inference); `GET|POST /lora-adapters`.
- `/completion` sampling: `temperature` (default 0.8), `top_k` (40), `top_p` (0.95), `min_p` (0.05), `repeat_penalty` (1.1), `seed` (-1 random), `grammar` (BNF), `json_schema`, `n_predict` (-1), `samplers` (ordered list).
- Stream: `"stream": true` gives SSE. Only `content`, `tokens`, `stop` are sent until completion (per the README text fetched).
- Note: the search for `/v1/responses` and `/props` returned nothing; the fetched README confirms both are in the current README.

### 1.5 LM Studio
- Verified (lmstudio.ai docs, 2026): recommended native API is v1. `POST /api/v1/chat`: `model`, `input` (string or array of `text`/`image` objects; image as base64 data URL), `system_prompt`, `stream` (SSE), `temperature`, `top_p`, `top_k`, `min_p`, `repeat_penalty`, `max_output_tokens`, `context_length`, `reasoning` (`off|low|medium|high|on`), `integrations` (plugins and ephemeral MCP servers), `previous_response_id` (`resp_` prefix), `store` (default true). Response: `model_instance_id`, `output[]` items of type `message`, `tool_call`, `reasoning`, `invalid_tool_call`; `stats` (`input_tokens`, `total_output_tokens`, `reasoning_output_tokens`, `tokens_per_second`, `time_to_first_token_seconds`, `model_load_time_seconds`); `response_id`. Stateful chat via `previous_response_id`. The v1 page did not document a top-level `tools` field, and the SSE event names are on a separate page not read.
- Legacy v0 (verified): `GET /api/v0/models` (`data[]` with `id`, `type`, `publisher`, `arch`, `compatibility_type`, `quantization`, `state`, `max_context_length`); `GET /api/v0/models/{model}`; `POST /api/v0/chat/completions` and `/api/v0/completions` (OpenAI-like plus `stats`: `tokens_per_second`, `time_to_first_token`, `generation_time`, `stop_reason`); `POST /api/v0/embeddings`.
- OpenAI mode: `/v1/chat/completions`, `/v1/responses`, `/v1/embeddings`, `/v1/models` (search snippets; official page not read in full).

## 2. Model files and where tools keep them

### 2.1 Ollama
- Local check: `%USERPROFILE%\.ollama\models` does NOT exist on this PC (read-only check, nothing changed). Layout below is from third-party code and blogs, not verified on this machine.
- Layout (unverified, from kwaainet/anamnesis/shimmy source snippets and blogs): `$OLLAMA_MODELS` (default `~/.ollama/models`) contains `manifests/registry.ollama.ai/<namespace>/<model>/<tag>` (JSON manifest) and `blobs/sha256-<hex>` (content-addressed files). Library models use namespace `library`. Missing tag defaults to `latest`.
- Manifest lists layers with media types; the weights layer is `application/vnd.ollama.image.model` and its `digest` is `sha256:<hex>`, which maps to file `blobs/sha256-<hex>` (swap the separator). Other layer types cover template, params, license, system prompt, and projector (unverified names beyond `image.model`).
- Blobs are deduplicated across models. Pull API path is `/v2/library/<model>/manifests/<tag>` (unverified).
- Reuse plan: parse manifest JSON, find the `image.model` layer, open `blobs/sha256-<hex>` as a GGUF file (zero copy, read-only). Also honour `template`, `params`, and `system` layers if present.

### 2.2 LM Studio
- Default models folder `~/.lmstudio/models/<publisher>/<model>/<file>.gguf` (verified from LM Studio sideload docs and HF GGUF docs, via search snippets). Sideloaded HF downloads keep the publisher/repo structure. A GGUF in the root may not be detected (one user report, unverified).
- Reuse plan: scan that tree for `*.gguf`; the publisher/model pair is the model ID. Also consider the HF cache below since LM Studio can import from it.

### 2.3 Hugging Face cache (verified, huggingface_hub guide)
- Default `~/.cache/huggingface/hub`; override with `HF_HOME` or `HF_HUB_CACHE`.
- Folders: `models--<org>--<name>/` containing `blobs/<etag or sha256>`, `refs/main` (file containing commit hash), `snapshots/<commit>/<file>` (symlinks to blobs), `trees/<commit>.json`, optional `.no_exist/`.
- On Windows symlinks need Developer Mode; otherwise files are copied into `snapshots/` (`HF_HUB_DISABLE_SYMLINKS=1` behaviour). Our resolver must handle both: follow the symlink if present, else read the file in `snapshots/`.
- Newer versions (verified): Xet files are deduplicated in `blobs/<prefix>/<xet_hash>` and older clients still read them through symlinks.

### 2.4 GGUF essentials (verified, ggml gguf.md, raw GitHub)
- Header: magic `GGUF`, version (uint32, spec v3), `tensor_count` (uint64), `metadata_kv_count` (uint64), KV pairs (key string, type, value), tensor infos (name, n_dims, dims, ggml_type, offset), padding to `general.alignment` (default 32), then tensor data. Little-endian.
- Required: `general.architecture` (lowercase, e.g. `llama`).
- Useful: `general.file_type` (enum, e.g. 15 = MOSTLY_Q4_K_M), `general.name`, `general.quantization_version`.
- Tokenizer keys: `tokenizer.ggml.model` (`llama` = SentencePiece, `gpt2` = byte-level BPE, `replit`, `rwkv`), `tokenizer.ggml.pre` (pre-tokenizer regex id; not in spec text fetched, used in practice), `tokenizer.ggml.tokens` (string array), `tokenizer.ggml.scores` (float32, SPM), `tokenizer.ggml.token_type` (int32: 1 normal, 2 unknown, 3 control, 4 user-defined, 5 unused, 6 byte), `tokenizer.ggml.merges` (BPE merge strings), `tokenizer.ggml.added_tokens`, `tokenizer.ggml.bos_token_id`, `eos_token_id`, `unknown_token_id`, `separator_token_id`, `padding_token_id`, and `tokenizer.chat_template` (Jinja string). `add_bos_token` is used in practice but not in the spec text read.
- Tensor names: `token_embd`, `output_norm`, `output`, `blk.N.attn_q`, `attn_k`, `attn_v`, `attn_output`, `ffn_gate`, `ffn_up`, `ffn_down`, norms, plus MoE and SSM variants.

## 3. Tokenizers and chat templates

- Hugging Face `tokenizer.json` (background knowledge, unverified this session): fields `model` (type BPE/WordPiece/Unigram), `pre_tokenizer`, `normalizer`, `post_processor`, `decoder`, `added_tokens`. Paired with `tokenizer_config.json` (`chat_template`, `bos_token`, `eos_token`) and `special_tokens_map.json`. Newer HF repos can carry `chat_template.jinja`.
- GGUF path: tokenizer comes from the `tokenizer.ggml.*` keys above. Loader must accept both: GGUF-embedded and HF `tokenizer.json` (for safetensors models).
- Crates for BPE/SPM: the `tokenizers` crate (HF, Rust) reads `tokenizer.json`. GGUF-embedded SPM/BPE needs custom code (llama.cpp's logic is the reference; not checked here).
- Jinja rendering: MiniJinja (Rust, modeled on Jinja2, serde-based, minimal deps; search snippet says it aims to render a large part of the Jinja2 ecosystem). Compatibility gaps are not listed in what I read; check its COMPATIBILITY notes before relying on it for HF templates, which use Python-only features (e.g. `strftime_now`, `tojson` details, `raise_exception`, `namespace()`). Add those as custom functions. Unverified in detail.
- llama.cpp server also has `POST /apply-template` (verified), which is a useful reference behaviour for tests.
- Special tokens: take BOS/EOS/role tokens from the template and tokenizer config, not hard-coded.
- Tool-call formats per family (background knowledge, unverified this session; need a source check before implementation):
  - Llama 3.x: `<|start_header_id|>` role tags; tool calls as JSON `{"name":..., "parameters":...}` after `<|python_tag|>` or plain JSON in content.
  - Qwen 2.5/3: `<tool_call>{"name":..., "arguments":...}</tool_call>` blocks, tool results in `<tool_response>`.
  - Mistral: `[TOOL_CALLS]` followed by a JSON array; newer tokenizers use tool-call IDs of fixed length.
  - Gemma: function-call tokens with a Gemma-specific syntax; templates vary by version.
  - DeepSeek V3/R1: special tool-call markers around a JSON block; R1 emits `<think>` reasoning first.
  - Implication: parse per family with a parser keyed by architecture or template signature, and fall back to plain JSON-in-content.

## 4. Sampling parameters and how they map

| Concept | OpenAI | Anthropic | Ollama `options` | llama.cpp `/completion` | LM Studio v1 |
|---|---|---|---|---|---|
| temperature | `temperature` | `temperature` (0-1) | `temperature` | `temperature` (0.8) | `temperature` |
| top_p | `top_p` | `top_p` | `top_p` | `top_p` (0.95) | `top_p` |
| top_k | not in OpenAI spec | `top_k` | `top_k` | `top_k` (40) | `top_k` |
| min_p | not in OpenAI spec | no | `min_p` | `min_p` (0.05) | `min_p` |
| repeat penalty | `frequency_penalty`, `presence_penalty` | no | `repeat_penalty`, `presence_penalty`, `frequency_penalty` | `repeat_penalty` (1.1) | `repeat_penalty` |
| seed | `seed` | no | `seed` | `seed` (-1) | unknown |
| max tokens | `max_tokens` / `max_completion_tokens` | `max_tokens` (required) | `num_predict` | `n_predict` (-1) | `max_output_tokens` |
| stop | `stop` | `stop_sequences` | `stop` | `stop` | unknown |
| JSON/grammar | `response_format` (json_object / json_schema) | none (tool-use trick) | `format` (json or schema) | `grammar`, `json_schema` | none listed |
| context size | n/a | n/a | `num_ctx` | server flag | `context_length` |

Mapping rules for our server:
- Accept OpenAI names and Ollama `options` names on both routes; `options` overrides top-level fields only when the spec says so (define the precedence and document it).
- Map `num_predict` and `n_predict` to `max_tokens`. Map `response_format.json_schema` to `format` and to grammar-constrained sampling.
- Anthropic `top_k` maps to the internal top-k; OpenAI has no top_k, so accept it as an extension.
- `seed` must make output reproducible for identical inputs and settings (Ollama docs say so; OpenAI says best-effort).

## 5. Must implement for drop-in compatibility (ordered by number of real apps that depend on it)

Caveat: the list of which apps depend on which endpoints is unverified in this session (I did not read their docs). Use it as a prioritised hypothesis to confirm against each app's source.

1. OpenAI `POST /v1/chat/completions` with SSE streaming (`data:` chunks, `[DONE]`), `stream_options.include_usage`, `tools` and `tool_calls` (streamed `arguments` fragments), `response_format` json_schema, and tolerant handling of unknown fields (`tool_choice`, `n`, `logprobs`). Used by Open WebUI, Continue, Cline, LangChain, most SDKs.
2. OpenAI `GET /v1/models` (ids that match what users type; also `GET /v1/models/{id}`) and `POST /v1/embeddings` (float and base64 formats, batch input). Used by Open WebUI, Continue (model picker and RAG), LangChain.
3. Ollama `GET /api/tags`, `POST /api/show`, `GET /api/ps`, `POST /api/chat` and `/api/generate` with NDJSON streaming, `options`, `keep_alive`, `format`, `tools`, `think`, and `POST /api/embed`. Used by Open WebUI (native Ollama mode), Continue, Cline, LangChain's Ollama integration. Ollama clients probe `/api/version` and expect `/api/tags` to list `details` (family, parameter_size, quantization_level).
4. Anthropic `POST /v1/messages` with SSE (`message_start` through `message_stop`, `ping`, `error`), `tool_use` and `tool_result` blocks, `input_json_delta` streaming, `x-api-key` and `anthropic-version` headers, `stop_reason`, and `usage`. Used by Claude Code-style clients and any app that uses the Anthropic SDK with a base URL override.
5. Ollama-native `POST /api/pull` (NDJSON progress) and `POST /api/create` (Modelfile subset) to let clients add models; `GET /api/version`. Used by Open WebUI and Ollama-aware tools to pull models.
6. Ollama `POST /api/generate` (raw completion, `suffix` for FIM). Used by code completion plugins (Continue FIM, Cline less so).
7. `POST /v1/responses` with typed SSE events (`response.created`, `response.output_text.delta`, `response.output_item.*`, `response.function_call_arguments.*`, `response.completed`). Used by newer OpenAI-first clients; the Responses shape is the main future-proof surface.
8. llama.cpp `GET /health`, `POST /tokenize`, `POST /detokenize`, `GET /props` (chat template and default sampling), `POST /apply-template`, `GET /slots`, `POST /completion` with llama.cpp field names. Used by llama.cpp-aware UIs and tooling.
9. LM Studio `GET /api/v0/models` (type, state, arch, quantization) and `POST /api/v1/chat` (stateful, `stats`). Used by LM Studio-aware tools; lower priority.
10. Model-file reuse: read Ollama blobs/manifests, LM Studio `publisher/model/*.gguf`, and the HF cache (`models--org--name/snapshots`), all read-only with no copy.

Cross-cutting: bearer-token auth (`Authorization: Bearer`, plus `x-api-key` for Anthropic routes), CORS for browser clients, `/health`, and OpenAI-style error bodies (`{"error": {"message", "type", "code"}}`) on every route.

## Sources

- https://raw.githubusercontent.com/ollama/ollama/main/docs/api.md (verified this session)
- https://docs.ollama.com/API/openai-compatibility (verified this session)
- https://docs.ollama.com/capabilities/structured-outputs (verified this session)
- https://lmstudio.ai/docs/developer/rest/endpoints (verified this session; v0 section verified, v1 partly)
- https://lmstudio.ai/docs/developer/rest/chat (verified this session)
- https://lmstudio.ai/docs/developer/rest (search snippet only)
- https://lmstudio.ai/docs/app/advanced/import-model and https://lmstudio.ai/docs/advanced/sideload (search snippets)
- https://raw.githubusercontent.com/ggml-org/llama.cpp/master/tools/server/README.md (verified this session)
- https://raw.githubusercontent.com/ggml-org/ggml/master/docs/gguf.md (verified this session)
- https://platform.claude.com/docs/en/build-with-claude/streaming (verified this session, partly)
- https://platform.claude.com/docs/en/api/messages-streaming (search snippet)
- https://developers.openai.com/api/docs/api-reference/streaming (verified this session, partly)
- https://developers.openai.com/api/docs/guides/responses-vs-chat-completions (search snippet)
- https://huggingface.co/docs/huggingface_hub/guides/manage-cache (verified this session)
- https://huggingface.co/docs/hub/lmstudio (search snippet)
- https://docs.rs/crate/minijinja/latest/source/README.md (search snippet)
- https://github.com/ollama/ollama/blob/main/docs/api.md (search snippet)
- https://docs.rs/crate/kwaainet/0.3.45/source/src/ollama.rs and https://docs.rs/crate/anamnesis/0.6.5/source/src/parse/ollama.rs (search snippets, third-party Ollama layout code)
