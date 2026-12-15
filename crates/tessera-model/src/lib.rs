//! Loading a GGUF model and running it on the CPU.
//! Architectures: llama (Llama 1/2/3, Mistral, TinyLlama, SmolLM, and Mixtral-style MoE), qwen2, qwen3, qwen3moe,
//! gemma3. Output is compared with llama.cpp in CI.

mod mmap;
pub mod profile;
pub mod sample;

use std::path::Path;
use std::sync::Arc;
use tessera_cpu::gpu::{Backend, DevF, DevMat, GdnPass, MoePass, NormChain, QkvPost};
use tessera_cpu::ops::{self, QMatrix};
use tessera_cpu::pool::SharedMut;
use tessera_cpu::qdot::Act;
use tessera_cpu::quant;
use tessera_gguf::{split, Endian, GgmlType, Gguf, Value};
use tessera_tokenizer::Tokenizer;

pub use mmap::{Maps, Mmap};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Arch {
    Llama,
    Qwen2,
    Qwen3,
    Qwen3Moe,
    Gemma3,
    Gemma2,
    Phi3,
    Granite,
    Olmo2,
    SmolLM3,
    /// Qwen 3.5: gated delta-net (linear attention) layers with a full-attention layer every 4th
    Qwen35,
    /// Qwen 3.5 / 3.6 MoE: the same layers, experts plus a gated shared expert
    Qwen35Moe,
    /// Qwen 4 (qwen4exp): Qwen 3.5's layers on hyper-connections (several residual streams), an n-gram hash
    /// embedding branch, sparse attention over picked blocks
    Qwen4,
    /// Gemma 4: sliding / full attention with their own head sizes, KV shared by the last layers, per-layer
    /// token embeddings
    Gemma4,
}

pub const SUPPORTED: &str = "llama (incl. Mixtral-style MoE), qwen2, qwen3, qwen3moe, qwen35, qwen35moe, qwen4exp, gemma2, gemma3, gemma4, phi3, granite, olmo2, smollm3";

impl Arch {
    fn from_name(s: &str) -> Option<Arch> {
        Some(match s {
            "llama" => Arch::Llama,
            "qwen2" => Arch::Qwen2,
            "qwen3" => Arch::Qwen3,
            "qwen3moe" => Arch::Qwen3Moe,
            "gemma3" => Arch::Gemma3,
            "gemma2" => Arch::Gemma2,
            "phi3" => Arch::Phi3,
            "granite" => Arch::Granite,
            "olmo2" => Arch::Olmo2,
            "smollm3" => Arch::SmolLM3,
            "qwen35" => Arch::Qwen35,
            "qwen35moe" => Arch::Qwen35Moe,
            "gemma4" => Arch::Gemma4,
            "qwen4exp" => Arch::Qwen4,
            _ => return None,
        })
    }

    /// GGUF stores Llama's Q/K so that neighbouring values form rotary pairs; the others use the NeoX half split.
    fn neox(self) -> bool {
        !matches!(self, Arch::Llama | Arch::Granite | Arch::SmolLM3)
    }
}

#[derive(Debug, Clone)]
pub struct HParams {
    pub n_vocab: usize,
    pub n_embd: usize,
    pub n_layer: usize,
    pub n_head: usize,
    pub n_head_kv: usize,
    pub head_dim: usize,
    pub n_ff: usize,
    pub eps: f32,
    pub rope_base: f32,
    pub rope_dims: usize,
    pub ctx_train: usize,
    /// mixture of experts: experts per layer and experts used per token (0 = dense)
    pub n_expert: usize,
    pub n_expert_used: usize,
    /// sliding-window layers see only the last `window` positions (Gemma 3)
    pub window: Option<usize>,
    pub rope_base_swa: f32,
    /// linear RoPE scaling of the full-attention layers (positions are multiplied by this)
    pub rope_pos_scale: f32,
    /// rotated values are multiplied by this (`rope.scaling.attn_factor`: Phi-3/4 LongRoPE), else 1
    pub rope_mscale: f32,
    /// gated delta-net sizes (Qwen 3.5)
    pub ssm: Option<Ssm>,
    /// rotary dimensions of the sliding-window layers when they differ (Gemma 4), else rope_dims
    pub rope_dims_swa: usize,
    /// per-layer token embedding width (Gemma 4), 0 = none
    pub n_embd_per_layer: usize,
    /// residual streams (Qwen 4 hyper-connections), 0 = one plain residual
    pub hc: usize,
}

/// Sizes of the gated delta-net layers: a causal conv of `d_conv` taps over q, k and v, then per value head a
/// `d_state` x `d_state` state updated with the delta rule.
#[derive(Debug, Clone, Copy)]
pub struct Ssm {
    pub d_conv: usize,
    /// value heads x value head size
    pub d_inner: usize,
    /// key (and value) head size
    pub d_state: usize,
    /// key heads
    pub n_group: usize,
    /// value heads
    pub dt_rank: usize,
}

impl Ssm {
    fn key_dim(&self) -> usize {
        self.n_group * self.d_state
    }
    fn conv_dim(&self) -> usize {
        2 * self.key_dim() + self.d_inner
    }
}

#[derive(Clone, Copy)]
struct TRef {
    start: usize,
    len: usize,
    ty: GgmlType,
    rows: usize,
    cols: usize,
    /// copy in GPU memory, if this matrix was placed on the GPU
    dev: Option<DevMat>,
}

impl TRef {
    /// Rows r0..r0+n of the matrix (fused tensors: Q/K/V, gate/up).
    fn rows_range(self, r0: usize, n: usize) -> TRef {
        let rb = self.len / self.rows;
        TRef { start: self.start + r0 * rb, len: n * rb, ty: self.ty, rows: n, cols: self.cols, dev: None }
    }

    /// Expert `e` of a 3-D expert tensor (experts stored one after another).
    fn expert(self, e: usize, n: usize) -> TRef {
        let (rows, len) = (self.rows / n, self.len / n);
        let dev = self.dev.map(|d| DevMat { buf: d.buf, offset: d.offset + e * len });
        TRef { start: self.start + e * len, len, ty: self.ty, rows, cols: self.cols, dev }
    }
}

enum Ffn {
    Dense { gate: TRef, up: TRef, down: TRef },
    Moe { router: TRef, gate: TRef, up: TRef, down: TRef, shared: Option<Box<Shared>> },
}

/// A shared expert that every token goes through, weighted by sigmoid(gate . x) (Qwen 2 / 3.5 MoE).
struct Shared {
    gate: TRef,
    up: TRef,
    down: TRef,
    /// one weight per embedding value
    gate_inp: Vec<f32>,
}

struct Layer {
    /// norm before attention / feed-forward (OLMo 2 has none: it normalises after)
    attn_norm: Option<Vec<f32>>,
    wq: TRef,
    wk: TRef,
    wv: TRef,
    wo: TRef,
    bq: Option<Vec<f32>>,
    bk: Option<Vec<f32>>,
    bv: Option<Vec<f32>>,
    q_norm: Option<Vec<f32>>,
    k_norm: Option<Vec<f32>>,
    attn_post_norm: Option<Vec<f32>>,
    ffn_norm: Option<Vec<f32>>,
    ffn_post_norm: Option<Vec<f32>>,
    ffn: Ffn,
    /// attention output bias (Granite)
    bo: Option<Vec<f32>>,
    /// sliding-window attention layer
    swa: bool,
    /// rotary embedding on this layer (SmolLM3 skips every 4th)
    rope: bool,
    /// the Q product gives a query and a gate per head (Qwen 3.5): attention output *= sigmoid(gate)
    gate_q: bool,
    /// a gated delta-net layer instead of attention (then wq..wo are not used)
    gdn: Option<Gdn>,
    /// head size of this layer (Gemma 4: sliding and full layers differ)
    hd: usize,
    /// read the KV cache of that layer and keep none (Gemma 4's last layers)
    kv_src: Option<usize>,
    /// RMS-normalise V per head, without a weight (Gemma 4)
    v_norm: bool,
    /// the layer's output (the whole residual stream) is multiplied by this
    out_scale: f32,
    /// per-layer token embedding branch (Gemma 4)
    ple: Option<Ple>,
    /// key/value heads of this layer
    n_kv: usize,
    /// Gemma 4 MoE: experts beside the dense feed-forward
    moe2: Option<Box<G4Moe>>,
    /// hyper-connection mixers before attention and before the feed-forward (Qwen 4; they replace the norms)
    hc: Option<Box<[HcMix; 2]>>,
    /// adds the n-gram hash embedding before the attention mixer (Qwen 4)
    qple: Option<Box<QPle>>,
    /// sparse attention indexer (Qwen 4's full-attention layers)
    qsa: Option<Box<Qsa>>,
}

/// Gemma 4's expert block: router on rms_norm(x) * in_scale (already / sqrt(n_embd)), softmax, top k renormalised;
/// gate and up fused per expert (gate rows first), each expert's output times its down_scale; own pre/post norms.
struct G4Moe {
    router: TRef,
    in_scale: Vec<f32>,
    gate_up: TRef,
    down: TRef,
    /// rows of one expert's gate (and of its up)
    ff: usize,
    down_scale: Vec<f32>,
    pre_norm: Vec<f32>,
    post_norm_1: Vec<f32>,
    post_norm_2: Vec<f32>,
}

/// Gemma 4's per-layer input branch: x += norm(proj(gelu(inp_gate x) * per-layer input)).
struct Ple {
    inp_gate: TRef,
    proj: TRef,
    post_norm: Vec<f32>,
}

/// A hyper-connection mixer (Qwen 4), before each block: the residual is `hc` streams of n_embd. Each stream is
/// RMS-normalised (its own weights), every value gated by sigmoid(up(silu(down(xn) / hc))), and the streams averaged
/// into the block's input. The block's output goes back into stream s times 2 sigmoid(inject_s / hc).
struct HcMix {
    /// hc * n_embd norm weights, stream after stream
    norm: Vec<f32>,
    /// low-rank rows, then (merged tensor) the hc inject rows
    down: TRef,
    /// rows of `down` that are the low-rank part
    lr: usize,
    /// separate inject rows, when not merged into `down`; neither: no inject (the final mixer)
    inject: Option<TRef>,
    up: TRef,
}

/// Qwen 4's n-gram hash embedding: every token looks up `heads` rows of a big table, picked by hashes of the token
/// and the `ngram - 1` tokens before it (an EOS or the start cuts the window).
struct PleHash {
    table: TRef,
    ngram: usize,
    per_gram: usize,
    eos: u32,
    mult: Vec<u64>,
    offsets: Vec<u64>,
    vocab: Vec<u64>,
    /// conv taps, spaced `ngram` tokens apart
    kernel: usize,
}

/// The layer that adds the hash embedding (Qwen 4): a gate per stream from the key and the stream, the gated value
/// added to every stream, plus a causal depthwise conv (dilated) of its normalised copy.
struct QPle {
    key: TRef,
    value: TRef,
    norm_key: Vec<f32>,
    norm_query: Vec<f32>,
    norm_conv: Vec<f32>,
    /// conv[channel * kernel + tap]
    conv: Vec<f32>,
}

/// Qwen 4's sparse attention (QSA): an indexer scores blocks of `kpool` cached tokens, and a token attends only to
/// the `top` best blocks it can see plus its own unfinished block. Block key = the mean of its tokens' raw keys, RMS
/// normalised, rotated to the block's first position; score = sum over heads of relu(q_h . key) / sqrt(dim).
struct Qsa {
    q_proj: TRef,
    k_proj: TRef,
    q_norm: Vec<f32>,
    k_norm: Vec<f32>,
}

/// QSA sizes, the same for every layer.
#[derive(Clone, Copy)]
struct QsaCfg {
    kpool: usize,
    /// blocks attended to (indexer top_k / kpool)
    top: usize,
    heads: usize,
    dim: usize,
}

/// Weights of one gated delta-net layer.
struct Gdn {
    /// conv channels: q, k, v
    qkv: TRef,
    /// output gate
    z: TRef,
    beta: TRef,
    alpha: TRef,
    /// depthwise causal conv taps: conv[channel * d_conv + tap]
    conv: Vec<f32>,
    dt_bias: Vec<f32>,
    /// -exp(A_log)
    a: Vec<f32>,
    /// RMS norm weights of one value head
    norm: Vec<f32>,
    out: TRef,
    /// output gate sigmoid(z) instead of silu(z) (Qwen 4)
    sig_gate: bool,
}

pub struct Model {
    /// the model's file, or all files of a split model as one range of bytes
    map: Maps,
    pub gguf: Gguf,
    pub arch: Arch,
    pub hp: HParams,
    pub tokenizer: Tokenizer,
    embd: TRef,
    output: TRef,
    output_norm: Vec<f32>,
    rope_freqs: Option<Vec<f32>>,
    layers: Vec<Layer>,
    /// multiply the token embedding by this (Gemma: sqrt(n_embd))
    emb_scale: Option<f32>,
    /// GELU (tanh) instead of SiLU in the gated feed-forward
    gelu: bool,
    attn_scale: f32,
    /// tanh soft-capping of attention scores / final logits (Gemma 2)
    attn_softcap: Option<f32>,
    final_softcap: Option<f32>,
    /// Granite: residual branches scaled, logits divided
    residual_scale: f32,
    logit_scale: f32,
    /// Q/K norm over the whole vector instead of per head (OLMo 2)
    qk_norm_full: bool,
    gpu: Option<Arc<dyn Backend>>,
    /// layers whose weights are on the GPU (the first `gpu_layers`), and whether the output matrix is
    pub gpu_layers: usize,
    pub gpu_output: bool,
    /// small weights on the GPU too, when the whole model runs there (one wait per forward pass)
    full_gpu: Option<GpuModel>,
    /// Gemma 4 per-layer inputs: token table [vocab][n_layer * width], projection of the embedding, its norm
    ple_embd: Option<TRef>,
    ple_proj: Option<TRef>,
    ple_proj_norm: Vec<f32>,
    /// Qwen 4: the final mixer (it is the output norm) and the n-gram hash table
    hc_head: Option<HcMix>,
    hash: Option<PleHash>,
    qsa: Option<QsaCfg>,
}

/// Small weights of a gated delta-net layer on the GPU.
struct GpuGdn {
    conv_w: DevF,
    dt: DevF,
    a: DevF,
    norm: DevF,
}

struct GpuLayer {
    gdn: Option<GpuGdn>,
    attn_norm: DevF,
    ffn_norm: DevF,
    q_norm: Option<DevF>,
    k_norm: Option<DevF>,
    attn_post: Option<DevF>,
    ffn_post: Option<DevF>,
    bq: Option<DevF>,
    bk: Option<DevF>,
    bv: Option<DevF>,
    /// the feed-forward (routed experts) runs on the CPU: the GPU pass hands the normed activations over and takes
    /// the result back (MoE models bigger than the GPU)
    cpu_ffn: bool,
    /// Gemma 4: the per-layer input branch's output norm
    ple_norm: Option<DevF>,
}

struct GpuModel {
    layers: Vec<GpuLayer>,
    output_norm: DevF,
    rope_freqs: Option<DevF>,
    /// ones (the widest head): the weight of Gemma 4's V norm
    ones: Option<DevF>,
    /// Gemma 4: the per-layer inputs computed on the GPU
    ple: Option<GpuPle>,
}

/// Gemma 4's projection of the embedding into the per-layer inputs: an f16 copy of the matrix (the GPU has no
/// BF16 products) and the norm weights divided by sqrt(2).
struct GpuPle {
    proj: TRef,
    norm: DevF,
}

type Result<T> = std::result::Result<T, String>;

impl Model {
    pub fn open(path: impl AsRef<Path>) -> Result<Model> {
        Self::open_with(path, None)
    }

    /// Open with a GPU: as many layers as fit go to the GPU (in order), then the output matrix; the rest runs on
    /// the CPU.
    pub fn open_with(path: impl AsRef<Path>, gpu: Option<Arc<dyn Backend>>) -> Result<Model> {
        let mut m = Self::load(path)?;
        if let Some(g) = gpu {
            m.place(g)?;
        }
        m.prefault();
        Ok(m)
    }

    /// Map every page of the weights now when they fit in free RAM with room to spare (TESSERA_NO_PREFAULT=1:
    /// don't). Without it, generating with Qwen3.6-35B-A3B took ~8,000 page faults per token on Windows (+40 ms).
    /// Models bigger than that stay paged in on demand (no thrashing).
    fn prefault(&self) {
        if std::env::var_os("TESSERA_NO_PREFAULT").is_some() {
            return;
        }
        let len = self.map.len() as u64;
        if mmap::available_ram().is_some_and(|free| len <= free / 4 * 3) {
            self.map.prefault(self.gguf.data_offset as usize, self.map.len());
        }
    }

    fn load(path: impl AsRef<Path>) -> Result<Model> {
        let path = path.as_ref();
        let open = |p: &Path| -> Result<(Mmap, Gguf)> {
            let file = std::fs::File::open(p).map_err(|e| format!("{}: {e}", p.display()))?;
            let map = Mmap::open(&file).map_err(|e| format!("{}: could not map the file: {e}", p.display()))?;
            let g = tessera_gguf::read(&map[..], Some(map.len() as u64)).map_err(|e| format!("{}: {e}", p.display()))?;
            if g.endian == Endian::Big {
                return Err("big-endian GGUF files can't be run yet".into());
            }
            Ok((map, g))
        };
        let (map, mut gguf) = open(path)?;
        let map = match gguf.split() {
            None => Maps::new(vec![map]),
            // a split model: the first file holds the metadata; every file's tensors go into one table, their
            // offsets moved to the combined range of bytes (file i starts where file i - 1 ends)
            Some((_, count)) => {
                let paths = split::shard_paths(path)
                    .filter(|v| v.len() as u64 == count)
                    .ok_or_else(|| format!("this model is split into {count} files, but the name doesn't end in -0000N-of-{count:05}.gguf"))?;
                drop(map);
                let mut maps = Vec::with_capacity(paths.len());
                let mut base = 0u64;
                for (i, p) in paths.iter().enumerate() {
                    let (m, g) = open(p)?;
                    if g.split() != Some((i as u64, count)) {
                        return Err(format!("{}: not file {} of {count} of this model", p.display(), i + 1));
                    }
                    if i == 0 {
                        gguf = g;
                    } else {
                        for mut t in g.tensors {
                            t.offset = base + g.data_offset + t.offset - gguf.data_offset;
                            gguf.tensors.push(t);
                        }
                    }
                    base += m.len() as u64;
                    maps.push(m);
                }
                Maps::new(maps)
            }
        };
        let arch_name = gguf.architecture().unwrap_or("?").to_string();
        let arch = Arch::from_name(&arch_name).ok_or_else(|| format!("architecture \"{arch_name}\" is not supported yet (supported: {SUPPORTED})"))?;
        let tokenizer = Tokenizer::from_gguf(&gguf)?;

        let u = |k: &str| gguf.arch_key(k).and_then(|v| v.as_u64()).map(|v| v as usize);
        let f = |k: &str| gguf.arch_key(k).and_then(|v| v.as_f64()).map(|v| v as f32);
        let need = |k: &str| u(k).ok_or_else(|| format!("the file has no {arch_name}.{k}"));
        let n_embd = need("embedding_length")?;
        // MTP / next-token blocks come after the trunk and are not part of the forward pass
        let n_layer = need("block_count")? - u("nextn_predict_layers").unwrap_or(0);
        let n_head = need("attention.head_count")?;
        // KV heads: one number, or one per layer (Gemma 4 26B)
        let kv_per_layer: Option<Vec<usize>> = gguf
            .arch_key("attention.head_count_kv")
            .and_then(Value::as_array)
            .map(|a| a.iter().map(|v| v.as_u64().unwrap_or(0) as usize).collect());
        let n_head_kv = match &kv_per_layer {
            Some(v) => v.iter().copied().max().unwrap_or(n_head),
            None => u("attention.head_count_kv").unwrap_or(n_head),
        };
        if kv_per_layer.as_ref().is_some_and(|v| v.iter().any(|&k| k == 0 || n_head % k != 0)) {
            return Err("odd per-layer key/value head counts".into());
        }
        let head_dim = u("attention.key_length").unwrap_or(n_embd / n_head);
        if n_head == 0 || n_head_kv == 0 || n_head % n_head_kv != 0 {
            return Err(format!("odd head counts: {n_head} query heads, {n_head_kv} key/value heads"));
        }
        let n_expert = u("expert_count").unwrap_or(0);
        let n_expert_used = u("expert_used_count").unwrap_or(0);
        let gemma = matches!(arch, Arch::Gemma3 | Arch::Gemma2 | Arch::Gemma4);
        let rope_pos_scale = match gguf.arch_key("rope.scaling.type").and_then(|v| v.as_str()) {
            Some("linear") => f("rope.scaling.factor").filter(|v| *v > 0.0).map_or(1.0, |v| 1.0 / v),
            _ => 1.0,
        };

        let m = Loader { g: &gguf, map: &map };
        let embd = m.tref("token_embd.weight")?;
        let output = if gguf.tensor("output.weight").is_some() { m.tref("output.weight")? } else { embd };
        let n_vocab = embd.rows;
        let mut hp = HParams {
            n_vocab,
            n_embd,
            n_layer,
            n_head,
            n_head_kv,
            head_dim,
            n_ff: u("feed_forward_length").unwrap_or(0),
            eps: f("attention.layer_norm_rms_epsilon").unwrap_or(1e-5),
            rope_base: f("rope.freq_base").unwrap_or(if gemma { 1_000_000.0 } else { 10000.0 }),
            rope_dims: u("rope.dimension_count").unwrap_or(head_dim),
            ctx_train: u("context_length").unwrap_or(4096),
            n_expert,
            n_expert_used,
            window: match arch {
                Arch::Gemma3 | Arch::Gemma4 => u("attention.sliding_window"),
                Arch::Gemma2 => Some(u("attention.sliding_window").unwrap_or(4096)),
                Arch::Olmo2 => u("attention.sliding_window").filter(|w| *w > 0),
                _ => None,
            },
            rope_base_swa: f("rope.freq_base_swa").unwrap_or(if matches!(arch, Arch::Gemma3 | Arch::Gemma4) { 10000.0 } else { f("rope.freq_base").unwrap_or(10000.0) }),
            rope_pos_scale,
            rope_mscale: f("rope.scaling.attn_factor").unwrap_or(1.0),
            ssm: if matches!(arch, Arch::Qwen35 | Arch::Qwen35Moe | Arch::Qwen4) {
                Some(Ssm {
                    d_conv: need("ssm.conv_kernel")?,
                    d_inner: need("ssm.inner_size")?,
                    d_state: need("ssm.state_size")?,
                    n_group: need("ssm.group_count")?,
                    dt_rank: need("ssm.time_step_rank")?,
                })
            } else {
                None
            },
            rope_dims_swa: u("rope.dimension_count_swa").or(u("rope.dimension_count")).unwrap_or(head_dim),
            n_embd_per_layer: u("embedding_length_per_layer_input").unwrap_or(0),
            hc: if arch == Arch::Qwen4 { u("hyper_connection.count").filter(|&n| n > 1).ok_or("qwen4exp needs hyper_connection.count > 1")? } else { 0 },
        };
        // which layers are gated delta-net layers: a bool array, or every layer but each `full_attention_interval`th
        let recurrent: Vec<bool> = match (hp.ssm, gguf.arch_key("attention.recurrent_layers").and_then(Value::as_array)) {
            (None, _) => vec![false; n_layer],
            (Some(_), Some(a)) => (0..n_layer).map(|i| a.get(i).is_some_and(|v| v.as_bool().unwrap_or_else(|| v.as_u64().unwrap_or(0) != 0))).collect(),
            (Some(_), None) => {
                let every = u("full_attention_interval").unwrap_or(4).max(1);
                (0..n_layer).map(|i| (i + 1) % every != 0).collect()
            }
        };
        if let Some(ss) = hp.ssm {
            if ss.d_inner != ss.dt_rank * ss.d_state || ss.dt_rank % ss.n_group.max(1) != 0 || ss.d_conv < 2 || ss.d_conv > 9 {
                return Err(format!("unexpected gated delta-net sizes: {ss:?}"));
            }
        }
        // sliding-window layers: (i % p) < p - 1 (Gemma 3: 5 of 6, Gemma 2: every other, OLMo 3: 3 of 4)
        let swa_pattern = match arch {
            Arch::Gemma3 => 6,
            Arch::Gemma2 => 2,
            _ => 4,
        };
        let n_ff_key = u("feed_forward_length").unwrap_or(0);
        // Gemma 4: sliding layers from a bool array, their own head size; the last `shared_kv_layers` layers read the
        // KV cache of the last layer with their own KV and the same kind (llama.cpp kv_source)
        let swa_array: Option<Vec<bool>> = (arch == Arch::Gemma4)
            .then(|| gguf.arch_key("attention.sliding_window_pattern").and_then(Value::as_array).map(|a| a.iter().map(|v| v.as_bool().unwrap_or(false)).collect()))
            .flatten();
        let head_dim_swa = u("attention.key_length_swa").unwrap_or(head_dim);
        let n_kv_start = n_layer - u("attention.shared_kv_layers").unwrap_or(0).min(n_layer);
        // Qwen 4 sparse attention: layers with a compress ratio (one block size for all) and indexer weights
        let ratios: Vec<usize> = gguf
            .arch_key("attention.compress_ratios")
            .and_then(Value::as_array)
            .map(|a| a.iter().map(|v| v.as_u64().unwrap_or(0) as usize).collect())
            .unwrap_or_default();
        let qsa_cfg = match ratios.iter().take(n_layer).copied().filter(|&r| r > 0).max() {
            Some(kpool) if arch == Arch::Qwen4 => {
                let top_k = need("attention.indexer.top_k")?;
                if ratios.iter().take(n_layer).any(|&r| r != 0 && r != kpool) || kpool < 2 || top_k % kpool != 0 {
                    return Err(format!("odd sparse attention settings: compress ratios {ratios:?}, top_k {top_k}"));
                }
                Some(QsaCfg { kpool, top: top_k / kpool, heads: need("attention.indexer.head_count")?, dim: need("attention.indexer.key_length")? })
            }
            _ => None,
        };
        let mut qk_norm_full = false;
        let mut layers = Vec::with_capacity(n_layer);
        for i in 0..n_layer {
            let t = |s: &str| format!("blk.{i}.{s}");
            // Gemma 4 MoE: the dense FFN stays (the layer's `ffn`) and the experts run beside it
            let moe2 = if arch == Arch::Gemma4 && gguf.tensor(&t("ffn_gate_inp.weight")).is_some() {
                if n_expert == 0 || n_expert_used == 0 || n_expert_used > n_expert {
                    return Err(format!("layer {i} has experts but the file gives {n_expert} experts, {n_expert_used} used"));
                }
                let gate_up = m.tref(&t("ffn_gate_up_exps.weight"))?;
                let down = m.tref(&t("ffn_down_exps.weight"))?;
                let ff = gate_up.rows / n_expert / 2;
                if gate_up.cols != n_embd || gate_up.rows != 2 * ff * n_expert || down.rows != n_embd * n_expert || down.cols != ff {
                    return Err(format!("layer {i}: expert tensors have unexpected shapes"));
                }
                let isq = 1.0 / (n_embd as f32).sqrt();
                Some(Box::new(G4Moe {
                    router: m.mat(&t("ffn_gate_inp.weight"), n_expert, n_embd)?,
                    in_scale: m.vec(&t("ffn_gate_inp.scale"), n_embd)?.into_iter().map(|v| v * isq).collect(),
                    gate_up,
                    down,
                    ff,
                    down_scale: m.opt_vec(&t("ffn_down_exps.scale"), n_expert)?.unwrap_or_else(|| vec![1.0; n_expert]),
                    pre_norm: m.vec(&t("pre_ffw_norm_2.weight"), n_embd)?,
                    post_norm_1: m.vec(&t("post_ffw_norm_1.weight"), n_embd)?,
                    post_norm_2: m.vec(&t("post_ffw_norm_2.weight"), n_embd)?,
                }))
            } else {
                None
            };
            let ffn = if moe2.is_none() && gguf.tensor(&t("ffn_gate_inp.weight")).is_some() {
                if n_expert == 0 || n_expert_used == 0 || n_expert_used > n_expert {
                    return Err(format!("layer {i} has experts but the file gives {n_expert} experts, {n_expert_used} used"));
                }
                let (router, gate, up, down) = (m.tref(&t("ffn_gate_inp.weight"))?, m.tref(&t("ffn_gate_exps.weight"))?, m.tref(&t("ffn_up_exps.weight"))?, m.tref(&t("ffn_down_exps.weight"))?);
                let ff = gate.rows / n_expert;
                if router.rows != n_expert || router.cols != n_embd || gate.cols != n_embd || up.rows != gate.rows || down.rows != n_embd * n_expert || down.cols != ff {
                    return Err(format!("layer {i}: expert tensors have unexpected shapes"));
                }
                let shared = if gguf.tensor(&t("ffn_up_shexp.weight")).is_some() {
                    let (sg, su, sd) = (m.tref(&t("ffn_gate_shexp.weight"))?, m.tref(&t("ffn_up_shexp.weight"))?, m.tref(&t("ffn_down_shexp.weight"))?);
                    if sg.cols != n_embd || su.rows != sg.rows || sd.rows != n_embd || sd.cols != sg.rows {
                        return Err(format!("layer {i}: shared expert tensors have unexpected shapes"));
                    }
                    Some(Box::new(Shared { gate: sg, up: su, down: sd, gate_inp: m.vec(&t("ffn_gate_inp_shexp.weight"), n_embd)? }))
                } else {
                    None
                };
                Ffn::Moe { router, gate, up, down, shared }
            } else {
                let (gate, up, down) = if gguf.tensor(&t("ffn_gate.weight")).is_some() {
                    (m.tref(&t("ffn_gate.weight"))?, m.tref(&t("ffn_up.weight"))?, m.tref(&t("ffn_down.weight"))?)
                } else {
                    // gate and up in one tensor (Phi-3): the first half of the rows is the gate
                    let both = m.tref(&t("ffn_up.weight"))?;
                    let ff = both.rows / 2;
                    if both.rows != 2 * ff || (n_ff_key != 0 && ff != n_ff_key) {
                        return Err(format!("layer {i}: fused ffn_up has {} rows", both.rows));
                    }
                    (both.rows_range(0, ff), both.rows_range(ff, ff), m.tref(&t("ffn_down.weight"))?)
                };
                let ff = gate.rows;
                if gate.cols != n_embd || up.rows != ff || up.cols != n_embd || down.rows != n_embd || down.cols != ff {
                    return Err(format!("layer {i}: feed-forward tensors have unexpected shapes"));
                }
                Ffn::Dense { gate, up, down }
            };
            let gate_q = matches!(arch, Arch::Qwen35 | Arch::Qwen35Moe | Arch::Qwen4);
            let swa = match &swa_array {
                Some(a) => a.get(i).copied().unwrap_or(false),
                None => hp.window.is_some() && (i % swa_pattern) < swa_pattern - 1,
            };
            let hd = if swa_array.is_some() && swa { head_dim_swa } else { head_dim };
            let n_kv = kv_per_layer.as_ref().and_then(|v| v.get(i).copied()).unwrap_or(n_head_kv);
            let (q_dim, kv_dim) = (n_head * hd, n_kv * hd);
            let gdn = if recurrent[i] {
                let ss = hp.ssm.expect("ssm sizes");
                let (conv_dim, nv) = (ss.conv_dim(), ss.dt_rank);
                let (qkv, z) = if gguf.tensor(&t("attn_qkv_gate.weight")).is_some() {
                    let both = m.mat(&t("attn_qkv_gate.weight"), conv_dim + ss.d_inner, n_embd)?;
                    (both.rows_range(0, conv_dim), both.rows_range(conv_dim, ss.d_inner))
                } else {
                    (m.mat(&t("attn_qkv.weight"), conv_dim, n_embd)?, m.mat(&t("attn_gate.weight"), ss.d_inner, n_embd)?)
                };
                let (beta, alpha) = if gguf.tensor(&t("ssm_beta_alpha.weight")).is_some() {
                    let both = m.mat(&t("ssm_beta_alpha.weight"), 2 * nv, n_embd)?;
                    (both.rows_range(0, nv), both.rows_range(nv, nv))
                } else {
                    (m.mat(&t("ssm_beta.weight"), nv, n_embd)?, m.mat(&t("ssm_alpha.weight"), nv, n_embd)?)
                };
                Some(Gdn {
                    qkv,
                    z,
                    beta,
                    alpha,
                    conv: m.vec(&t("ssm_conv1d.weight"), ss.d_conv * conv_dim)?,
                    dt_bias: m.vec(&t("ssm_dt.bias"), nv)?,
                    a: m.vec(&t("ssm_a"), nv)?,
                    norm: m.vec(&t("ssm_norm.weight"), ss.d_state)?,
                    out: m.mat(&t("ssm_out.weight"), n_embd, ss.d_inner)?,
                    sig_gate: arch == Arch::Qwen4,
                })
            } else {
                None
            };
            // Q, K and V in one tensor (Phi-3)
            let (wq, wk, wv) = if let Some(g) = &gdn {
                // not used by delta-net layers
                (g.out, g.out, g.out)
            } else if gate_q {
                (m.mat(&t("attn_q.weight"), 2 * q_dim, n_embd)?, m.mat(&t("attn_k.weight"), kv_dim, n_embd)?, m.mat(&t("attn_v.weight"), kv_dim, n_embd)?)
            } else if gguf.tensor(&t("attn_qkv.weight")).is_some() {
                let qkv = m.mat(&t("attn_qkv.weight"), q_dim + 2 * kv_dim, n_embd)?;
                (qkv.rows_range(0, q_dim), qkv.rows_range(q_dim, kv_dim), qkv.rows_range(q_dim + kv_dim, kv_dim))
            } else {
                let wk = m.mat(&t("attn_k.weight"), kv_dim, n_embd)?;
                // no V weight (Gemma 4 full-attention layers): V is the K projection (normalised without a weight)
                let wv = if gguf.tensor(&t("attn_v.weight")).is_none() && arch == Arch::Gemma4 { wk } else { m.mat(&t("attn_v.weight"), kv_dim, n_embd)? };
                (m.mat(&t("attn_q.weight"), q_dim, n_embd)?, wk, wv)
            };
            let attn_norm = m.opt_vec(&t("attn_norm.weight"), n_embd)?;
            // Qwen 3.5 names its pre-FFN norm post_attention_norm
            let post_is_ffn_norm = matches!(arch, Arch::Qwen35 | Arch::Qwen35Moe | Arch::Qwen4);
            let ffn_norm = if post_is_ffn_norm { m.opt_vec(&t("post_attention_norm.weight"), n_embd)? } else { m.opt_vec(&t("ffn_norm.weight"), n_embd)? };
            // the hyper-connection mixers do the norms (Qwen 4)
            if !matches!(arch, Arch::Olmo2 | Arch::Qwen4) && (attn_norm.is_none() || ffn_norm.is_none()) {
                return Err(format!("layer {i} has no attn_norm / ffn_norm"));
            }
            // Q/K norm per head, or over the whole vector (OLMo 2)
            let qn_len = gguf.tensor(&t("attn_q_norm.weight")).map(|x| x.n_elements() as usize);
            let full = qn_len == Some(q_dim) && q_dim != hd;
            let kv_src = (arch == Arch::Gemma4 && i >= n_kv_start && n_kv_start >= 2).then(|| n_kv_start - if swa { 2 } else { 1 });
            let hc = if hp.hc > 0 {
                Some(Box::new([m.hc_mix(&t("hc_attn"), hp.hc, n_embd)?, m.hc_mix(&t("hc_ffn"), hp.hc, n_embd)?]))
            } else {
                None
            };
            let qple = if arch == Arch::Qwen4 && gguf.tensor(&t("ple_key.weight")).is_some() {
                let w = hp.hc * n_embd;
                let kernel = need("ple.conv_kernel")?;
                Some(Box::new(QPle {
                    key: m.mat(&t("ple_key.weight"), w, n_embd)?,
                    value: m.mat(&t("ple_value.weight"), n_embd, n_embd)?,
                    norm_key: m.vec(&t("ple_norm_key.weight"), w)?,
                    norm_query: m.vec(&t("ple_norm_query.weight"), w)?,
                    norm_conv: m.vec(&t("ple_norm_conv.weight"), w)?,
                    conv: m.vec(&t("ple_conv1d.weight"), kernel * w)?,
                }))
            } else {
                None
            };
            let qsa = match qsa_cfg {
                Some(c) if !recurrent[i] && ratios.get(i).is_some_and(|&r| r > 0) => Some(Box::new(Qsa {
                    q_proj: m.mat(&t("indexer.q_proj.weight"), c.heads * c.dim, n_embd)?,
                    k_proj: m.mat(&t("indexer.k_proj.weight"), c.dim, n_embd)?,
                    q_norm: m.vec(&t("indexer.q_norm.weight"), c.dim)?,
                    k_norm: m.vec(&t("indexer.k_norm.weight"), c.dim)?,
                })),
                _ => None,
            };
            let ple = if hp.n_embd_per_layer > 0 && gguf.tensor(&t("inp_gate.weight")).is_some() {
                let npl = hp.n_embd_per_layer;
                Some(Ple { inp_gate: m.mat(&t("inp_gate.weight"), npl, n_embd)?, proj: m.mat(&t("proj.weight"), n_embd, npl)?, post_norm: m.vec(&t("post_norm.weight"), n_embd)? })
            } else {
                None
            };
            layers.push(Layer {
                attn_norm,
                wq,
                wk,
                wv,
                wo: if let Some(g) = &gdn { g.out } else { m.mat(&t("attn_output.weight"), n_embd, q_dim)? },
                bq: m.opt_vec(&t("attn_q.bias"), q_dim)?,
                bk: m.opt_vec(&t("attn_k.bias"), kv_dim)?,
                bv: m.opt_vec(&t("attn_v.bias"), kv_dim)?,
                q_norm: m.opt_vec(&t("attn_q_norm.weight"), if full { q_dim } else { hd })?,
                k_norm: m.opt_vec(&t("attn_k_norm.weight"), if full { kv_dim } else { hd })?,
                attn_post_norm: if post_is_ffn_norm { None } else { m.opt_vec(&t("post_attention_norm.weight"), n_embd)? },
                ffn_norm,
                ffn_post_norm: m.opt_vec(&t("post_ffw_norm.weight"), n_embd)?,
                ffn,
                bo: m.opt_vec(&t("attn_output.bias"), n_embd)?,
                swa,
                rope: arch != Arch::SmolLM3 || (i + 1) % 4 != 0,
                gate_q,
                gdn,
                hd,
                kv_src,
                v_norm: arch == Arch::Gemma4,
                n_kv,
                moe2,
                out_scale: m.opt_vec(&t("layer_output_scale.weight"), 1)?.map_or(1.0, |v| v[0]),
                ple,
                hc,
                qple,
                qsa,
            });
            if full {
                qk_norm_full = true;
            }
        }
        if hp.n_ff == 0 {
            hp.n_ff = match &layers[0].ffn {
                Ffn::Dense { gate, .. } => gate.rows,
                Ffn::Moe { gate, .. } => gate.rows / n_expert,
            };
        }
        if embd.cols != n_embd || output.cols != n_embd {
            return Err("embedding / output tensors don't match the embedding length".into());
        }
        // Qwen 4: the final hyper-connection mixer is the output norm
        let hc_head = if hp.hc > 0 { Some(m.hc_mix("output_hc", hp.hc, n_embd)?) } else { None };
        let output_norm = if hc_head.is_some() { Vec::new() } else { m.vec("output_norm.weight", n_embd)? };
        let hash = if arch == Arch::Qwen4 && gguf.tensor("per_layer_token_embd.weight").is_some() {
            let arr = |k: &str| -> Result<Vec<u64>> {
                gguf.arch_key(k)
                    .and_then(Value::as_array)
                    .map(|a| a.iter().map(|v| v.as_u64().unwrap_or(0)).collect())
                    .ok_or_else(|| format!("the file has no {arch_name}.{k}"))
            };
            let (ngram, per_gram) = (need("ple.ngram_size")?, need("ple.heads_per_ngram")?);
            let heads = (ngram - 1) * per_gram;
            let (mult, offsets, vocab) = (arr("ple.layer_multipliers")?, arr("ple.head_offsets")?, arr("ple.head_vocab_sizes")?);
            let table = m.tref("per_layer_token_embd.weight")?;
            let rows_needed = offsets.iter().zip(&vocab).map(|(o, v)| o + v).max().unwrap_or(0);
            if !(2..=8).contains(&ngram) || mult.len() < ngram || offsets.len() < heads || vocab.len() < heads || vocab[..heads].contains(&0) {
                return Err("odd n-gram hash settings".into());
            }
            if table.cols * heads != n_embd || (table.rows as u64) < rows_needed {
                return Err("per_layer_token_embd has unexpected shape".into());
            }
            Some(PleHash { table, ngram, per_gram, eos: need("ple.eos_token_id")? as u32, mult, offsets, vocab, kernel: need("ple.conv_kernel")? })
        } else {
            None
        };
        // frequency factors: Llama 3.1 rope_freqs, Phi-3 longrope (short factors: contexts within the original length)
        let rope_freqs = match m.opt_vec("rope_freqs.weight", hp.rope_dims / 2)? {
            Some(v) => Some(v),
            None => m.opt_vec("rope_factors_short.weight", hp.rope_dims / 2)?,
        };
        let (ple_embd, ple_proj, ple_proj_norm) = if arch == Arch::Gemma4 && hp.n_embd_per_layer > 0 && gguf.tensor("per_layer_token_embd.weight").is_some() {
            let w = hp.n_embd_per_layer * n_layer;
            let pe = m.tref("per_layer_token_embd.weight")?;
            if pe.cols != w || pe.rows != n_vocab {
                return Err("per_layer_token_embd has unexpected shape".into());
            }
            (Some(pe), Some(m.mat("per_layer_model_proj.weight", w, n_embd)?), m.vec("per_layer_proj_norm.weight", hp.n_embd_per_layer)?)
        } else {
            (None, None, Vec::new())
        };
        let granite = arch == Arch::Granite;
        let gemma2_27b = arch == Arch::Gemma2 && n_layer == 46;
        let emb_scale = if gemma {
            Some((n_embd as f32).sqrt())
        } else if granite {
            f("embedding_scale")
        } else {
            None
        };
        let attn_scale = match (granite, f("attention.scale")) {
            (true, Some(s)) => s,
            _ if gemma2_27b => 1.0 / ((n_embd / n_head) as f32).sqrt(),
            // Gemma 4: q and k are RMS-normalised, no 1/sqrt(d)
            _ if arch == Arch::Gemma4 => 1.0,
            _ => 1.0 / (head_dim as f32).sqrt(),
        };
        let attn_softcap = f("attn_logit_softcapping").filter(|v| *v > 0.0);
        let final_softcap = f("final_logit_softcapping").filter(|v| *v > 0.0);
        let residual_scale = if granite { f("residual_scale").unwrap_or(1.0) } else { 1.0 };
        let logit_scale = if granite { f("logit_scale").unwrap_or(1.0) } else { 1.0 };
        Ok(Model {
            map,
            gguf,
            arch,
            hp,
            tokenizer,
            embd,
            output,
            output_norm,
            rope_freqs,
            layers,
            emb_scale,
            gelu: gemma,
            attn_scale,
            attn_softcap,
            final_softcap,
            residual_scale,
            logit_scale,
            qk_norm_full,
            gpu: None,
            gpu_layers: 0,
            gpu_output: false,
            full_gpu: None,
            ple_embd,
            ple_proj,
            ple_proj_norm,
            hc_head,
            hash,
            qsa: qsa_cfg,
        })
    }

    /// Bytes of a layer's weight matrices.
    fn layer_bytes(l: &Layer) -> u64 {
        let mixer: usize = match &l.gdn {
            Some(gd) => [gd.qkv, gd.z, gd.beta, gd.alpha, gd.out].iter().map(|t| t.len).sum(),
            None => [l.wq, l.wk, l.wv, l.wo].iter().map(|t| t.len).sum(),
        };
        let ffn: usize = match &l.ffn {
            Ffn::Dense { gate, up, down } => gate.len + up.len + down.len,
            Ffn::Moe { router, gate, up, down, shared } => {
                router.len + gate.len + up.len + down.len + shared.as_ref().map_or(0, |sh| sh.gate.len + sh.up.len + sh.down.len)
            }
        };
        let ple = l.ple.as_ref().map_or(0, |p| p.inp_gate.len + p.proj.len);
        (mixer + ffn + ple) as u64
    }

    /// Upload weights to the GPU while they fit (leaving room for the GPU's own needs).
    fn place(&mut self, g: Arc<dyn Backend>) -> Result<()> {
        const RESERVE: u64 = 400 << 20;
        let mut free = g.free_memory().saturating_sub(RESERVE);
        let fits = |t: &TRef, free: u64| g.supports(t.ty) && (t.len as u64) <= free;
        let map = &self.map;
        let up = |t: &mut TRef, free: &mut u64| -> Result<()> {
            let buf = g.upload(map.bytes(t.start, t.len))?;
            t.dev = Some(DevMat { buf, offset: 0 });
            *free -= t.len as u64;
            Ok(())
        };
        // TESSERA_GPU_LAYERS=N: at most N layers on the GPU (to test the split, or leave VRAM for something else)
        let max_layers = std::env::var("TESSERA_GPU_LAYERS").ok().and_then(|v| v.parse::<usize>().ok()).unwrap_or(usize::MAX);
        // Mixture-of-experts models bigger than the GPU: everything but the routed experts goes first (attention,
        // delta-net, router, shared expert, then the output), the experts fill what is left, in layer order; the
        // rest of the experts run on the CPU (Strata-style split). Each token reads only a few experts, so the
        // per-token work that is the same for every token is what the GPU should hold.
        let total: u64 = self.layers.iter().map(Self::layer_bytes).sum::<u64>() + self.output.len as u64;
        let moe = self.layers.iter().any(|l| matches!(l.ffn, Ffn::Moe { .. }));
        let hybrid = moe && total > free && std::env::var_os("TESSERA_MOE_IN_ORDER").is_none();
        if hybrid {
            for layer in self.layers.iter_mut().take(max_layers) {
                let mut ts: Vec<&mut TRef> = match &mut layer.gdn {
                    Some(gd) => vec![&mut gd.qkv, &mut gd.z, &mut gd.beta, &mut gd.alpha, &mut gd.out],
                    None => vec![&mut layer.wq, &mut layer.wk, &mut layer.wv, &mut layer.wo],
                };
                match &mut layer.ffn {
                    Ffn::Dense { gate, up, down } => ts.extend([gate, up, down]),
                    Ffn::Moe { router, shared, .. } => {
                        ts.push(router);
                        if let Some(sh) = shared {
                            ts.extend([&mut sh.gate, &mut sh.up, &mut sh.down]);
                        }
                    }
                }
                if let Some(p) = &mut layer.ple {
                    ts.extend([&mut p.inp_gate, &mut p.proj]);
                }
                for t in ts {
                    if fits(t, free) {
                        up(t, &mut free)?;
                    }
                }
            }
            if fits(&self.output, free) {
                let mut o = self.output;
                up(&mut o, &mut free)?;
                self.output = o;
            }
            let mut in_order = true;
            for layer in self.layers.iter_mut().take(max_layers) {
                let all_up = |l: &Layer| -> bool {
                    let mixer = match &l.gdn {
                        Some(gd) => [gd.qkv, gd.z, gd.beta, gd.alpha, gd.out].iter().all(|t| t.dev.is_some()),
                        None => [l.wq, l.wk, l.wv, l.wo].iter().all(|t| t.dev.is_some()),
                    };
                    mixer
                        && match &l.ffn {
                            Ffn::Dense { gate, up, down } => [gate, up, down].iter().all(|t| t.dev.is_some()),
                            Ffn::Moe { router, gate, up, down, shared } => {
                                [router, gate, up, down].iter().all(|t| t.dev.is_some())
                                    && shared.as_ref().map_or(true, |sh| [sh.gate, sh.up, sh.down].iter().all(|t| t.dev.is_some()))
                            }
                        }
                };
                if let Ffn::Moe { router, gate: eg, up: eu, down: ed, shared } = &mut layer.ffn {
                    let need = (eg.len + eu.len + ed.len) as u64;
                    // experts the GPU can't run as a whole layer (a shared expert, an unsupported type) stay in RAM:
                    // the CPU runs them faster than one GPU round trip per product
                    let runs = shared.is_none() && g.graph().is_some_and(|gr| gr.moe_ok(router.ty, eg.ty, eu.ty, ed.ty));
                    if runs && need <= free && [&*eg, &*eu, &*ed].iter().all(|t| fits(t, free)) {
                        for t in [eg, eu, ed] {
                            up(t, &mut free)?;
                        }
                    }
                }
                in_order &= all_up(layer);
                if in_order {
                    self.gpu_layers += 1;
                }
            }
            self.gpu_output = self.output.dev.is_some();
        }
        for layer in self.layers.iter_mut() {
            if hybrid {
                break;
            }
            if self.gpu_layers >= max_layers {
                break;
            }
            let mut ts: Vec<&mut TRef> = match &mut layer.gdn {
                Some(gd) => vec![&mut gd.qkv, &mut gd.z, &mut gd.beta, &mut gd.alpha, &mut gd.out],
                None => vec![&mut layer.wq, &mut layer.wk, &mut layer.wv, &mut layer.wo],
            };
            match &mut layer.ffn {
                Ffn::Dense { gate, up, down } => ts.extend([gate, up, down]),
                Ffn::Moe { router, gate, up, down, shared } => {
                    ts.extend([router, gate, up, down]);
                    if let Some(sh) = shared {
                        ts.extend([&mut sh.gate, &mut sh.up, &mut sh.down]);
                    }
                }
            }
            if let Some(p) = &mut layer.ple {
                ts.extend([&mut p.inp_gate, &mut p.proj]);
            }
            let need: u64 = ts.iter().map(|t| t.len as u64).sum();
            if need > free || !ts.iter().all(|t| fits(t, free)) {
                break;
            }
            for t in ts {
                up(t, &mut free)?;
            }
            self.gpu_layers += 1;
        }
        if self.gpu_layers == self.layers.len() && self.output.dev.is_none() && fits(&self.output, free) {
            let mut o = self.output;
            up(&mut o, &mut free)?;
            self.output = o;
            self.gpu_output = true;
        }
        // the backend runs whole layers: the uploaded (dense) layers run fully on the GPU, the rest on the CPU, with
        // one hop of the activations in between (Strata-style split)
        // (a final logit softcap is applied on the CPU to the logits the GPU hands back)
        let plain = self.attn_softcap.is_none() && self.residual_scale == 1.0 && self.logit_scale == 1.0 && !self.qk_norm_full;
        let gdn_d = self.hp.ssm.map_or(0, |ss| ss.d_state);
        let mixer_ok = |l: &Layer| (l.gdn.is_none() && !l.gate_q) || g.graph().is_some_and(|gr| gr.gdn_ok(if l.gdn.is_some() { gdn_d } else { 64 }));
        let ffn_ok = |f: &Ffn| match f {
            Ffn::Dense { .. } => true,
            Ffn::Moe { router, gate, up, down, shared } => shared.is_none() && g.graph().is_some_and(|gr| gr.moe_ok(router.ty, gate.ty, up.ty, down.ty)),
        };
        let on_gpu = |ts: &[TRef]| ts.iter().all(|t| t.dev.is_some());
        let mixer_up = |l: &Layer| match &l.gdn {
            Some(gd) => on_gpu(&[gd.qkv, gd.z, gd.beta, gd.alpha, gd.out]),
            None => on_gpu(&[l.wq, l.wk, l.wv, l.wo]),
        };
        // the GPU runs this layer's experts itself (else, in hybrid mode, they are handed to the CPU)
        let ffn_gpu = |l: &Layer| match &l.ffn {
            Ffn::Dense { gate, up, down } => on_gpu(&[*gate, *up, *down]),
            Ffn::Moe { router, gate, up, down, .. } => ffn_ok(&l.ffn) && on_gpu(&[*router, *gate, *up, *down]),
        };
        // Gemma 4: wide heads, the per-layer input branch (its products on the GPU) and the output scale; not yet:
        // its experts (moe2) and Qwen 4's mixers / hash embedding / sparse attention
        let gemma4_ok = |l: &Layer| {
            g.graph().is_some_and(|gr| gr.attn_hd_ok(l.hd) && (l.out_scale == 1.0 || gr.can_scale()) && (l.ple.is_none() || gr.can_glu_rows()))
                && l.ple.as_ref().map_or(true, |p| p.inp_gate.dev.is_some() && p.proj.dev.is_some())
        };
        let base_ok = |l: &Layer| {
            mixer_ok(l)
                && l.attn_norm.is_some()
                && l.ffn_norm.is_some()
                && l.bo.is_none()
                && l.moe2.is_none()
                && l.hc.is_none()
                && l.qple.is_none()
                && l.qsa.is_none()
                && gemma4_ok(l)
        };
        let mut graph_n = if !plain {
            0
        } else if hybrid {
            self.layers.iter().take_while(|l| base_ok(l) && mixer_up(l) && (ffn_gpu(l) || matches!(l.ffn, Ffn::Moe { .. }))).count()
        } else {
            self.layers[..self.gpu_layers].iter().take_while(|l| ffn_ok(&l.ffn) && base_ok(l)).count()
        };
        // a layer that reads another layer's KV cache (Gemma 4) runs on the same side as that layer
        while let Some(src) = self.layers[graph_n..].iter().filter_map(|l| l.kv_src).filter(|&s| s < graph_n).min() {
            graph_n = src;
        }
        if graph_n > 0 && std::env::var_os("TESSERA_NO_FULL_GPU").is_none() {
            if let Some(gr) = g.graph() {
                let put = |v: &[f32]| -> Result<DevF> {
                    let d = gr.alloc(v.len())?;
                    gr.write(d, v)?;
                    Ok(d)
                };
                let opt = |v: &Option<Vec<f32>>| -> Result<Option<DevF>> { v.as_deref().map(put).transpose() };
                let mut layers = Vec::with_capacity(graph_n);
                for l in &self.layers[..graph_n] {
                    layers.push(GpuLayer {
                        attn_norm: put(l.attn_norm.as_deref().unwrap())?,
                        ffn_norm: put(l.ffn_norm.as_deref().unwrap())?,
                        q_norm: opt(&l.q_norm)?,
                        k_norm: opt(&l.k_norm)?,
                        attn_post: opt(&l.attn_post_norm)?,
                        ffn_post: opt(&l.ffn_post_norm)?,
                        bq: opt(&l.bq)?,
                        bk: opt(&l.bk)?,
                        bv: opt(&l.bv)?,
                        gdn: match &l.gdn {
                            Some(gd) => Some(GpuGdn { conv_w: put(&gd.conv)?, dt: put(&gd.dt_bias)?, a: put(&gd.a)?, norm: put(&gd.norm)? }),
                            None => None,
                        },
                        cpu_ffn: !ffn_gpu(l),
                        ple_norm: match &l.ple {
                            Some(p) => Some(put(&p.post_norm)?),
                            None => None,
                        },
                    });
                }
                let gl = &self.layers[..graph_n];
                let ones = match gl.iter().filter(|l| l.v_norm).map(|l| l.hd).max() {
                    Some(hd) => Some(put(&vec![1.0; hd])?),
                    None => None,
                };
                // Gemma 4: the projection of the embedding into the per-layer inputs runs on the GPU too
                // (TESSERA_PLE_CPU=1: on the CPU)
                let ple = match self.ple_proj {
                    Some(pp) if gl.iter().any(|l| l.ple.is_some()) && std::env::var_os("TESSERA_PLE_CPU").is_none() => {
                        let raw = self.map.bytes(pp.start, pp.len);
                        let f16 = |f: &dyn Fn(&[u8]) -> f32, w: usize| -> Vec<u8> {
                            raw.chunks_exact(w).flat_map(|c| tessera_cpu::half::f32_to_f16(f(c)).to_le_bytes()).collect()
                        };
                        let bytes: Option<Vec<u8>> = match pp.ty {
                            GgmlType::Bf16 => Some(f16(&|c| tessera_cpu::half::bf16_to_f32(u16::from_le_bytes([c[0], c[1]])), 2)),
                            GgmlType::F32 => Some(f16(&|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]), 4)),
                            GgmlType::F16 => Some(raw.to_vec()),
                            _ => None,
                        };
                        match bytes.filter(|_| g.supports(GgmlType::F16)) {
                            Some(b) => {
                                let dev = Some(DevMat { buf: g.upload(&b)?, offset: 0 });
                                let norm: Vec<f32> = self.ple_proj_norm.iter().map(|v| v * std::f32::consts::FRAC_1_SQRT_2).collect();
                                Some(GpuPle { proj: TRef { start: 0, len: b.len(), ty: GgmlType::F16, rows: pp.rows, cols: pp.cols, dev }, norm: put(&norm)? })
                            }
                            None => None,
                        }
                    }
                    _ => None,
                };
                self.full_gpu = Some(GpuModel { layers, output_norm: put(&self.output_norm)?, rope_freqs: opt(&self.rope_freqs)?, ones, ple });
            }
        }
        self.gpu = Some(g);
        Ok(())
    }

    /// Name of the GPU in use and how much of the model is on it.
    pub fn gpu_summary(&self) -> Option<String> {
        let g = self.gpu.as_ref()?;
        Some(format!(
            "{} | {}/{} layers{} on the GPU{}",
            g.name(),
            self.gpu_layers,
            self.layers.len(),
            if self.gpu_output { " + output" } else { "" },
            match &self.full_gpu {
                Some(g) if g.layers.iter().any(|l| l.cpu_ffn) => {
                    format!(", layers 1-{} on the GPU with {} layers' experts on the CPU", g.layers.len(), g.layers.iter().filter(|l| l.cpu_ffn).count())
                }
                Some(g) if g.layers.len() == self.layers.len() && self.gpu_output => ", whole forward pass there".to_string(),
                Some(g) => format!(", layers 1-{} run fully on the GPU, the rest on the CPU", g.layers.len()),
                None => String::new(),
            }
        ))
    }

    /// out = W x for each activation, on the GPU when W is there.
    fn mm(&self, t: TRef, xs: &[&Act], out: &mut [f32]) -> Result<()> {
        if let (Some(d), Some(g)) = (t.dev, &self.gpu) {
            let mut x = Vec::with_capacity(xs.len() * t.cols);
            for a in xs {
                x.extend_from_slice(&a.f);
            }
            return g.matmul(d, t.ty, t.rows, t.cols, &x, xs.len(), out);
        }
        ops::matmul_refs(&self.qm(t), xs, out);
        Ok(())
    }

    fn qm(&self, t: TRef) -> QMatrix<'_> {
        QMatrix::new(t.ty, t.rows, t.cols, self.map.bytes(t.start, t.len)).expect("checked when loading")
    }

    /// Bytes of weights.
    pub fn weight_bytes(&self) -> u64 {
        self.gguf.tensor_bytes()
    }
}

struct Loader<'a> {
    g: &'a Gguf,
    map: &'a Maps,
}

impl Loader<'_> {
    fn tref(&self, name: &str) -> Result<TRef> {
        let t = self.g.tensor(name).ok_or_else(|| format!("the model has no tensor \"{name}\""))?;
        if !quant::supported(t.ty) {
            return Err(format!(
                "tensor \"{name}\" is {}, which this version can't run yet (it runs F32, F16, BF16, Q4_0, Q4_1, Q5_0, Q5_1, Q8_0, Q2_K-Q6_K, IQ4_NL, IQ4_XS)",
                t.ty
            ));
        }
        let cols = t.dims[0] as usize;
        let rows = t.dims[1..].iter().product::<u64>() as usize;
        let start = (self.g.data_offset + t.offset) as usize;
        let len = t.n_bytes() as usize;
        if self.map.get(start, len).is_none() {
            return Err(format!("tensor \"{name}\" reaches past the end of its file"));
        }
        Ok(TRef { start, len, ty: t.ty, rows, cols, dev: None })
    }

    fn mat(&self, name: &str, rows: usize, cols: usize) -> Result<TRef> {
        let t = self.tref(name)?;
        if t.rows != rows || t.cols != cols {
            return Err(format!("tensor \"{name}\" is {}x{}, expected {rows}x{cols}", t.rows, t.cols));
        }
        Ok(t)
    }

    fn vec(&self, name: &str, len: usize) -> Result<Vec<f32>> {
        let t = self.tref(name)?;
        if t.rows * t.cols != len {
            return Err(format!("tensor \"{name}\" has {} values, expected {len}", t.rows * t.cols));
        }
        let mut out = vec![0f32; len];
        quant::dequantize(t.ty, self.map.bytes(t.start, t.len), &mut out);
        Ok(out)
    }

    /// A hyper-connection mixer `{p}_norm`, `{p}_down_inject` (or `{p}_down` and `{p}_inject`, or `{p}_down` alone)
    /// and `{p}_up`.
    fn hc_mix(&self, p: &str, hc: usize, ne: usize) -> Result<HcMix> {
        let w = hc * ne;
        let norm = self.vec(&format!("{p}_norm.weight"), w)?;
        let up = self.tref(&format!("{p}_up.weight"))?;
        let lr = up.cols;
        let merged = format!("{p}_down_inject.weight");
        let (down, inject) = if self.g.tensor(&merged).is_some() {
            (self.mat(&merged, lr + hc, w)?, None)
        } else {
            let inj = format!("{p}_inject.weight");
            let inject = if self.g.tensor(&inj).is_some() { Some(self.mat(&inj, hc, w)?) } else { None };
            (self.mat(&format!("{p}_down.weight"), lr, w)?, inject)
        };
        if up.rows != w {
            return Err(format!("{p}_up is {}x{}, expected {w}x{lr}", up.rows, up.cols));
        }
        Ok(HcMix { norm, down, lr, inject, up })
    }

    fn opt_vec(&self, name: &str, len: usize) -> Result<Option<Vec<f32>>> {
        if self.g.tensor(name).is_none() {
            return Ok(None);
        }
        self.vec(name, len).map(Some)
    }
}

/// How many prompt tokens go through the model together (weights are read once per batch).
pub const MAX_BATCH: usize = 64;

/// A running conversation: the key/value cache and scratch buffers.
pub struct Session<'m> {
    m: &'m Model,
    pub n_ctx: usize,
    pub pos: usize,
    /// prompt tokens per forward pass (weights are read once per batch)
    pub batch: usize,
    k_cache: Vec<Vec<f32>>,
    v_cache: Vec<Vec<f32>>,
    /// gated delta-net layers: conv history and state
    rec: Vec<Option<Rec>>,
    logits: Vec<f32>,
    gpu: Option<GpuSession>,
    /// Qwen 4: every token so far (the hash embedding reads the ones before), and the hash branch's conv history:
    /// per channel the last (kernel - 1) * ngram inputs, oldest first
    toks: Vec<u32>,
    ple_hist: Vec<f32>,
    /// Qwen 4 sparse attention per layer: every position's raw indexer key, the finished blocks' keys, how many
    qsa_k: Vec<Vec<f32>>,
    qsa_pool: Vec<Vec<f32>>,
    qsa_np: Vec<usize>,
}

/// The running state of one gated delta-net layer.
struct Rec {
    /// the last d_conv - 1 inputs per channel: conv[channel * (d_conv - 1) + t], oldest first
    conv: Vec<f32>,
    /// per value head a d x d matrix, row j = column j of the state: s[(head * d + j) * d + i]
    s: Vec<f32>,
}

impl Rec {
    fn new(ss: &Ssm) -> Rec {
        Rec { conv: vec![0.0; (ss.d_conv - 1) * ss.conv_dim()], s: vec![0.0; ss.dt_rank * ss.d_state * ss.d_state] }
    }
}

/// Device buffers of a session running fully on the GPU (room for `cap` tokens per pass).
struct GpuSession {
    /// unique per session (its buffers), part of the key of a recorded pass
    id: u64,
    kc: Vec<DevF>,
    vc: Vec<DevF>,
    cap: usize,
    x: DevF,
    xn: DevF,
    q: DevF,
    k: DevF,
    v: DevF,
    att: DevF,
    o: DevF,
    g: DevF,
    u: DevF,
    /// values per token in g and u
    ff: usize,
    scratch: DevF,
    logits: DevF,
    /// mixture-of-experts scratch (see `MoePass`), when the GPU layers have experts
    moe: Option<MoeBufs>,
    /// Gemma 4: the per-layer inputs of this pass and the branch's scratch
    ple: Option<PleBufs>,
    /// gated delta-net: per GPU layer (conv history, state) and the scratch; gated-query scratch
    gdn: Vec<Option<(DevF, DevF)>>,
    gdn_bufs: Option<GdnBufs>,
}

struct GdnBufs {
    x: DevF,
    z: DevF,
    beta: DevF,
    alpha: DevF,
    y: DevF,
    /// gated query: [query | gate] per head, and the gate
    qg: DevF,
    gate: DevF,
    /// sizes of a conv history and of a state, in floats (to clear them)
    hist_len: usize,
    state_len: usize,
}

struct PleBufs {
    /// the per-layer inputs, [token][layer][n_embd_per_layer] (every layer, as the CPU computes them)
    inp: DevF,
    /// the branch's gate, [token][n_embd_per_layer]
    gate: DevF,
    /// the token table's rows (scaled), when the GPU computes the rest (`GpuModel::ple`)
    rows: Option<DevF>,
}

struct MoeBufs {
    logits: DevF,
    ids: DevF,
    wts: DevF,
    g: DevF,
    u: DevF,
    y: DevF,
}

impl<'m> Session<'m> {
    /// `threads`: size of the shared CPU pool (if it isn't running yet).
    pub fn new(m: &'m Model, n_ctx: usize, threads: usize) -> Session<'m> {
        tessera_cpu::pool::init(threads);
        let hp = &m.hp;
        let gpu = m.full_gpu.as_ref().and_then(|_| Self::gpu_buffers(m, n_ctx).map_err(|e| eprintln!("tessera: GPU buffers failed ({e}), running on the CPU")).ok());
        let gpu_n = if gpu.is_some() { m.full_gpu.as_ref().map_or(0, |g| g.layers.len()) } else { 0 };
        let cache_len = |l: usize| {
            let ly = &m.layers[l];
            if l < gpu_n || ly.gdn.is_some() || ly.kv_src.is_some() { 0 } else { n_ctx * ly.n_kv * ly.hd }
        };
        Session {
            gpu,
            m,
            n_ctx,
            pos: 0,
            batch: MAX_BATCH,
            k_cache: (0..hp.n_layer).map(|l| vec![0.0; cache_len(l)]).collect(),
            v_cache: (0..hp.n_layer).map(|l| vec![0.0; cache_len(l)]).collect(),
            rec: m.layers.iter().map(|l| l.gdn.as_ref().and(hp.ssm.as_ref()).map(Rec::new)).collect(),
            logits: vec![0.0; hp.n_vocab],
            toks: Vec::new(),
            ple_hist: m.hash.as_ref().map_or(Vec::new(), |h| vec![0.0; hp.hc * hp.n_embd * (h.kernel - 1) * h.ngram]),
            qsa_k: m.layers.iter().map(|l| match (&l.qsa, m.qsa) { (Some(_), Some(c)) => vec![0.0; n_ctx * c.dim], _ => Vec::new() }).collect(),
            qsa_pool: m.layers.iter().map(|l| match (&l.qsa, m.qsa) { (Some(_), Some(c)) => vec![0.0; n_ctx / c.kpool * c.dim], _ => Vec::new() }).collect(),
            qsa_np: vec![0; hp.n_layer],
        }
    }

    fn gpu_buffers(m: &Model, n_ctx: usize) -> Result<GpuSession> {
        let gr = m.gpu.as_ref().and_then(|g| g.graph()).ok_or("no GPU graph")?;
        let hp = &m.hp;
        // whole prompts in one GPU pass (weights unpacked once), within ~256 MB of attention scratch
        let cap = (256usize << 20) / (4 * hp.n_head * n_ctx.max(1));
        let (mut cap, ne, hd) = (cap.clamp(16, 512), hp.n_embd, hp.head_dim);
        let n_gpu = m.full_gpu.as_ref().map_or(0, |g| g.layers.len());
        // experts the GPU runs itself (layers that hand them to the CPU need no expert scratch and no small passes)
        let has_moe = m.full_gpu.as_ref().is_some_and(|g| m.layers.iter().zip(&g.layers).any(|(l, gl)| matches!(l.ffn, Ffn::Moe { .. }) && !gl.cpu_ffn));
        // gate/up width: the widest dense feed-forward, or a shared expert run on the GPU
        let ff = m.layers.iter().fold(hp.n_ff, |a, l| match &l.ffn {
            Ffn::Moe { shared: Some(sh), .. } => a.max(sh.gate.rows),
            Ffn::Dense { gate, .. } => a.max(gate.rows),
            _ => a,
        });
        // rows of one expert's gate/up
        let ff_e = m.layers.iter().find_map(|l| if let Ffn::Moe { gate, .. } = &l.ffn { Some(gate.rows / hp.n_expert.max(1)) } else { None }).unwrap_or(hp.n_ff);
        if has_moe {
            // every (token, expert) pair reads its expert's matrices: small passes, and the 8-bit copy of the
            // inputs stays within the backend's scratch (128 K values)
            let k = hp.n_expert_used.max(1);
            cap = ((1usize << 17) / (k * ff_e).max(ne)).clamp(1, 32);
        }
        let moe = if has_moe {
            let k = hp.n_expert_used;
            Some(MoeBufs {
                logits: gr.alloc(cap * hp.n_expert)?,
                ids: gr.alloc(cap * k)?,
                wts: gr.alloc(cap * k)?,
                g: gr.alloc(cap * k * ff_e)?,
                u: gr.alloc(cap * k * ff_e)?,
                y: gr.alloc(cap * k * ne)?,
            })
        } else {
            None
        };
        // head sizes and KV heads may differ per layer (Gemma 4): the scratch fits the widest
        let gpu_layers = &m.layers[..n_gpu];
        let q_dim = gpu_layers.iter().map(|l| hp.n_head * l.hd).max().unwrap_or(0).max(hp.n_head * hd);
        let kv_dim = gpu_layers.iter().map(|l| l.n_kv * l.hd).max().unwrap_or(0).max(hp.n_head_kv * hd);
        let mut kc = Vec::new();
        let mut vc = Vec::new();
        for l in gpu_layers {
            let kvd = l.n_kv * l.hd;
            // an f16 cache holds two values per float slot
            let cache = if gr.kv_half(l.hd) { (n_ctx * kvd).div_ceil(2) } else { n_ctx * kvd };
            // delta-net layers keep a recurrent state instead of a KV cache; Gemma 4's last layers read another's
            let n = if l.gdn.is_some() || l.kv_src.is_some() { 1 } else { cache };
            kc.push(gr.alloc(n)?);
            vc.push(gr.alloc(n)?);
        }
        let ple = if gpu_layers.iter().any(|l| l.ple.is_some()) {
            let (npl, tot) = (hp.n_embd_per_layer, hp.n_embd_per_layer * m.layers.len());
            let rows = match m.full_gpu.as_ref().and_then(|g| g.ple.as_ref()) {
                Some(_) => Some(gr.alloc(cap * tot)?),
                None => None,
            };
            Some(PleBufs { inp: gr.alloc(cap * tot)?, gate: gr.alloc(cap * npl)?, rows })
        } else {
            None
        };
        // gated delta-net layers: conv history and state per GPU layer (cleared), scratch for one pass
        let (gdn_state, gdn_bufs) = match hp.ssm {
            Some(ss) if gpu_layers.iter().any(|l| l.gdn.is_some() || l.gate_q) => {
                let (hist_len, state_len) = ((ss.d_conv - 1) * ss.conv_dim(), ss.dt_rank * ss.d_state * ss.d_state);
                let mut st = Vec::new();
                for l in gpu_layers {
                    st.push(if l.gdn.is_some() {
                        let (hb, sb) = (gr.alloc(hist_len)?, gr.alloc(state_len)?);
                        gr.write(hb, &vec![0.0; hist_len])?;
                        gr.write(sb, &vec![0.0; state_len])?;
                        Some((hb, sb))
                    } else {
                        None
                    });
                }
                let b = GdnBufs {
                    x: gr.alloc(cap * ss.conv_dim())?,
                    z: gr.alloc(cap * ss.d_inner)?,
                    beta: gr.alloc(cap * ss.dt_rank)?,
                    alpha: gr.alloc(cap * ss.dt_rank)?,
                    y: gr.alloc(cap * ss.d_inner)?,
                    qg: gr.alloc(cap * 2 * q_dim)?,
                    gate: gr.alloc(cap * q_dim)?,
                    hist_len,
                    state_len,
                };
                (st, Some(b))
            }
            _ => (Vec::new(), None),
        };
        static IDS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(1);
        Ok(GpuSession {
            id: IDS.fetch_add(1, std::sync::atomic::Ordering::Relaxed),
            kc,
            vc,
            cap,
            x: gr.alloc(cap * ne)?,
            xn: gr.alloc(cap * ne.max(q_dim))?,
            q: gr.alloc(cap * q_dim)?,
            k: gr.alloc(cap * kv_dim)?,
            v: gr.alloc(cap * kv_dim)?,
            att: gr.alloc(cap * q_dim)?,
            o: gr.alloc(cap * ne)?,
            g: gr.alloc(cap * ff)?,
            u: gr.alloc(cap * ff)?,
            ff,
            scratch: gr.alloc(cap * hp.n_head * n_ctx)?,
            logits: gr.alloc(hp.n_vocab)?,
            moe,
            ple,
            gdn: gdn_state,
            gdn_bufs,
        })
    }

    /// GPU time per kernel since the last call (TESSERA_CUDA_PROFILE=1); empty otherwise.
    pub fn gpu_report(&self) -> String {
        self.m.gpu.as_ref().map(|g| g.report()).unwrap_or_default()
    }

    /// Whether this session runs the whole forward pass on the GPU.
    pub fn on_gpu(&self) -> bool {
        self.gpu.is_some()
    }

    pub fn reset(&mut self) {
        self.pos = 0;
        self.toks.clear();
        self.ple_hist.fill(0.0);
        self.qsa_np.fill(0);
        for r in self.rec.iter_mut().flatten() {
            r.conv.fill(0.0);
            r.s.fill(0.0);
        }
        if let (Some(s), Some(gr)) = (&self.gpu, self.m.gpu.as_ref().and_then(|g| g.graph())) {
            if let Some(b) = &s.gdn_bufs {
                let (zh, zs) = (vec![0.0; b.hist_len], vec![0.0; b.state_len]);
                for &(hb, sb) in s.gdn.iter().flatten() {
                    // best effort: a failed clear shows up as wrong text, not a crash
                    let _ = gr.write(hb, &zh);
                    let _ = gr.write(sb, &zs);
                }
            }
        }
    }

    /// Feed one token; returns the logits for the token after it.
    pub fn forward(&mut self, token: u32) -> std::result::Result<&[f32], String> {
        self.forward_batch(&[token])
    }

    /// Feed several tokens (a prompt); returns the logits after the last one.
    pub fn forward_batch(&mut self, tokens: &[u32]) -> std::result::Result<&[f32], String> {
        let per = match &self.gpu {
            Some(g) => g.cap,
            None => self.batch.max(1),
        };
        for chunk in tokens.chunks(per) {
            if self.gpu.is_some() {
                self.batch_gpu(chunk)?;
            } else {
                self.batch_pass(chunk, 0, None)?;
            }
        }
        Ok(&self.logits[..])
    }

    /// The whole forward pass on the GPU: every operation is queued, one wait at the end (reading the logits).
    fn batch_gpu(&mut self, tokens: &[u32]) -> std::result::Result<(), String> {
        let m = self.m;
        let hp = &m.hp;
        let nb = tokens.len();
        if self.pos + nb > self.n_ctx {
            return Err(format!("the context is full ({} tokens)", self.n_ctx));
        }
        if let Some(t) = tokens.iter().find(|&&t| t as usize >= hp.n_vocab) {
            return Err(format!("token {t} is outside the vocabulary"));
        }
        let gr = m.gpu.as_ref().and_then(|g| g.graph()).ok_or("no GPU graph")?;
        let gm = m.full_gpu.as_ref().ok_or("no GPU layers")?;
        let s = self.gpu.as_ref().unwrap();
        let (ne, pos0) = (hp.n_embd, self.pos);
        let mut clock = profile::Clock::new(profile::on());
        let mut x = vec![0f32; nb * ne];
        for (b, &t) in tokens.iter().enumerate() {
            m.qm(m.embd).row_f32(t as usize, &mut x[b * ne..(b + 1) * ne]);
        }
        if let Some(sc) = m.emb_scale {
            x.iter_mut().for_each(|v| *v *= sc);
        }
        // Gemma 4: the per-layer inputs; with the projection on the GPU only the token table's rows go over
        let pin = match &s.ple {
            Some(p) => match (p.rows, m.ple_embd) {
                (Some(buf), Some(pe)) => {
                    let tot = hp.n_embd_per_layer * m.layers.len();
                    let sc = (hp.n_embd_per_layer as f32).sqrt() * std::f32::consts::FRAC_1_SQRT_2;
                    let mut v = vec![0f32; nb * tot];
                    for (&t, row) in tokens.iter().zip(v.chunks_exact_mut(tot)) {
                        m.qm(pe).row_f32(t as usize, row);
                        row.iter_mut().for_each(|r| *r *= sc);
                    }
                    Some((buf, v))
                }
                _ => Some((p.inp, self.ple_inputs(tokens)?.ok_or("no per-layer inputs")?)),
            },
            None => None,
        };
        clock.lap("gpu: embeddings");
        gr.write(s.x, &x)?;
        if let Some((buf, v)) = &pin {
            gr.write(*buf, v)?;
        }
        gr.set_pos(pos0)?;
        clock.lap("gpu: copy in");
        let partial = gm.layers.len() < m.layers.len() || !m.gpu_output;
        // record everything from here and run it with one launch (CUDA Graphs); the next pass of the same shape
        // replays the recording (positions are read from GPU memory). The first pass of a session runs directly so
        // scratch buffers get sized outside a recording.
        let record = self.pos > 0 && !gm.layers.iter().any(|l| l.cpu_ffn);
        // recording key: session, segment (0 = the whole pass), tokens
        let key = s.id << 24 | nb as u64;
        if !(record && gr.replay(key)?) {
            if record {
                gr.begin()?;
            }
            self.queue_gpu(nb, partial, &mut clock)?;
            if record {
                gr.end(key)?;
            }
            clock.lap("gpu: record + launch");
        } else {
            clock.lap("gpu: replay");
        }
        if partial {
            // the rest runs on the CPU: one copy of the activations
            let mut xh = vec![0f32; nb * ne];
            gr.read(s.x, &mut xh)?;
            return self.batch_pass(tokens, gm.layers.len(), Some(xh));
        }
        gr.read(s.logits, &mut self.logits)?;
        if let Some(cap) = m.final_softcap {
            self.logits.iter_mut().for_each(|v| *v = cap * (*v / cap).tanh());
        }
        clock.lap("gpu: wait + logits");
        self.pos += nb;
        Ok(())
    }

    /// Queue the GPU layers (and the output, unless `partial`) for `nb` tokens whose embeddings are in `x`.
    fn queue_gpu(&self, nb: usize, partial: bool, clock: &mut profile::Clock) -> std::result::Result<(), String> {
        let m = self.m;
        let hp = &m.hp;
        let gr = m.gpu.as_ref().and_then(|g| g.graph()).ok_or("no GPU graph")?;
        let gm = m.full_gpu.as_ref().ok_or("no GPU layers")?;
        let s = self.gpu.as_ref().unwrap();
        let (ne, eps, pos0) = (hp.n_embd, hp.eps, self.pos);
        let neox = m.arch.neox();
        let mm = |t: TRef, x: DevF, y: DevF| gr.matmul(t.dev.expect("on the GPU"), t.ty, t.rows, t.cols, x, y, nb);
        let on_gpu3 = |sh: &Shared| [sh.gate, sh.up, sh.down].iter().all(|t| t.dev.is_some());
        // what ends a layer (the norm of the last branch's output, the residual add, the output scale) is done together
        // with the next norm: (the branch's norm weight, the scale)
        let mut pending: Option<(Option<DevF>, f32)> = None;
        // x = (x + norm(o) * y_norm) * scale, then norm(x) * w into xn
        let chain = |y: Option<(Option<DevF>, f32)>, norm: Option<(DevF, DevF)>| {
            let (y, (y_norm, scale)) = (y.map(|_| s.o), y.unwrap_or((None, 1.0)));
            gr.norm_chain(&NormChain { x: s.x, y, y_norm, scale, norm, n: ne, rows: nb, eps })
        };
        // Gemma 4: per-layer inputs = norm(projection of the embeddings) + the token table's rows (written in)
        if let (Some(gp), Some(PleBufs { inp, rows: Some(rows), .. })) = (&gm.ple, &s.ple) {
            let (npl, nl) = (hp.n_embd_per_layer, m.layers.len());
            mm(gp.proj, s.x, *inp)?;
            // the projection is scaled by 1/sqrt(n_embd) before its norm: the same as eps * n_embd
            gr.rms_norm(*inp, gp.norm, *inp, npl, nb * nl, eps * ne as f32)?;
            gr.add(*inp, *rows, nb * npl * nl)?;
        }
        // attention scratch per query row: the session's scratch holds `cap` tokens' worth
        let srow = self.n_ctx * (s.cap / nb).max(1);
        for (l, (layer, gl)) in m.layers.iter().zip(&gm.layers).enumerate() {
            // head size and KV heads of this layer (Gemma 4: they differ between sliding and full layers)
            let (hd, n_kv) = (layer.hd, layer.n_kv);
            let (q_dim, kv_dim) = (hp.n_head * hd, n_kv * hd);
            let group = hp.n_head / n_kv;
            // Gemma 4: rotary dims and frequency factors of the full-attention layers only
            let n_rot = if layer.swa { hp.rope_dims_swa } else { hp.rope_dims };
            let rf = if layer.swa && m.arch == Arch::Gemma4 { None } else { gm.rope_freqs };
            // a layer that hands its experts to the CPU splits the pass: its GPU part (up to the FFN norm) is
            // recorded once per shape and replayed after that, one launch instead of a dozen
            let seg = (gl.cpu_ffn && pos0 > 0 && l < 255).then(|| s.id << 24 | (l as u64 + 1) << 16 | nb as u64);
            let replayed = match seg {
                Some(k) => gr.replay(k)?,
                None => false,
            };
            if !replayed {
                if seg.is_some() {
                    gr.begin()?;
                }
                chain(pending.take(), Some((gl.attn_norm, s.xn)))?;
                let d3 = |t: &TRef| (t.dev.expect("on the GPU"), t.ty, t.rows);
                if let (Some(gd), Some(ggl)) = (&layer.gdn, &gl.gdn) {
                    // gated delta-net layer: products, then conv + delta rule + gated norm, then the output product
                    let (b, (hb, sb)) = (s.gdn_bufs.as_ref().ok_or("no delta-net buffers")?, s.gdn[l].ok_or("no delta-net state")?);
                    let ss = hp.ssm.ok_or("no delta-net sizes")?;
                    if !gr.matmul3([d3(&gd.qkv), d3(&gd.z), d3(&gd.beta)], ne, s.xn, [b.x, b.z, b.beta], nb)? {
                        mm(gd.qkv, s.xn, b.x)?;
                        mm(gd.z, s.xn, b.z)?;
                        mm(gd.beta, s.xn, b.beta)?;
                    }
                    mm(gd.alpha, s.xn, b.alpha)?;
                    gr.gdn(&GdnPass {
                        x: b.x,
                        z: b.z,
                        beta: b.beta,
                        alpha: b.alpha,
                        conv_w: ggl.conv_w,
                        conv_hist: hb,
                        dt: ggl.dt,
                        a: ggl.a,
                        norm: ggl.norm,
                        state: sb,
                        y: b.y,
                        nb,
                        d: ss.d_state,
                        nk: ss.n_group,
                        nv: ss.dt_rank,
                        kc: ss.d_conv,
                        eps,
                    })?;
                    mm(gd.out, b.y, s.o)?;
                } else {
                if layer.gate_q {
                    let b = s.gdn_bufs.as_ref().ok_or("no gated-query buffers")?;
                    if !gr.matmul3([d3(&layer.wq), d3(&layer.wk), d3(&layer.wv)], ne, s.xn, [b.qg, s.k, s.v], nb)? {
                        mm(layer.wq, s.xn, b.qg)?;
                        mm(layer.wk, s.xn, s.k)?;
                        mm(layer.wv, s.xn, s.v)?;
                    }
                    gr.split_gate(b.qg, s.q, b.gate, nb * hp.n_head, hd)?;
                } else if layer.kv_src.is_some() {
                    // Gemma 4's last layers read an earlier layer's cache: only the query
                    mm(layer.wq, s.xn, s.q)?;
                } else if !gr.matmul3([d3(&layer.wq), d3(&layer.wk), d3(&layer.wv)], ne, s.xn, [s.q, s.k, s.v], nb)? {
                    mm(layer.wq, s.xn, s.q)?;
                    mm(layer.wk, s.xn, s.k)?;
                    mm(layer.wv, s.xn, s.v)?;
                }
                let (base, pscale) = if layer.swa { (hp.rope_base_swa, 1.0) } else { (hp.rope_base, hp.rope_pos_scale) };
                {
                    // (a layer that reads another layer's cache has only the query here)
                    let own_kv = layer.kv_src.is_none();
                    let post = QkvPost {
                        q: s.q,
                        k: s.k,
                        v: s.v,
                        kc: s.kc[l],
                        vc: s.vc[l],
                        bq: gl.bq,
                        bk: gl.bk,
                        bv: gl.bv,
                        q_norm: gl.q_norm,
                        k_norm: gl.k_norm,
                        v_norm: layer.v_norm,
                        nb,
                        n_head: hp.n_head,
                        n_kv: if own_kv { n_kv } else { 0 },
                        hd,
                        n_dims: if layer.rope { n_rot } else { 0 },
                        pos0,
                        pscale,
                        base,
                        ff: rf,
                        neox,
                        mscale: hp.rope_mscale,
                        eps,
                    };
                    if !gr.qkv_post(&post)? {
                        if let Some(b) = gl.bq {
                            gr.add_bias(s.q, b, q_dim, nb * q_dim)?;
                        }
                        if let Some(w) = gl.q_norm {
                            gr.rms_norm(s.q, w, s.q, hd, nb * hp.n_head, eps)?;
                        }
                        if layer.rope {
                            gr.rope(s.q, nb, hp.n_head, hd, n_rot, pos0, pscale, base, rf, neox, hp.rope_mscale)?;
                        }
                        if own_kv {
                            if let Some(b) = gl.bk {
                                gr.add_bias(s.k, b, kv_dim, nb * kv_dim)?;
                            }
                            if let Some(b) = gl.bv {
                                gr.add_bias(s.v, b, kv_dim, nb * kv_dim)?;
                            }
                            // Gemma 4: V normalised per head without a weight
                            if layer.v_norm {
                                gr.rms_norm(s.v, gm.ones.ok_or("no V-norm weight")?, s.v, hd, nb * n_kv, eps)?;
                            }
                            if let Some(w) = gl.k_norm {
                                gr.rms_norm(s.k, w, s.k, hd, nb * n_kv, eps)?;
                            }
                            if layer.rope {
                                gr.rope(s.k, nb, n_kv, hd, n_rot, pos0, pscale, base, rf, neox, hp.rope_mscale)?;
                            }
                            gr.store_kv(s.k, s.kc[l], kv_dim, pos0, nb * kv_dim)?;
                            gr.store_kv(s.v, s.vc[l], kv_dim, pos0, nb * kv_dim)?;
                        }
                    }
                }
                let window = if layer.swa { hp.window.unwrap_or(0) } else { 0 };
                // the layer whose cache this one reads (itself, or an earlier one of the same kind)
                let src = layer.kv_src.unwrap_or(l);
                gr.attention_rows(s.q, s.kc[src], s.vc[src], s.att, s.scratch, nb, hp.n_head, group, hd, kv_dim, pos0, window, m.attn_scale, self.n_ctx, srow)?;
                if layer.gate_q {
                    gr.mul_sigmoid(s.att, s.gdn_bufs.as_ref().ok_or("no gated-query buffers")?.gate, nb * q_dim)?;
                }
                mm(layer.wo, s.att, s.o)?;
                }
                chain(Some((gl.attn_post, 1.0)), Some((gl.ffn_norm, s.xn)))?;
                if let Some(k) = seg {
                    gr.end(k)?;
                }
            }
            let dev = |t: &TRef| (t.dev.expect("on the GPU"), t.ty);
            match &layer.ffn {
                Ffn::Dense { gate, up, down } => {
                    if !gr.matmul_glu(dev(gate), dev(up), gate.rows, gate.cols, s.xn, s.g, nb, m.gelu)? {
                        mm(*gate, s.xn, s.g)?;
                        mm(*up, s.xn, s.u)?;
                        gr.glu(s.g, s.u, nb * gate.rows, m.gelu)?;
                    }
                    mm(*down, s.g, s.o)?;
                }
                Ffn::Moe { router, gate, up, down, shared } if gl.cpu_ffn => {
                    // experts on the CPU: the normed activations come over (this waits for the GPU), the experts'
                    // sum goes back
                    clock.lap("gpu: queue");
                    let mut xh = vec![0f32; nb * ne];
                    gr.read(s.xn, &mut xh)?;
                    clock.lap("hand-off: wait for the GPU");
                    // a shared expert in GPU memory runs there while the CPU does the routed experts
                    let sh_gpu = shared.as_deref().filter(|sh| on_gpu3(sh) && sh.gate.rows <= s.ff);
                    if let Some(sh) = sh_gpu {
                        if !gr.matmul_glu(dev(&sh.gate), dev(&sh.up), sh.gate.rows, sh.gate.cols, s.xn, s.g, nb, m.gelu)? {
                            mm(sh.gate, s.xn, s.g)?;
                            mm(sh.up, s.xn, s.u)?;
                            gr.glu(s.g, s.u, nb * sh.gate.rows, m.gelu)?;
                        }
                        mm(sh.down, s.g, s.o)?;
                        gr.flush()?;
                    }
                    let mut acts: Vec<Act> = (0..nb).map(|_| Act::new(&[])).collect();
                    set_acts(&xh, None, eps, ne, &mut acts);
                    let mut oh = vec![0f32; nb * ne];
                    self.moe(*router, *gate, *up, *down, if sh_gpu.is_some() { None } else { shared.as_deref() }, &acts, &mut oh, true)?;
                    clock.lap("hand-off: experts on the CPU");
                    if let Some(sh) = sh_gpu {
                        // + sigmoid(gate_inp . x) * the shared expert's output, per token
                        let mut shy = vec![0f32; nb * ne];
                        gr.read(s.o, &mut shy)?;
                        for (b, (or, yr)) in oh.chunks_exact_mut(ne).zip(shy.chunks_exact(ne)).enumerate() {
                            let gx: f32 = acts[b].f.iter().zip(&sh.gate_inp).map(|(a, w)| a * w).sum();
                            let gs = 1.0 / (1.0 + (-gx).exp());
                            for (o, y) in or.iter_mut().zip(yr) {
                                *o += gs * y;
                            }
                        }
                    }
                    gr.write(s.o, &oh)?;
                    clock.lap("hand-off: shared expert + copy back");
                }
                Ffn::Moe { router, gate, up, down, .. } => {
                    let b = s.moe.as_ref().ok_or("no expert buffers")?;
                    gr.moe(&MoePass {
                        router: dev(router),
                        gate: dev(gate),
                        up: dev(up),
                        down: dev(down),
                        n_exp: hp.n_expert,
                        k: hp.n_expert_used,
                        ne,
                        n_ff: gate.rows / hp.n_expert,
                        nb,
                        mode: 0,
                        gelu: m.gelu,
                        x: s.xn,
                        out: s.o,
                        logits: b.logits,
                        ids: b.ids,
                        wts: b.wts,
                        g: b.g,
                        u: b.u,
                        y: b.y,
                    })?;
                }
            }
            pending = Some((gl.ffn_post, layer.out_scale));
            // Gemma 4: per-layer input branch on the new residual (the layer's output scale comes after it)
            if let (Some(p), Some(pn), Some(pb)) = (&layer.ple, gl.ple_norm, &s.ple) {
                chain(Some((gl.ffn_post, 1.0)), None)?;
                // gelu(gate) * this layer's slice of each token's inputs
                let (npl, pg) = (hp.n_embd_per_layer, pb.gate);
                let u = pb.inp + (l * npl * 4) as u64;
                if !gr.matmul_glu_row(dev(&p.inp_gate), npl, ne, s.x, u, pg, nb, true)? {
                    mm(p.inp_gate, s.x, pg)?;
                    gr.glu_rows(pg, u, npl, nb, npl * m.layers.len(), true)?;
                }
                mm(p.proj, pg, s.o)?;
                pending = Some((Some(pn), layer.out_scale));
            }
        }
        if partial || nb > 1 {
            if let Some(p) = pending.take() {
                chain(Some(p), None)?;
            }
        }
        if !partial {
            let last = s.x + ((nb - 1) * ne * 4) as u64;
            match pending.take() {
                // (one token: its row is the last one)
                Some(p) => chain(Some(p), Some((gm.output_norm, s.xn)))?,
                None => gr.rms_norm(last, gm.output_norm, s.xn, ne, 1, eps)?,
            }
            gr.matmul(m.output.dev.expect("on the GPU"), m.output.ty, m.output.rows, m.output.cols, s.xn, s.logits, 1)?;
        }
        Ok(())
    }

    /// Gemma 4's per-layer inputs for every token, [token][layer][n_embd_per_layer]: table row * sqrt(w)/sqrt(2) +
    /// norm(projection of the embedding)/sqrt(2). None for other models.
    fn ple_inputs(&self, tokens: &[u32]) -> Result<Option<Vec<f32>>> {
        let m = self.m;
        let hp = &m.hp;
        let (Some(pe), Some(pp)) = (m.ple_embd, m.ple_proj) else { return Ok(None) };
        let (ne, npl, eps, nb) = (hp.n_embd, hp.n_embd_per_layer, hp.eps, tokens.len());
        let tot = npl * m.layers.len();
        let mut emb = vec![0f32; nb * ne];
        for (b, &t) in tokens.iter().enumerate() {
            m.qm(m.embd).row_f32(t as usize, &mut emb[b * ne..(b + 1) * ne]);
        }
        if let Some(s) = m.emb_scale {
            emb.iter_mut().for_each(|v| *v *= s);
        }
        let mut acts: Vec<Act> = (0..nb).map(|_| Act::new(&[])).collect();
        set_acts(&emb, None, eps, ne, &mut acts);
        let mut proj = vec![0f32; nb * tot];
        m.mm(pp, &acts.iter().collect::<Vec<_>>(), &mut proj)?;
        let w: Vec<f32> = m.ple_proj_norm.iter().map(|v| v * std::f32::consts::FRAC_1_SQRT_2).collect();
        let tok_scale = (npl as f32).sqrt() * std::f32::consts::FRAC_1_SQRT_2;
        let mut row = vec![0f32; tot];
        for (b, &t) in tokens.iter().enumerate() {
            m.qm(pe).row_f32(t as usize, &mut row);
            for (chunk, tr) in proj[b * tot..(b + 1) * tot].chunks_exact_mut(npl).zip(row.chunks_exact(npl)) {
                // the projection is scaled by 1/sqrt(n_embd) before its norm: the same as eps * n_embd
                ops::rms_norm_inplace(chunk, &w, eps * ne as f32);
                chunk.iter_mut().zip(tr).for_each(|(c, t)| *c += t * tok_scale);
            }
        }
        Ok(Some(proj))
    }

    /// The CPU forward pass from layer `start`; `x0`: the activations entering that layer (else the embeddings).
    fn batch_pass(&mut self, tokens: &[u32], start: usize, x0: Option<Vec<f32>>) -> std::result::Result<(), String> {
        let m = self.m;
        let hp = &m.hp;
        let nb = tokens.len();
        if self.pos + nb > self.n_ctx {
            return Err(format!("the context is full ({} tokens)", self.n_ctx));
        }
        if let Some(t) = tokens.iter().find(|&&t| t as usize >= hp.n_vocab) {
            return Err(format!("token {t} is outside the vocabulary"));
        }
        let (pos0, eps) = (self.pos, hp.eps);
        let ne = hp.n_embd;
        // buffers for the largest head size (Gemma 4's layers differ); each layer uses its own below
        let hd_max = m.layers.iter().map(|l| l.hd).max().unwrap_or(hp.head_dim);
        let q_max = hp.n_head * hd_max;
        let kv_max = m.layers.iter().map(|l| l.n_kv * l.hd).max().unwrap_or(hp.n_head_kv * hp.head_dim);
        let scale = m.attn_scale;
        let neox = m.arch.neox();
        let freqs = m.rope_freqs.as_deref();
        let pool = tessera_cpu::pool::global();

        let mut x = match x0 {
            Some(v) => v,
            None => {
                let mut x = vec![0f32; nb * ne];
                for (b, &t) in tokens.iter().enumerate() {
                    m.qm(m.embd).row_f32(t as usize, &mut x[b * ne..(b + 1) * ne]);
                }
                if let Some(s) = m.emb_scale {
                    x.iter_mut().for_each(|v| *v *= s);
                }
                // hyper-connections (Qwen 4): the residual starts as hc copies of the embedding
                if hp.hc > 0 {
                    x = x.chunks_exact(ne).flat_map(|r| std::iter::repeat_n(r, hp.hc).flatten().copied()).collect();
                }
                x
            }
        };
        if m.hash.is_some() {
            self.toks.truncate(pos0);
            self.toks.extend_from_slice(tokens);
        }
        // hyper-connections: each block's input and the weights its output goes back into the streams with
        let mut cur = vec![0f32; if hp.hc > 0 { nb * ne } else { 0 }];
        let mut inj = vec![0f32; nb * hp.hc];
        let mut xn = vec![0f32; ne];
        let mut acts: Vec<Act> = (0..nb).map(|_| Act::new(&[])).collect();
        let mut q_buf = vec![0f32; nb * q_max];
        // gated Q (Qwen 3.5): the product gives query and gate interleaved per head
        let mut qg = if m.layers.iter().any(|l| l.gate_q) { vec![0f32; 2 * nb * q_max] } else { Vec::new() };
        let mut gate = vec![0f32; if qg.is_empty() { 0 } else { nb * q_max }];
        let mut k_buf = vec![0f32; nb * kv_max];
        let mut v_buf = vec![0f32; nb * kv_max];
        let mut att_buf = vec![0f32; nb * q_max];
        let mut o = vec![0f32; nb * ne];
        let mut clock = profile::Clock::new(profile::on());
        let table = |b: usize, base: f32, pscale: f32, dims: usize, freqs: Option<&[f32]>| {
            let mut t = Vec::new();
            ops::rope_table((pos0 + b) as f32 * pscale, dims, base, freqs, &mut t);
            if hp.rope_mscale != 1.0 {
                t.iter_mut().for_each(|(c, s)| {
                    *c *= hp.rope_mscale;
                    *s *= hp.rope_mscale;
                });
            }
            t
        };
        let tables: Vec<Vec<(f32, f32)>> = (0..nb).map(|b| table(b, hp.rope_base, hp.rope_pos_scale, hp.rope_dims, freqs)).collect();
        // Gemma 4's frequency factors belong to its full-attention layers only
        let freqs_swa = freqs.filter(|_| m.arch != Arch::Gemma4);
        let tables_swa: Vec<Vec<(f32, f32)>> =
            if hp.window.is_some() { (0..nb).map(|b| table(b, hp.rope_base_swa, 1.0, hp.rope_dims_swa, freqs_swa)).collect() } else { Vec::new() };
        let npl = hp.n_embd_per_layer;
        let ple_in = self.ple_inputs(tokens)?;
        clock.lap("other");

        for (l, layer) in m.layers.iter().enumerate().skip(start) {
            let hd = layer.hd;
            let (q_dim, kv_dim) = (hp.n_head * hd, layer.n_kv * hd);
            let group = hp.n_head / layer.n_kv;
            let (q, k, v, att) = (&mut q_buf[..nb * q_dim], &mut k_buf[..nb * kv_dim], &mut v_buf[..nb * kv_dim], &mut att_buf[..nb * q_dim]);
            // attention
            if let Some(p) = &layer.qple {
                self.ple_pass(p, pos0, &mut x)?;
                clock.lap("hash embedding");
            }
            match &layer.hc {
                Some(hc) => {
                    self.hc_mix(&hc[0], &x, &mut cur, &mut inj)?;
                    set_acts(&cur, None, eps, ne, &mut acts);
                }
                None => set_acts(&x, layer.attn_norm.as_deref(), eps, ne, &mut acts),
            }
            clock.lap("other");
            if let Some(g) = &layer.gdn {
                self.gdn_pass(l, g, &acts, &mut o)?;
                clock.lap("delta-net");
            } else {
            {
                let refs: Vec<&Act> = acts.iter().collect();
                if layer.gate_q {
                    m.mm(layer.wq, &refs, &mut qg[..2 * nb * q_dim])?;
                    for (b, row) in qg[..2 * nb * q_dim].chunks_exact(2 * q_dim).enumerate() {
                        for (h, pair) in row.chunks_exact(2 * hd).enumerate() {
                            let at = b * q_dim + h * hd;
                            q[at..at + hd].copy_from_slice(&pair[..hd]);
                            gate[at..at + hd].copy_from_slice(&pair[hd..]);
                        }
                    }
                } else {
                    m.mm(layer.wq, &refs, q)?;
                }
                if layer.kv_src.is_none() {
                    m.mm(layer.wk, &refs, k)?;
                    m.mm(layer.wv, &refs, v)?;
                }
            }
            clock.lap("matmul qkv");
            let tabs = if layer.swa { &tables_swa } else { &tables };
            for b in 0..nb {
                let (qb, kb, vb) = (&mut q[b * q_dim..(b + 1) * q_dim], &mut k[b * kv_dim..(b + 1) * kv_dim], &mut v[b * kv_dim..(b + 1) * kv_dim]);
                add(qb, layer.bq.as_deref());
                add(kb, layer.bk.as_deref());
                add(vb, layer.bv.as_deref());
                if let Some(w) = &layer.q_norm {
                    if m.qk_norm_full {
                        ops::rms_norm_inplace(qb, w, eps);
                    } else {
                        qb.chunks_exact_mut(hd).for_each(|h| ops::rms_norm_inplace(h, w, eps));
                    }
                }
                if layer.rope {
                    qb.chunks_exact_mut(hd).for_each(|h| ops::rope_with(h, &tabs[b], neox));
                }
                // layers that share another layer's KV (Gemma 4) only need their queries
                if layer.kv_src.is_some() {
                    continue;
                }
                if let Some(w) = &layer.k_norm {
                    if m.qk_norm_full {
                        ops::rms_norm_inplace(kb, w, eps);
                    } else {
                        kb.chunks_exact_mut(hd).for_each(|h| ops::rms_norm_inplace(h, w, eps));
                    }
                }
                if layer.v_norm {
                    vb.chunks_exact_mut(hd).for_each(|h| {
                        let s = 1.0 / (h.iter().map(|x| x * x).sum::<f32>() / hd as f32 + eps).sqrt();
                        h.iter_mut().for_each(|x| *x *= s);
                    });
                }
                if layer.rope {
                    kb.chunks_exact_mut(hd).for_each(|h| ops::rope_with(h, &tabs[b], neox));
                }
                let pos = pos0 + b;
                self.k_cache[l][pos * kv_dim..(pos + 1) * kv_dim].copy_from_slice(kb);
                self.v_cache[l][pos * kv_dim..(pos + 1) * kv_dim].copy_from_slice(vb);
            }
            clock.lap("norm/rope");
            // Qwen 4: the cached positions each token attends to (None: all of them)
            let sel = match (&layer.qsa, m.qsa) {
                (Some(qs), Some(c)) => self.qsa_select(l, qs, c, &acts, pos0, &tables)?,
                _ => Vec::new(),
            };
            clock.lap("indexer");
            {
                let src = layer.kv_src.unwrap_or(l);
                let (kc, vc, qr) = (&self.k_cache[src], &self.v_cache[src], &*q);
                let window = if layer.swa { hp.window } else { None };
                let softcap = m.attn_softcap;
                let out = SharedMut::new(&mut *att);
                pool.run(nb * hp.n_head, &|task| {
                    let (b, h) = (task / hp.n_head, task % hp.n_head);
                    let kh = h / group;
                    let pos = pos0 + b;
                    let first = window.map_or(0, |w| (pos + 1).saturating_sub(w));
                    let qh = &qr[b * q_dim + h * hd..b * q_dim + (h + 1) * hd];
                    let list = sel.get(b).and_then(|v| v.as_deref());
                    let at = |i: usize| list.map_or(first + i, |v| v[i]);
                    let mut scores = vec![0f32; list.map_or(pos + 1 - first, <[usize]>::len)];
                    for (i, s) in scores.iter_mut().enumerate() {
                        let off = at(i) * kv_dim + kh * hd;
                        *s = quant::dot(qh, &kc[off..off + hd]) * scale;
                    }
                    if let Some(cap) = softcap {
                        scores.iter_mut().for_each(|s| *s = cap * (*s / cap).tanh());
                    }
                    ops::softmax(&mut scores);
                    // SAFETY: each (b, h) task writes its own head slice
                    let dst = unsafe { out.slice(b * q_dim + h * hd, hd) };
                    dst.fill(0.0);
                    for (i, p) in scores.iter().enumerate() {
                        let off = at(i) * kv_dim + kh * hd;
                        for (d, val) in dst.iter_mut().zip(&vc[off..off + hd]) {
                            *d += p * val;
                        }
                    }
                });
            }
            clock.lap("attention");
            if layer.gate_q {
                for (a, g) in att.iter_mut().zip(&gate[..nb * q_dim]) {
                    *a /= 1.0 + (-g).exp();
                }
            }
            set_acts(att, None, 0.0, q_dim, &mut acts);
            clock.lap("other");
            m.mm(layer.wo, &acts.iter().collect::<Vec<_>>(), &mut o)?;
            clock.lap("matmul o");
            }
            if let Some(bo) = &layer.bo {
                o.chunks_exact_mut(ne).for_each(|r| add(r, Some(&bo[..])));
            }
            if let Some(w) = &layer.attn_post_norm {
                o.chunks_exact_mut(ne).for_each(|r| ops::rms_norm_inplace(r, w, eps));
            }
            if m.residual_scale != 1.0 {
                o.iter_mut().for_each(|v| *v *= m.residual_scale);
            }
            match &layer.hc {
                Some(hc) => {
                    hc_combine(&mut x, &o, &inj, hp.hc);
                    self.hc_mix(&hc[1], &x, &mut cur, &mut inj)?;
                    set_acts(&cur, None, eps, ne, &mut acts);
                }
                None => {
                    add(&mut x, Some(&o[..]));
                    // feed-forward
                    set_acts(&x, layer.ffn_norm.as_deref(), eps, ne, &mut acts);
                }
            }
            clock.lap("other");
            match &layer.ffn {
                Ffn::Dense { gate, up, down } => {
                    let refs: Vec<&Act> = acts.iter().collect();
                    self.ffn(*gate, *up, *down, &refs, &mut o)?;
                    clock.lap("matmul ffn");
                }
                Ffn::Moe { router, gate, up, down, shared } => {
                    self.moe(*router, *gate, *up, *down, shared.as_deref(), &acts, &mut o, false)?;
                    clock.lap("moe ffn");
                }
            }
            // Gemma 4 MoE: dense output post-normed, plus the experts on the same attention output
            if let Some(g) = &layer.moe2 {
                o.chunks_exact_mut(ne).for_each(|r| ops::rms_norm_inplace(r, &g.post_norm_1, eps));
                let mut oe = vec![0f32; nb * ne];
                self.moe_g4(g, &x, &mut oe)?;
                oe.chunks_exact_mut(ne).for_each(|r| ops::rms_norm_inplace(r, &g.post_norm_2, eps));
                add(&mut o, Some(&oe[..]));
                clock.lap("moe ffn");
            }
            if let Some(w) = &layer.ffn_post_norm {
                o.chunks_exact_mut(ne).for_each(|r| ops::rms_norm_inplace(r, w, eps));
            }
            if m.residual_scale != 1.0 {
                o.iter_mut().for_each(|v| *v *= m.residual_scale);
            }
            if layer.hc.is_some() {
                hc_combine(&mut x, &o, &inj, hp.hc);
            } else {
                add(&mut x, Some(&o[..]));
            }
            // Gemma 4: per-layer input branch, then the layer's output scale
            if let (Some(p), Some(pin)) = (&layer.ple, &ple_in) {
                let tot = npl * m.layers.len();
                set_acts(&x, None, eps, ne, &mut acts);
                let mut g = vec![0f32; nb * npl];
                m.mm(p.inp_gate, &acts.iter().collect::<Vec<_>>(), &mut g)?;
                for (b, gr) in g.chunks_exact_mut(npl).enumerate() {
                    let src = &pin[b * tot + l * npl..b * tot + (l + 1) * npl];
                    gr.iter_mut().zip(src).for_each(|(gv, s)| *gv = ops::gelu(*gv) * s);
                }
                let mut ga: Vec<Act> = g.chunks_exact(npl).map(Act::new).collect();
                ga.shrink_to_fit();
                m.mm(p.proj, &ga.iter().collect::<Vec<_>>(), &mut o)?;
                o.chunks_exact_mut(ne).for_each(|r| ops::rms_norm_inplace(r, &p.post_norm, eps));
                add(&mut x, Some(&o[..]));
                clock.lap("per-layer input");
            }
            if layer.out_scale != 1.0 {
                x.iter_mut().for_each(|v| *v *= layer.out_scale);
            }
        }
        // logits only for the last token (Qwen 4: the final mixer is the output norm)
        match &m.hc_head {
            Some(h) => {
                let w = hp.hc * ne;
                self.hc_mix(h, &x[(nb - 1) * w..], &mut xn, &mut [])?;
            }
            None => ops::rms_norm(&x[(nb - 1) * ne..], &m.output_norm, eps, &mut xn),
        }
        clock.lap("other");
        m.mm(m.output, &[&Act::new(&xn)], &mut self.logits)?;
        if m.logit_scale != 1.0 {
            self.logits.iter_mut().for_each(|v| *v /= m.logit_scale);
        }
        if let Some(cap) = m.final_softcap {
            self.logits.iter_mut().for_each(|v| *v = cap * (*v / cap).tanh());
        }
        clock.lap("output");
        self.pos += nb;
        Ok(())
    }

    /// Gated feed-forward for the given activations: out = down(act(gate x) * up x), one row of `out` per input.
    fn ffn(&self, gate: TRef, up: TRef, down: TRef, xs: &[&Act], out: &mut [f32]) -> Result<()> {
        let m = self.m;
        let (n, ff) = (xs.len(), gate.rows);
        let mut g = vec![0f32; n * ff];
        let mut u = vec![0f32; n * ff];
        m.mm(gate, xs, &mut g)?;
        m.mm(up, xs, &mut u)?;
        // GLU and the 8-bit copy for the down product, one task per token
        let mut hs: Vec<Act> = (0..n).map(|_| Act::new(&[])).collect();
        {
            let (gs, hsh) = (SharedMut::new(&mut g), SharedMut::new(&mut hs));
            let (u, gelu) = (&u, m.gelu);
            tessera_cpu::pool::global().run(n, &|b| {
                // SAFETY: task b touches only row b of g and entry b of hs
                let row = unsafe { gs.slice(b * ff, ff) };
                for (gv, uv) in row.iter_mut().zip(&u[b * ff..(b + 1) * ff]) {
                    *gv = if gelu { ops::gelu(*gv) } else { ops::silu(*gv) } * uv;
                }
                let h = unsafe { hsh.slice(b, 1) };
                h[0].set(row);
            });
        }
        let refs: Vec<&Act> = hs.iter().collect();
        m.mm(down, &refs, out)
    }

    /// Qwen 4 sparse attention for a batch of an attention layer: stores the tokens' raw indexer keys, and returns per
    /// token the positions it attends to: its `top` best-scoring finished blocks and its own unfinished one. None while
    /// it can see no more than `top` blocks (then it sees them all: plain causal attention).
    fn qsa_select(&mut self, l: usize, qs: &Qsa, c: QsaCfg, acts: &[Act], pos0: usize, tables: &[Vec<(f32, f32)>]) -> Result<Vec<Option<Vec<usize>>>> {
        let m = self.m;
        let hp = &m.hp;
        let (nb, dim, kp, eps, neox) = (acts.len(), c.dim, c.kpool, hp.eps, m.arch.neox());
        let refs: Vec<&Act> = acts.iter().collect();
        let mut kr = vec![0f32; nb * dim];
        m.mm(qs.k_proj, &refs, &mut kr)?;
        self.qsa_k[l][pos0 * dim..(pos0 + nb) * dim].copy_from_slice(&kr);
        let nv_max = (pos0 + nb) / kp;
        if nv_max <= c.top {
            return Ok(Vec::new());
        }
        // the queries: per head RMS-normalised and rotated
        let qw = c.heads * dim;
        let mut q = vec![0f32; nb * qw];
        m.mm(qs.q_proj, &refs, &mut q)?;
        for (b, row) in q.chunks_exact_mut(qw).enumerate() {
            for h in row.chunks_exact_mut(dim) {
                ops::rms_norm_inplace(h, &qs.q_norm, eps);
                ops::rope_with(h, &tables[b], neox);
            }
        }
        // keys of the blocks finished since the last call
        let mut tab = Vec::new();
        for j in self.qsa_np[l]..nv_max {
            let mut pk = vec![0f32; dim];
            for t in 0..kp {
                pk.iter_mut().zip(&self.qsa_k[l][(j * kp + t) * dim..(j * kp + t + 1) * dim]).for_each(|(a, v)| *a += v);
            }
            pk.iter_mut().for_each(|v| *v /= kp as f32);
            ops::rms_norm_inplace(&mut pk, &qs.k_norm, eps);
            ops::rope_table((j * kp) as f32 * hp.rope_pos_scale, hp.rope_dims, hp.rope_base, m.rope_freqs.as_deref(), &mut tab);
            if hp.rope_mscale != 1.0 {
                tab.iter_mut().for_each(|(co, si)| {
                    *co *= hp.rope_mscale;
                    *si *= hp.rope_mscale;
                });
            }
            ops::rope_with(&mut pk, &tab, neox);
            self.qsa_pool[l][j * dim..(j + 1) * dim].copy_from_slice(&pk);
        }
        self.qsa_np[l] = nv_max;
        // scores of the visible blocks, chunks of blocks in parallel (decoding has one token)
        let pools = &self.qsa_pool[l];
        let scale = 1.0 / (dim as f32).sqrt();
        let mut scores = vec![0f32; nb * nv_max];
        const CH: usize = 256;
        let n_ch = nv_max.div_ceil(CH);
        {
            let sh = SharedMut::new(&mut scores);
            let q = &q;
            tessera_cpu::pool::global().run(nb * n_ch, &|t| {
                let (b, ch) = (t / n_ch, t % n_ch);
                let nv = ((pos0 + b + 1) / kp).min(nv_max);
                let (j0, j1) = (ch * CH, ((ch + 1) * CH).min(nv));
                if j0 >= j1 || nv <= c.top {
                    return;
                }
                // SAFETY: task t writes only blocks j0..j1 of token b
                let dst = unsafe { sh.slice(b * nv_max + j0, j1 - j0) };
                for (j, d) in (j0..j1).zip(dst.iter_mut()) {
                    let k = &pools[j * dim..(j + 1) * dim];
                    *d = q[b * qw..(b + 1) * qw].chunks_exact(dim).map(|qh| quant::dot(qh, k).max(0.0)).sum::<f32>() * scale;
                }
            });
        }
        let mut out = Vec::with_capacity(nb);
        let mut idx: Vec<usize> = Vec::new();
        for b in 0..nb {
            let pos = pos0 + b;
            let nv = (pos + 1) / kp;
            if nv <= c.top {
                out.push(None);
                continue;
            }
            let sc = &scores[b * nv_max..b * nv_max + nv];
            idx.clear();
            idx.extend(0..nv);
            // the best `top` blocks (ties: the earlier block)
            idx.select_nth_unstable_by(c.top - 1, |&a, &z| sc[z].total_cmp(&sc[a]).then(a.cmp(&z)));
            let mut picked = idx[..c.top].to_vec();
            picked.sort_unstable();
            let mut list: Vec<usize> = picked.iter().flat_map(|&j| j * kp..(j + 1) * kp).collect();
            list.extend(nv * kp..=pos);
            out.push(Some(list));
        }
        Ok(out)
    }

    /// A hyper-connection mixer for the batch: `res` holds hc streams of n_embd per token. cur[b] = the mean over the
    /// streams of xn * sigmoid(up(silu(down(xn) / hc))), xn = each stream RMS-normalised; inject[b] = the mixer's
    /// inject values / hc (left alone when the mixer has none).
    fn hc_mix(&self, mix: &HcMix, res: &[f32], cur: &mut [f32], inject: &mut [f32]) -> Result<()> {
        let m = self.m;
        let (ne, hc, eps) = (m.hp.n_embd, m.hp.hc, m.hp.eps);
        let w = hc * ne;
        let nb = res.len() / w;
        let inv = 1.0 / hc as f32;
        let mut xn = vec![0f32; nb * w];
        for ((o, r), g) in xn.chunks_exact_mut(ne).zip(res.chunks_exact(ne)).zip(mix.norm.chunks_exact(ne).cycle()) {
            ops::rms_norm(r, g, eps, o);
        }
        let mut acts: Vec<Act> = (0..nb).map(|_| Act::new(&[])).collect();
        set_acts(&xn, None, 0.0, w, &mut acts);
        let refs: Vec<&Act> = acts.iter().collect();
        let rows = mix.down.rows;
        let mut lo = vec![0f32; nb * rows];
        m.mm(mix.down, &refs, &mut lo)?;
        lo.iter_mut().for_each(|v| *v *= inv);
        if let Some(t) = mix.inject {
            m.mm(t, &refs, inject)?;
            inject.iter_mut().for_each(|v| *v *= inv);
        } else if rows > mix.lr {
            for (dst, src) in inject.chunks_exact_mut(hc).zip(lo.chunks_exact(rows)) {
                dst.copy_from_slice(&src[mix.lr..mix.lr + hc]);
            }
        }
        let mut la: Vec<Act> = lo
            .chunks_exact(rows)
            .map(|r| {
                let s: Vec<f32> = r[..mix.lr].iter().map(|&v| ops::silu(v)).collect();
                Act::new(&s)
            })
            .collect();
        la.shrink_to_fit();
        let mut gate = vec![0f32; nb * w];
        m.mm(mix.up, &la.iter().collect::<Vec<_>>(), &mut gate)?;
        for b in 0..nb {
            let c = &mut cur[b * ne..(b + 1) * ne];
            c.fill(0.0);
            for s in 0..hc {
                let at = b * w + s * ne;
                for ((cv, x), g) in c.iter_mut().zip(&xn[at..at + ne]).zip(&gate[at..at + ne]) {
                    *cv += x / (1.0 + (-g).exp());
                }
            }
            c.iter_mut().for_each(|v| *v *= inv);
        }
        Ok(())
    }

    /// Qwen 4's hash embedding for the batch (tokens self.toks[pos0..]), added to the streams `x`: per token, the
    /// table rows its n-gram hashes pick give e; key = norm(K e) per stream, value = V e; stream s gets
    /// value * sigmoid(signed sqrt(key_s . norm(x_s) / sqrt(n_embd))), plus silu of a causal conv (taps `ngram`
    /// tokens apart) over the normalised gated values.
    fn ple_pass(&mut self, p: &QPle, pos0: usize, x: &mut [f32]) -> Result<()> {
        let m = self.m;
        let h = m.hash.as_ref().ok_or("no hash table")?;
        let (ne, hc, eps) = (m.hp.n_embd, m.hp.hc, m.hp.eps);
        let w = hc * ne;
        let nb = x.len() / w;
        let heads = (h.ngram - 1) * h.per_gram;
        let dim = h.table.cols;
        // the rows of the table and their values
        let mut emb = vec![0f32; nb * heads * dim];
        let mut rows = vec![0usize; heads];
        let tq = m.qm(h.table);
        for b in 0..nb {
            hash_rows(h, &self.toks, pos0 + b, &mut rows);
            for (k, &r) in rows.iter().enumerate() {
                let at = (b * heads + k) * dim;
                tq.row_f32(r, &mut emb[at..at + dim]);
            }
        }
        let ea: Vec<Act> = emb.chunks_exact(heads * dim).map(Act::new).collect();
        let refs: Vec<&Act> = ea.iter().collect();
        let mut key = vec![0f32; nb * w];
        let mut value = vec![0f32; nb * ne];
        m.mm(p.key, &refs, &mut key)?;
        m.mm(p.value, &refs, &mut value)?;
        // gated values (added to the streams) and their normalised copy (the conv's input)
        let mut gated = vec![0f32; nb * w];
        let mut normed = vec![0f32; nb * w];
        let (mut kn, mut qn) = (vec![0f32; ne], vec![0f32; ne]);
        let isq = 1.0 / (ne as f32).sqrt();
        for b in 0..nb {
            for s in 0..hc {
                let at = b * w + s * ne;
                let ws = s * ne..(s + 1) * ne;
                ops::rms_norm(&key[at..at + ne], &p.norm_key[ws.clone()], eps, &mut kn);
                ops::rms_norm(&x[at..at + ne], &p.norm_query[ws.clone()], eps, &mut qn);
                let sc = kn.iter().zip(&qn).map(|(a, c)| a * c).sum::<f32>() * isq;
                // ggml_sgn: 0 for 0
                let sgn = if sc > 0.0 { 1.0 } else if sc < 0.0 { -1.0 } else { 0.0 };
                let g = 1.0 / (1.0 + (-(sgn * sc.abs().max(1e-6).sqrt())).exp());
                for (o, v) in gated[at..at + ne].iter_mut().zip(&value[b * ne..(b + 1) * ne]) {
                    *o = v * g;
                }
                ops::rms_norm(&gated[at..at + ne], &p.norm_conv[ws], eps, &mut normed[at..at + ne]);
            }
        }
        // causal depthwise conv per channel over [history | this batch], taps spaced ngram tokens apart
        let (kern, dil) = (h.kernel, h.ngram);
        let hl = (kern - 1) * dil;
        let mut seq = vec![0f32; hl + nb];
        for c in 0..w {
            let hist = &mut self.ple_hist[c * hl..(c + 1) * hl];
            seq[..hl].copy_from_slice(hist);
            for b in 0..nb {
                seq[hl + b] = normed[b * w + c];
            }
            let taps = &p.conv[c * kern..(c + 1) * kern];
            for b in 0..nb {
                let mut acc = 0f32;
                for (k, wv) in taps.iter().enumerate() {
                    acc += wv * seq[hl + b - (kern - 1 - k) * dil];
                }
                x[b * w + c] += gated[b * w + c] + ops::silu(acc);
            }
            hist.copy_from_slice(&seq[nb..nb + hl]);
        }
        Ok(())
    }

    /// One gated delta-net layer for the batch (tokens in order; heads in parallel): out[b] = the layer's output for
    /// token b (before the residual add). Same arithmetic as ggml's gated_delta_net.
    fn gdn_pass(&mut self, l: usize, g: &Gdn, acts: &[Act], out: &mut [f32]) -> std::result::Result<(), String> {
        let m = self.m;
        let hp = &m.hp;
        let ss = hp.ssm.ok_or("no delta-net sizes")?;
        let nb = acts.len();
        let (d, nk, nv, kc) = (ss.d_state, ss.n_group, ss.dt_rank, ss.d_conv);
        let (key_dim, vdim, conv_dim) = (ss.key_dim(), ss.d_inner, ss.conv_dim());
        let refs: Vec<&Act> = acts.iter().collect();
        let mut qkv = vec![0f32; nb * conv_dim];
        let mut z = vec![0f32; nb * vdim];
        let mut beta = vec![0f32; nb * nv];
        let mut alpha = vec![0f32; nb * nv];
        m.mm(g.qkv, &refs, &mut qkv)?;
        m.mm(g.z, &refs, &mut z)?;
        m.mm(g.beta, &refs, &mut beta)?;
        m.mm(g.alpha, &refs, &mut alpha)?;
        let rec = self.rec[l].as_mut().ok_or("no delta-net state")?;
        let mut y = vec![0f32; nb * vdim];
        let scale = 1.0 / (d as f32).sqrt();
        let eps = hp.eps;
        let pool = tessera_cpu::pool::global();
        // causal depthwise conv over [the last kc-1 inputs | this token] for every token, then SiLU: channels in
        // parallel, each walking the tokens with its history in registers
        {
            let chunk = 64;
            let (xs, hs) = (SharedMut::new(&mut qkv), SharedMut::new(&mut rec.conv));
            pool.run(conv_dim.div_ceil(chunk), &|t| {
                for c in t * chunk..((t + 1) * chunk).min(conv_dim) {
                    let w = &g.conv[c * kc..(c + 1) * kc];
                    // SAFETY: task t owns channels t*chunk.. of every token and of the history
                    let hist = unsafe { hs.slice(c * (kc - 1), kc - 1) };
                    let mut h = [0f32; 8];
                    h[..kc - 1].copy_from_slice(hist);
                    for b in 0..nb {
                        let xc = unsafe { &mut xs.slice(b * conv_dim + c, 1)[0] };
                        let mut acc = *xc * w[kc - 1];
                        for i in 0..kc - 1 {
                            acc += h[i] * w[i];
                        }
                        h.copy_within(1..kc - 1, 0);
                        h[kc - 2] = *xc;
                        *xc = ops::silu(acc);
                    }
                    hist.copy_from_slice(&h[..kc - 1]);
                }
            });
        }
        // q and k: L2-normalised per head
        for b in 0..nb {
            for h in qkv[b * conv_dim..b * conv_dim + 2 * key_dim].chunks_exact_mut(d) {
                let n = (h.iter().map(|v| v * v).sum::<f32>() + eps).sqrt();
                h.iter_mut().for_each(|v| *v /= n);
            }
        }
        // the delta rule: one task per value head, running through all tokens of the batch with its own state
        {
            let (qkv, beta, alpha) = (&qkv, &beta, &alpha);
            let (ssh, ysh) = (SharedMut::new(&mut rec.s), SharedMut::new(&mut y));
            pool.run(nv, &|h| {
                let kh = h % nk;
                // SAFETY: head h owns its state rows and its output slices
                let s = unsafe { ssh.slice(h * d * d, d * d) };
                for b in 0..nb {
                    let xb = &qkv[b * conv_dim..(b + 1) * conv_dim];
                    let (qh, kv, vh) = (&xb[kh * d..(kh + 1) * d], &xb[key_dim + kh * d..key_dim + (kh + 1) * d], &xb[2 * key_dim + h * d..2 * key_dim + (h + 1) * d]);
                    let bt = 1.0 / (1.0 + (-beta[b * nv + h]).exp());
                    let x = alpha[b * nv + h] + g.dt_bias[h];
                    let softplus = if x > 20.0 { x } else { x.exp().ln_1p() };
                    let decay = (softplus * g.a[h]).exp();
                    let yh = unsafe { ysh.slice(b * vdim + h * d, d) };
                    for (j, row) in s.chunks_exact_mut(d).enumerate() {
                        // eight independent sums so the loops vectorise
                        let mut sk = [0f32; 8];
                        for ((r8, k8), _) in row.chunks_exact_mut(8).zip(kv.chunks_exact(8)).zip(0..) {
                            for l in 0..8 {
                                r8[l] *= decay;
                                sk[l] += r8[l] * k8[l];
                            }
                        }
                        let delta = (vh[j] - sk.iter().sum::<f32>()) * bt;
                        let mut o = [0f32; 8];
                        for ((r8, k8), q8) in row.chunks_exact_mut(8).zip(kv.chunks_exact(8)).zip(qh.chunks_exact(8)) {
                            for l in 0..8 {
                                r8[l] += delta * k8[l];
                                o[l] += r8[l] * q8[l];
                            }
                        }
                        yh[j] = o.iter().sum::<f32>() * scale;
                    }
                }
            });
        }
        // gated RMS norm per value head: norm(y) * silu(z) (Qwen 4: * sigmoid(z))
        for (yh, zh) in y.chunks_exact_mut(d).zip(z.chunks_exact(d)) {
            ops::rms_norm_inplace(yh, &g.norm, eps);
            for (yv, zv) in yh.iter_mut().zip(zh) {
                *yv *= if g.sig_gate { 1.0 / (1.0 + (-zv).exp()) } else { ops::silu(*zv) };
            }
        }
        let mut ya: Vec<Act> = (0..nb).map(|_| Act::new(&[])).collect();
        set_acts(&y, None, 0.0, vdim, &mut ya);
        m.mm(g.out, &ya.iter().collect::<Vec<_>>(), out)
    }

    /// Mixture of experts: each token picks its top experts; tokens are grouped per expert so each expert's
    /// weights are read once per batch.
    /// The experts for a batch: out[b] = sum of the chosen experts' outputs (and the shared expert's), weighted.
    /// `cpu_only`: ignore GPU copies of the weights (the caller is the GPU pass handing the experts over).
    #[allow(clippy::too_many_arguments)]
    fn moe(&self, router: TRef, gate: TRef, up: TRef, down: TRef, shared: Option<&Shared>, acts: &[Act], out: &mut [f32], cpu_only: bool) -> Result<()> {
        let hp = &self.m.hp;
        let (nb, ne, n_exp, k) = (acts.len(), hp.n_embd, hp.n_expert, hp.n_expert_used);
        let mut logits = vec![0f32; nb * n_exp];
        let refs: Vec<&Act> = acts.iter().collect();
        if cpu_only {
            ops::matmul_refs(&self.m.qm(router), &refs, &mut logits);
        } else {
            self.m.mm(router, &refs, &mut logits)?;
        }
        // per expert: (token, weight)
        let mut routed: Vec<Vec<(usize, f32)>> = vec![Vec::new(); n_exp];
        let mut idx: Vec<usize> = Vec::with_capacity(n_exp);
        for (b, l) in logits.chunks_exact_mut(n_exp).enumerate() {
            ops::softmax(l);
            idx.clear();
            idx.extend(0..n_exp);
            // the k largest, in no particular order (no full sort of all experts)
            if k < n_exp {
                idx.select_nth_unstable_by(k - 1, |&a, &c| l[c].total_cmp(&l[a]));
            }
            let top = &idx[..k];
            // weights renormalised over the chosen experts (Mixtral, Qwen3-MoE)
            let sum: f32 = top.iter().map(|&e| l[e]).sum();
            for &e in top {
                routed[e].push((b, l[e] / sum));
            }
        }
        let mut jobs: Vec<ExpertJob> = routed
            .into_iter()
            .enumerate()
            .filter(|(_, t)| !t.is_empty())
            .map(|(e, toks)| ExpertJob { gate: gate.expert(e, n_exp), up: up.expert(e, n_exp), down: down.expert(e, n_exp), toks })
            .collect();
        if let Some(sh) = shared {
            // the shared expert, weighted by sigmoid(gate_inp . x) per token
            let toks = (0..nb)
                .map(|b| {
                    let gx: f32 = acts[b].f.iter().zip(&sh.gate_inp).map(|(a, w)| a * w).sum();
                    (b, 1.0 / (1.0 + (-gx).exp()))
                })
                .collect();
            jobs.push(ExpertJob { gate: sh.gate, up: sh.up, down: sh.down, toks });
        }
        out.fill(0.0);
        // experts in GPU memory (hybrid placement) go one at a time through the GPU; the rest together on the CPU
        let (on_gpu, on_cpu): (Vec<ExpertJob>, Vec<ExpertJob>) =
            jobs.into_iter().partition(|j| !cpu_only && self.m.gpu.is_some() && [j.gate, j.up, j.down].iter().any(|t| t.dev.is_some()));
        for j in &on_gpu {
            let xs: Vec<&Act> = j.toks.iter().map(|&(b, _)| &acts[b]).collect();
            let mut y = vec![0f32; j.toks.len() * ne];
            self.ffn(j.gate, j.up, j.down, &xs, &mut y)?;
            for (&(b, w), yr) in j.toks.iter().zip(y.chunks_exact(ne)) {
                for (o, v) in out[b * ne..(b + 1) * ne].iter_mut().zip(yr) {
                    *o += w * v;
                }
            }
        }
        self.experts_cpu(&on_cpu, acts, out);
        Ok(())
    }

    /// Gemma 4's expert block for the batch: out[b] = sum of the chosen experts' outputs, each weighted by its
    /// renormalised router probability times the expert's down scale.
    fn moe_g4(&self, g: &G4Moe, x: &[f32], out: &mut [f32]) -> Result<()> {
        let hp = &self.m.hp;
        let (ne, n_exp, k) = (hp.n_embd, hp.n_expert, hp.n_expert_used);
        let nb = x.len() / ne;
        let mut ra: Vec<Act> = (0..nb).map(|_| Act::new(&[])).collect();
        set_acts(x, Some(&g.in_scale[..]), hp.eps, ne, &mut ra);
        let mut logits = vec![0f32; nb * n_exp];
        ops::matmul_refs(&self.m.qm(g.router), &ra.iter().collect::<Vec<_>>(), &mut logits);
        let mut ea: Vec<Act> = (0..nb).map(|_| Act::new(&[])).collect();
        set_acts(x, Some(&g.pre_norm[..]), hp.eps, ne, &mut ea);
        let mut routed: Vec<Vec<(usize, f32)>> = vec![Vec::new(); n_exp];
        let mut idx: Vec<usize> = Vec::with_capacity(n_exp);
        for (b, l) in logits.chunks_exact_mut(n_exp).enumerate() {
            ops::softmax(l);
            idx.clear();
            idx.extend(0..n_exp);
            if k < n_exp {
                idx.select_nth_unstable_by(k - 1, |&a, &c| l[c].total_cmp(&l[a]));
            }
            let top = &idx[..k];
            let sum: f32 = top.iter().map(|&e| l[e]).sum();
            for &e in top {
                routed[e].push((b, l[e] / sum * g.down_scale[e]));
            }
        }
        let jobs: Vec<ExpertJob> = routed
            .into_iter()
            .enumerate()
            .filter(|(_, t)| !t.is_empty())
            .map(|(e, toks)| {
                let gu = g.gate_up.expert(e, n_exp);
                ExpertJob { gate: gu.rows_range(0, g.ff), up: gu.rows_range(g.ff, g.ff), down: g.down.expert(e, n_exp), toks }
            })
            .collect();
        out.fill(0.0);
        self.experts_cpu(&jobs, &ea, out);
        Ok(())
    }

    /// Every expert of the batch on the CPU in four pool jobs (gate and up of all experts, the GLU, down of all
    /// experts, the weighted sum) instead of four per expert: decoding a token of a MoE model meets ~9 small experts
    /// per layer, and the hand-offs between threads cost more than the products. out[b] += w * expert(x_b).
    fn experts_cpu(&self, jobs: &[ExpertJob], acts: &[Act], out: &mut [f32]) {
        if jobs.is_empty() {
            return;
        }
        let m = self.m;
        let (ne, gelu) = (m.hp.n_embd, m.gelu);
        let pool = tessera_cpu::pool::global();
        let per_pass = tessera_cpu::tune::acts_per_pass();
        let mats: Vec<[QMatrix; 3]> = jobs.iter().map(|j| [m.qm(j.gate), m.qm(j.up), m.qm(j.down)]).collect();
        let xs: Vec<Vec<&Act>> = jobs.iter().map(|j| j.toks.iter().map(|&(b, _)| &acts[b]).collect()).collect();
        // where each job's gate/up results start ([token][row]), and where its hidden activations start
        let (mut goff, mut hoff) = (Vec::with_capacity(jobs.len()), Vec::with_capacity(jobs.len()));
        let (mut gn, mut hn) = (0, 0);
        for j in jobs {
            goff.push(gn);
            hoff.push(hn);
            gn += j.toks.len() * j.gate.rows;
            hn += j.toks.len();
        }
        // tasks of CH rows over every job
        const CH: usize = 16;
        let tasks = |rows: &dyn Fn(usize) -> usize| -> Vec<(usize, usize)> {
            (0..jobs.len()).flat_map(|j| (0..rows(j).div_ceil(CH)).map(move |c| (j, c * CH))).collect()
        };
        let mut g = vec![0f32; gn];
        let mut u = vec![0f32; gn];
        {
            let t1 = tasks(&|j| jobs[j].gate.rows);
            let (gs, us) = (SharedMut::new(&mut g), SharedMut::new(&mut u));
            pool.run(t1.len(), &|t| {
                let (j, r0) = t1[t];
                let ff = jobs[j].gate.rows;
                let mut tmp = [0f32; tessera_cpu::qdot::MAX_N];
                for r in r0..(r0 + CH).min(ff) {
                    for (c, grp) in xs[j].chunks(per_pass).enumerate() {
                        for (mat, dst) in [(&mats[j][0], &gs), (&mats[j][1], &us)] {
                            mat.row_dots(r, grp, &mut tmp[..grp.len()]);
                            for (kk, v) in tmp[..grp.len()].iter().enumerate() {
                                // SAFETY: task t writes only rows r0..r0+CH of job j
                                let cell = unsafe { dst.slice(goff[j] + (c * per_pass + kk) * ff + r, 1) };
                                cell[0] = *v;
                            }
                        }
                    }
                }
            });
        }
        // GLU and the 8-bit copy for down, one task per (job, token)
        let mut hs: Vec<Act> = (0..hn).map(|_| Act::new(&[])).collect();
        {
            let pairs: Vec<(usize, usize)> = (0..jobs.len()).flat_map(|j| (0..jobs[j].toks.len()).map(move |i| (j, i))).collect();
            let (gs, hsh) = (SharedMut::new(&mut g), SharedMut::new(&mut hs));
            let u = &u;
            pool.run(pairs.len(), &|t| {
                let (j, i) = pairs[t];
                let ff = jobs[j].gate.rows;
                let o = goff[j] + i * ff;
                // SAFETY: task t touches only its own row of g and its own entry of hs
                let row = unsafe { gs.slice(o, ff) };
                for (gv, uv) in row.iter_mut().zip(&u[o..o + ff]) {
                    *gv = if gelu { ops::gelu(*gv) } else { ops::silu(*gv) } * uv;
                }
                let h = unsafe { hsh.slice(hoff[j] + i, 1) };
                h[0].set(row);
            });
        }
        // down for every job: y[(hoff + i) * ne + r]
        let mut y = vec![0f32; hn * ne];
        {
            let t3 = tasks(&|j| jobs[j].down.rows);
            let ys = SharedMut::new(&mut y);
            let hs = &hs;
            pool.run(t3.len(), &|t| {
                let (j, r0) = t3[t];
                let rows = jobs[j].down.rows;
                let h: Vec<&Act> = hs[hoff[j]..hoff[j] + jobs[j].toks.len()].iter().collect();
                let mut tmp = [0f32; tessera_cpu::qdot::MAX_N];
                for r in r0..(r0 + CH).min(rows) {
                    for (c, grp) in h.chunks(per_pass).enumerate() {
                        mats[j][2].row_dots(r, grp, &mut tmp[..grp.len()]);
                        for (kk, v) in tmp[..grp.len()].iter().enumerate() {
                            // SAFETY: task t writes only rows r0..r0+CH of job j's outputs
                            let cell = unsafe { ys.slice((hoff[j] + c * per_pass + kk) * ne + r, 1) };
                            cell[0] = *v;
                        }
                    }
                }
            });
        }
        // weighted sum into each token's output, one task per token
        let nb = out.len() / ne;
        let mut by_tok: Vec<Vec<(usize, f32)>> = vec![Vec::new(); nb];
        for (j, job) in jobs.iter().enumerate() {
            for (i, &(b, w)) in job.toks.iter().enumerate() {
                by_tok[b].push((hoff[j] + i, w));
            }
        }
        let os = SharedMut::new(out);
        let y = &y;
        pool.run(nb, &|b| {
            // SAFETY: task b writes only row b
            let or = unsafe { os.slice(b * ne, ne) };
            for &(h, w) in &by_tok[b] {
                for (o, v) in or.iter_mut().zip(&y[h * ne..(h + 1) * ne]) {
                    *o += w * v;
                }
            }
        });
    }
}

/// One expert's share of a batch: its weights and the (token, weight) pairs routed to it.
struct ExpertJob {
    gate: TRef,
    up: TRef,
    down: TRef,
    toks: Vec<(usize, f32)>,
}

/// The 8-bit activations of every token's row of `x` (after the RMS norm with `w`, if given), one task per token.
fn set_acts(x: &[f32], w: Option<&[f32]>, eps: f32, ne: usize, acts: &mut [Act]) {
    let sh = SharedMut::new(acts);
    let n = acts.len();
    tessera_cpu::pool::global().run(n, &|b| {
        let row = &x[b * ne..(b + 1) * ne];
        // SAFETY: task b touches only entry b
        let a = &mut unsafe { sh.slice(b, 1) }[0];
        match w {
            Some(w) => {
                let mut xn = vec![0f32; ne];
                ops::rms_norm(row, w, eps, &mut xn);
                a.set(&xn);
            }
            None => a.set(row),
        }
    });
}

/// Hyper-connections: the block's output `o` goes into every stream s of `x`, times 2 sigmoid(inject_s).
fn hc_combine(x: &mut [f32], o: &[f32], inject: &[f32], hc: usize) {
    let ne = o.len() / (inject.len() / hc);
    for ((xs, ob), ib) in x.chunks_exact_mut(hc * ne).zip(o.chunks_exact(ne)).zip(inject.chunks_exact(hc)) {
        for (st, &iv) in xs.chunks_exact_mut(ne).zip(ib) {
            let wv = 2.0 / (1.0 + (-iv).exp());
            st.iter_mut().zip(ob).for_each(|(a, v)| *a += v * wv);
        }
    }
}

/// The table rows of token `at`'s n-gram hashes (Qwen 4): ctx = this token and the ngram - 1 before it (an EOS
/// before it, or the start of the text, cuts the window: those read as EOS); for n = 2..=ngram,
/// mixed = xor of ctx[j] * mult[j] (j < n, wrapping u64), and head i of that n-gram reads row mixed % vocab_i + offset_i.
fn hash_rows(h: &PleHash, toks: &[u32], at: usize, out: &mut [usize]) {
    let mut ctx = [0u64; 8];
    ctx[0] = toks[at] as u64;
    let mut cut = false;
    for s in 1..h.ngram {
        let t = if cut || at < s { None } else { Some(toks[at - s]) };
        cut = cut || t.is_none_or(|t| t == h.eos);
        ctx[s] = if cut { h.eos as u64 } else { t.unwrap_or(0) as u64 };
    }
    for n in 2..=h.ngram {
        let mut mixed = ctx[0].wrapping_mul(h.mult[0]);
        for j in 1..n {
            mixed ^= ctx[j].wrapping_mul(h.mult[j]);
        }
        for g in 0..h.per_gram {
            let i = (n - 2) * h.per_gram + g;
            out[i] = (mixed % h.vocab[i] + h.offsets[i]) as usize;
        }
    }
}

fn add(x: &mut [f32], b: Option<&[f32]>) {
    if let Some(b) = b {
        for (a, v) in x.iter_mut().zip(b) {
            *a += v;
        }
    }
}

/// The GPU to use. TESSERA_GPU=off | cuda | vulkan; by default CUDA when there is an NVIDIA GPU, else Vulkan.
pub fn gpu_auto() -> (Option<Arc<dyn Backend>>, String) {
    let want = std::env::var("TESSERA_GPU").unwrap_or_default();
    if matches!(want.as_str(), "off" | "cpu" | "none") {
        return (None, "GPU off (TESSERA_GPU)".into());
    }
    let mut why = Vec::new();
    if want != "vulkan" {
        match tessera_cuda::Cuda::open(0) {
            Ok(c) => return (Some(Arc::new(c) as Arc<dyn Backend>), String::new()),
            Err(e) => why.push(e),
        }
    }
    if want != "cuda" {
        match tessera_vulkan::Vulkan::open() {
            Ok(v) => return (Some(Arc::new(v) as Arc<dyn Backend>), String::new()),
            Err(e) => why.push(e),
        }
    }
    (None, format!("CPU only ({})", why.join("; ")))
}
