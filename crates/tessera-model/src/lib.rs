//! Loading a GGUF model and running it on the CPU, one token at a time.
//! Step 1 architectures: llama (Llama 1/2/3, Mistral, TinyLlama...), qwen2, qwen3. Correctness first: the output
//! is compared with llama.cpp in CI; speed (fused quantised kernels, batching, GPU) comes in the next steps.

mod mmap;
pub mod profile;
pub mod sample;

use std::path::Path;
use tessera_cpu::ops::{self, QMatrix};
use tessera_cpu::pool::SharedMut;
use tessera_cpu::qdot::Act;
use tessera_cpu::quant;
use tessera_gguf::{Endian, GgmlType, Gguf};
use tessera_tokenizer::Tokenizer;

pub use mmap::Mmap;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Arch {
    Llama,
    Qwen2,
    Qwen3,
}

impl Arch {
    fn from_name(s: &str) -> Option<Arch> {
        Some(match s {
            "llama" => Arch::Llama,
            "qwen2" => Arch::Qwen2,
            "qwen3" => Arch::Qwen3,
            _ => return None,
        })
    }

    /// GGUF stores Llama's Q/K so that neighbouring values form rotary pairs; Qwen uses the NeoX half split.
    fn neox(self) -> bool {
        self != Arch::Llama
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
}

#[derive(Clone, Copy)]
struct TRef {
    start: usize,
    len: usize,
    ty: GgmlType,
    rows: usize,
    cols: usize,
}

struct Layer {
    attn_norm: Vec<f32>,
    wq: TRef,
    wk: TRef,
    wv: TRef,
    wo: TRef,
    bq: Option<Vec<f32>>,
    bk: Option<Vec<f32>>,
    bv: Option<Vec<f32>>,
    q_norm: Option<Vec<f32>>,
    k_norm: Option<Vec<f32>>,
    ffn_norm: Vec<f32>,
    gate: TRef,
    up: TRef,
    down: TRef,
}

pub struct Model {
    map: Mmap,
    pub gguf: Gguf,
    pub arch: Arch,
    pub hp: HParams,
    pub tokenizer: Tokenizer,
    embd: TRef,
    output: TRef,
    output_norm: Vec<f32>,
    rope_freqs: Option<Vec<f32>>,
    layers: Vec<Layer>,
}

type Result<T> = std::result::Result<T, String>;

impl Model {
    pub fn open(path: impl AsRef<Path>) -> Result<Model> {
        let path = path.as_ref();
        let file = std::fs::File::open(path).map_err(|e| format!("{}: {e}", path.display()))?;
        let map = Mmap::open(&file).map_err(|e| format!("{}: could not map the file: {e}", path.display()))?;
        let gguf = tessera_gguf::read(&map[..], Some(map.len() as u64)).map_err(|e| e.to_string())?;
        if gguf.endian == Endian::Big {
            return Err("big-endian GGUF files can't be run yet".into());
        }
        if let Some((_, count)) = gguf.split() {
            return Err(format!("this model is split into {count} files; loading split models comes in a later step"));
        }
        let arch_name = gguf.architecture().unwrap_or("?").to_string();
        let arch = Arch::from_name(&arch_name)
            .ok_or_else(|| format!("architecture \"{arch_name}\" is not supported yet (this step runs llama, qwen2 and qwen3)"))?;
        let tokenizer = Tokenizer::from_gguf(&gguf)?;

        let u = |k: &str| gguf.arch_key(k).and_then(|v| v.as_u64()).map(|v| v as usize);
        let f = |k: &str| gguf.arch_key(k).and_then(|v| v.as_f64()).map(|v| v as f32);
        let need = |k: &str| u(k).ok_or_else(|| format!("the file has no {arch_name}.{k}"));
        let n_embd = need("embedding_length")?;
        let n_layer = need("block_count")?;
        let n_head = need("attention.head_count")?;
        let n_head_kv = u("attention.head_count_kv").unwrap_or(n_head);
        let head_dim = u("attention.key_length").unwrap_or(n_embd / n_head);
        if n_head == 0 || n_head_kv == 0 || n_head % n_head_kv != 0 {
            return Err(format!("odd head counts: {n_head} query heads, {n_head_kv} key/value heads"));
        }

        let m = Loader { g: &gguf, map: &map[..] };
        let embd = m.tref("token_embd.weight")?;
        let output = if gguf.tensor("output.weight").is_some() { m.tref("output.weight")? } else { embd };
        let n_vocab = embd.rows;
        let n_ff = u("feed_forward_length").unwrap_or(0);
        let hp = HParams {
            n_vocab,
            n_embd,
            n_layer,
            n_head,
            n_head_kv,
            head_dim,
            n_ff,
            eps: f("attention.layer_norm_rms_epsilon").unwrap_or(1e-5),
            rope_base: f("rope.freq_base").unwrap_or(10000.0),
            rope_dims: u("rope.dimension_count").unwrap_or(head_dim),
            ctx_train: u("context_length").unwrap_or(4096),
        };
        let q_dim = n_head * head_dim;
        let kv_dim = n_head_kv * head_dim;
        let mut layers = Vec::with_capacity(n_layer);
        for i in 0..n_layer {
            let t = |s: &str| format!("blk.{i}.{s}");
            let layer = Layer {
                attn_norm: m.vec(&t("attn_norm.weight"), n_embd)?,
                wq: m.mat(&t("attn_q.weight"), q_dim, n_embd)?,
                wk: m.mat(&t("attn_k.weight"), kv_dim, n_embd)?,
                wv: m.mat(&t("attn_v.weight"), kv_dim, n_embd)?,
                wo: m.mat(&t("attn_output.weight"), n_embd, q_dim)?,
                bq: m.opt_vec(&t("attn_q.bias"), q_dim)?,
                bk: m.opt_vec(&t("attn_k.bias"), kv_dim)?,
                bv: m.opt_vec(&t("attn_v.bias"), kv_dim)?,
                q_norm: m.opt_vec(&t("attn_q_norm.weight"), head_dim)?,
                k_norm: m.opt_vec(&t("attn_k_norm.weight"), head_dim)?,
                ffn_norm: m.vec(&t("ffn_norm.weight"), n_embd)?,
                gate: m.tref(&t("ffn_gate.weight"))?,
                up: m.tref(&t("ffn_up.weight"))?,
                down: m.tref(&t("ffn_down.weight"))?,
            };
            let ff = layer.gate.rows;
            if layer.gate.cols != n_embd || layer.up.rows != ff || layer.up.cols != n_embd || layer.down.rows != n_embd || layer.down.cols != ff {
                return Err(format!("layer {i}: feed-forward tensors have unexpected shapes"));
            }
            layers.push(layer);
        }
        let hp = HParams { n_ff: if hp.n_ff == 0 { layers.first().map_or(0, |l| l.gate.rows) } else { hp.n_ff }, ..hp };
        if embd.cols != n_embd || output.cols != n_embd {
            return Err("embedding / output tensors don't match the embedding length".into());
        }
        let output_norm = m.vec("output_norm.weight", n_embd)?;
        let rope_freqs = m.opt_vec("rope_freqs.weight", hp.rope_dims / 2)?;
        Ok(Model { map, gguf, arch, hp, tokenizer, embd, output, output_norm, rope_freqs, layers })
    }

    fn qm(&self, t: TRef) -> QMatrix<'_> {
        QMatrix::new(t.ty, t.rows, t.cols, &self.map[t.start..t.start + t.len]).expect("checked when loading")
    }

    /// Bytes of weights.
    pub fn weight_bytes(&self) -> u64 {
        self.gguf.tensor_bytes()
    }
}

struct Loader<'a> {
    g: &'a Gguf,
    map: &'a [u8],
}

impl Loader<'_> {
    fn tref(&self, name: &str) -> Result<TRef> {
        let t = self.g.tensor(name).ok_or_else(|| format!("the model has no tensor \"{name}\""))?;
        if !quant::supported(t.ty) {
            return Err(format!(
                "tensor \"{name}\" is {}, which this step can't run yet (it runs F32, F16, BF16, Q4_0, Q4_1, Q5_0, Q5_1, Q8_0, Q2_K-Q6_K, IQ4_NL, IQ4_XS)",
                t.ty
            ));
        }
        let cols = t.dims[0] as usize;
        let rows = t.dims[1..].iter().product::<u64>() as usize;
        let start = (self.g.data_offset + t.offset) as usize;
        let len = t.n_bytes() as usize;
        if start + len > self.map.len() {
            return Err(format!("tensor \"{name}\" reaches past the end of the file"));
        }
        Ok(TRef { start, len, ty: t.ty, rows, cols })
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
        quant::dequantize(t.ty, &self.map[t.start..t.start + t.len], &mut out);
        Ok(out)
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
    logits: Vec<f32>,
}

impl<'m> Session<'m> {
    /// `threads`: size of the shared CPU pool (only the first session's value counts).
    pub fn new(m: &'m Model, n_ctx: usize, threads: usize) -> Session<'m> {
        tessera_cpu::pool::init(threads);
        let hp = &m.hp;
        let kv_dim = hp.n_head_kv * hp.head_dim;
        Session {
            m,
            n_ctx,
            pos: 0,
            batch: MAX_BATCH,
            k_cache: (0..hp.n_layer).map(|_| vec![0.0; n_ctx * kv_dim]).collect(),
            v_cache: (0..hp.n_layer).map(|_| vec![0.0; n_ctx * kv_dim]).collect(),
            logits: vec![0.0; hp.n_vocab],
        }
    }

    pub fn reset(&mut self) {
        self.pos = 0;
    }

    /// Feed one token; returns the logits for the token after it.
    pub fn forward(&mut self, token: u32) -> std::result::Result<&[f32], String> {
        self.forward_batch(&[token])
    }

    /// Feed several tokens (a prompt); returns the logits after the last one.
    pub fn forward_batch(&mut self, tokens: &[u32]) -> std::result::Result<&[f32], String> {
        for chunk in tokens.chunks(self.batch.max(1)) {
            self.batch(chunk)?;
        }
        Ok(&self.logits[..])
    }

    fn batch(&mut self, tokens: &[u32]) -> std::result::Result<(), String> {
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
        let (ne, hd) = (hp.n_embd, hp.head_dim);
        let (q_dim, kv_dim) = (hp.n_head * hd, hp.n_head_kv * hd);
        let group = hp.n_head / hp.n_head_kv;
        let scale = 1.0 / (hd as f32).sqrt();
        let neox = m.arch.neox();
        let freqs = m.rope_freqs.as_deref();
        let pool = tessera_cpu::pool::global();

        let mut x = vec![0f32; nb * ne];
        for (b, &t) in tokens.iter().enumerate() {
            m.qm(m.embd).row_f32(t as usize, &mut x[b * ne..(b + 1) * ne]);
        }
        let mut xn = vec![0f32; ne];
        let mut acts: Vec<Act> = (0..nb).map(|_| Act::new(&[])).collect();
        let mut q = vec![0f32; nb * q_dim];
        let mut k = vec![0f32; nb * kv_dim];
        let mut v = vec![0f32; nb * kv_dim];
        let mut att = vec![0f32; nb * q_dim];
        let mut o = vec![0f32; nb * ne];
        let mut g = vec![0f32; nb * hp.n_ff];
        let mut u = vec![0f32; nb * hp.n_ff];
        let mut clock = profile::Clock::new(profile::on());
        let tables: Vec<Vec<(f32, f32)>> = (0..nb)
            .map(|b| {
                let mut t = Vec::new();
                ops::rope_table(pos0 + b, hp.rope_dims, hp.rope_base, freqs, &mut t);
                t
            })
            .collect();
        clock.lap("other");

        for (l, layer) in m.layers.iter().enumerate() {
            // attention
            for (b, a) in acts.iter_mut().enumerate() {
                ops::rms_norm(&x[b * ne..(b + 1) * ne], &layer.attn_norm, eps, &mut xn);
                a.set(&xn);
            }
            clock.lap("other");
            ops::matmul(&m.qm(layer.wq), &acts, &mut q);
            ops::matmul(&m.qm(layer.wk), &acts, &mut k);
            ops::matmul(&m.qm(layer.wv), &acts, &mut v);
            clock.lap("matmul qkv");
            for b in 0..nb {
                let (qb, kb, vb) = (&mut q[b * q_dim..(b + 1) * q_dim], &mut k[b * kv_dim..(b + 1) * kv_dim], &mut v[b * kv_dim..(b + 1) * kv_dim]);
                add(qb, layer.bq.as_deref());
                add(kb, layer.bk.as_deref());
                add(vb, layer.bv.as_deref());
                if let Some(w) = &layer.q_norm {
                    qb.chunks_exact_mut(hd).for_each(|h| ops::rms_norm_inplace(h, w, eps));
                }
                if let Some(w) = &layer.k_norm {
                    kb.chunks_exact_mut(hd).for_each(|h| ops::rms_norm_inplace(h, w, eps));
                }
                let pos = pos0 + b;
                qb.chunks_exact_mut(hd).for_each(|h| ops::rope_with(h, &tables[b], neox));
                kb.chunks_exact_mut(hd).for_each(|h| ops::rope_with(h, &tables[b], neox));
                self.k_cache[l][pos * kv_dim..(pos + 1) * kv_dim].copy_from_slice(kb);
                self.v_cache[l][pos * kv_dim..(pos + 1) * kv_dim].copy_from_slice(vb);
            }
            clock.lap("norm/rope");
            {
                let (kc, vc, qr) = (&self.k_cache[l], &self.v_cache[l], &q);
                let out = SharedMut::new(&mut att);
                pool.run(nb * hp.n_head, &|task| {
                    let (b, h) = (task / hp.n_head, task % hp.n_head);
                    let kh = h / group;
                    let n_keys = pos0 + b + 1;
                    let qh = &qr[b * q_dim + h * hd..b * q_dim + (h + 1) * hd];
                    let mut scores = vec![0f32; n_keys];
                    for (t, s) in scores.iter_mut().enumerate() {
                        let off = t * kv_dim + kh * hd;
                        *s = quant::dot(qh, &kc[off..off + hd]) * scale;
                    }
                    ops::softmax(&mut scores);
                    // SAFETY: each (b, h) task writes its own head slice
                    let dst = unsafe { out.slice(b * q_dim + h * hd, hd) };
                    dst.fill(0.0);
                    for (t, p) in scores.iter().enumerate() {
                        let off = t * kv_dim + kh * hd;
                        for (d, val) in dst.iter_mut().zip(&vc[off..off + hd]) {
                            *d += p * val;
                        }
                    }
                });
            }
            clock.lap("attention");
            for (b, a) in acts.iter_mut().enumerate() {
                a.set(&att[b * q_dim..(b + 1) * q_dim]);
            }
            clock.lap("other");
            ops::matmul(&m.qm(layer.wo), &acts, &mut o);
            clock.lap("matmul o");
            add(&mut x, Some(&o[..]));

            // feed-forward (SwiGLU)
            for (b, a) in acts.iter_mut().enumerate() {
                ops::rms_norm(&x[b * ne..(b + 1) * ne], &layer.ffn_norm, eps, &mut xn);
                a.set(&xn);
            }
            clock.lap("other");
            ops::matmul(&m.qm(layer.gate), &acts, &mut g);
            ops::matmul(&m.qm(layer.up), &acts, &mut u);
            clock.lap("matmul gate/up");
            for (gv, uv) in g.iter_mut().zip(&u) {
                *gv = ops::silu(*gv) * uv;
            }
            for (b, a) in acts.iter_mut().enumerate() {
                a.set(&g[b * hp.n_ff..(b + 1) * hp.n_ff]);
            }
            clock.lap("other");
            ops::matmul(&m.qm(layer.down), &acts, &mut o);
            clock.lap("matmul down");
            add(&mut x, Some(&o[..]));
        }
        // logits only for the last token
        let last = &x[(nb - 1) * ne..];
        ops::rms_norm(last, &m.output_norm, eps, &mut xn);
        clock.lap("other");
        ops::matvec(&m.qm(m.output), &Act::new(&xn), &mut self.logits);
        clock.lap("output");
        self.pos += nb;
        Ok(())
    }
}

fn add(x: &mut [f32], b: Option<&[f32]>) {
    if let Some(b) = b {
        for (a, v) in x.iter_mut().zip(b) {
            *a += v;
        }
    }
}
