//! The interface every GPU backend (CUDA, Vulkan) implements. Weights are uploaded once in their GGUF block layout;
//! a matrix product copies the activations in and the results out.

use tessera_gguf::GgmlType;

/// A weight matrix (or a whole 3-D expert tensor) in GPU memory: backend buffer id and byte offset.
#[derive(Clone, Copy, Debug)]
pub struct DevMat {
    pub buf: usize,
    pub offset: usize,
}

pub trait Backend: Send + Sync {
    /// "CUDA: NVIDIA GeForce RTX 3050 Laptop GPU (4.0 GB)"
    fn name(&self) -> String;
    /// Free GPU memory in bytes.
    fn free_memory(&self) -> u64;
    /// Whether this backend has a kernel for the type.
    fn supports(&self, ty: GgmlType) -> bool;
    /// Copy weights to the GPU; returns the buffer id.
    fn upload(&self, bytes: &[u8]) -> Result<usize, String>;
    /// out[b * rows + r] = W[r] . x[b * cols ..], for `nb` activation vectors laid out one after another in `x`.
    fn matmul(&self, w: DevMat, ty: GgmlType, rows: usize, cols: usize, x: &[f32], nb: usize, out: &mut [f32]) -> Result<(), String>;
    /// The device-side operations for running whole layers on the GPU, if this backend has them.
    fn graph(&self) -> Option<&dyn Graph> {
        None
    }
    /// GPU time per kernel since the last call (TESSERA_CUDA_PROFILE=1), as a table; empty when not profiling.
    fn report(&self) -> String {
        String::new()
    }
}

/// A float buffer in GPU memory (device address; add byte offsets for sub-ranges).
pub type DevF = u64;

/// One mixture-of-experts feed-forward for `nb` tokens (see `Graph::moe`). Expert tensors hold all experts, one
/// after another (`n_exp` x `n_ff` rows for gate/up, `n_exp` x `ne` for down).
#[derive(Clone, Copy, Debug)]
pub struct MoePass {
    pub router: (DevMat, GgmlType),
    pub gate: (DevMat, GgmlType),
    pub up: (DevMat, GgmlType),
    pub down: (DevMat, GgmlType),
    pub n_exp: usize,
    /// experts used per token
    pub k: usize,
    pub ne: usize,
    /// rows of one expert's gate/up
    pub n_ff: usize,
    pub nb: usize,
    /// 0: softmax, top k, renormalised (Mixtral, Qwen3-MoE); 1: not renormalised; 2: softmax over the k (gpt-oss)
    pub mode: u32,
    pub gelu: bool,
    /// input (nb x ne, already normed) and output (nb x ne)
    pub x: DevF,
    pub out: DevF,
    /// scratch: router logits (nb x n_exp), chosen ids (nb x k ints) and weights (nb x k), gate and up results
    /// (nb x k x n_ff each), expert outputs (nb x k x ne)
    pub logits: DevF,
    pub ids: DevF,
    pub wts: DevF,
    pub g: DevF,
    pub u: DevF,
    pub y: DevF,
}

/// One gated delta-net layer after its products (see `Graph::gdn`).
#[derive(Clone, Copy, Debug)]
pub struct GdnPass {
    /// conv input per token [q (nk*d) | k (nk*d) | v (nv*d)]; overwritten with the conv output
    pub x: DevF,
    /// output gate per token (nv*d)
    pub z: DevF,
    pub beta: DevF,
    pub alpha: DevF,
    /// conv taps [channel][tap], conv history [channel][kc-1]
    pub conv_w: DevF,
    pub conv_hist: DevF,
    pub dt: DevF,
    pub a: DevF,
    /// RMS norm weights of one value head
    pub norm: DevF,
    /// per value head d x d
    pub state: DevF,
    /// output per token (nv*d)
    pub y: DevF,
    pub nb: usize,
    pub d: usize,
    pub nk: usize,
    pub nv: usize,
    pub kc: usize,
    pub eps: f32,
}

/// Everything between the q/k/v products and attention for `nb` tokens, as one step (see `Graph::qkv_post`).
#[derive(Clone, Copy, Debug)]
pub struct QkvPost {
    pub q: DevF,
    pub k: DevF,
    pub v: DevF,
    pub kc: DevF,
    pub vc: DevF,
    pub bq: Option<DevF>,
    pub bk: Option<DevF>,
    pub bv: Option<DevF>,
    /// RMS norm weights (head_dim values) applied per head
    pub q_norm: Option<DevF>,
    pub k_norm: Option<DevF>,
    /// V normalised per head too, without a weight (Gemma 4)
    pub v_norm: bool,
    pub nb: usize,
    pub n_head: usize,
    /// 0: only the query (a layer that reads another layer's cache)
    pub n_kv: usize,
    pub hd: usize,
    /// rotated values per head; 0 = no rope on this layer
    pub n_dims: usize,
    pub pos0: usize,
    pub pscale: f32,
    pub base: f32,
    pub ff: Option<DevF>,
    pub neox: bool,
    pub mscale: f32,
    pub eps: f32,
}

/// From one branch's output to the next branch's input, for `rows` rows of `n` values (see `Graph::norm_chain`).
#[derive(Clone, Copy, Debug)]
pub struct NormChain {
    /// the residual stream, updated in place
    pub x: DevF,
    /// a branch's output to add to it (overwritten when `y_norm` is given)
    pub y: Option<DevF>,
    /// RMS norm weight for `y` before the add (Gemma)
    pub y_norm: Option<DevF>,
    /// x is multiplied by this after the add (1: not)
    pub scale: f32,
    /// the next branch's RMS norm: weight and output
    pub norm: Option<(DevF, DevF)>,
    pub n: usize,
    pub rows: usize,
    pub eps: f32,
}

/// `Graph::norm_chain` one step at a time.
pub fn norm_chain_steps<G: Graph + ?Sized>(g: &G, p: &NormChain) -> Result<(), String> {
    if let Some(y) = p.y {
        if let Some(w) = p.y_norm {
            g.rms_norm(y, w, y, p.n, p.rows, p.eps)?;
        }
        match p.norm {
            Some((w, out)) if p.scale == 1.0 => return g.add_rms_norm(p.x, y, w, out, p.n, p.rows, p.eps),
            _ => g.add(p.x, y, p.n * p.rows)?,
        }
    }
    if p.scale != 1.0 {
        g.scale(p.x, p.scale, p.n * p.rows)?;
    }
    match p.norm {
        Some((w, out)) => g.rms_norm(p.x, w, out, p.n, p.rows, p.eps),
        None => Ok(()),
    }
}

/// Operations on GPU-resident activations: a forward pass queues them all and waits once, at `read`.
pub trait Graph {
    fn alloc(&self, n: usize) -> Result<DevF, String>;
    fn write(&self, d: DevF, x: &[f32]) -> Result<(), String>;
    /// Waits for all queued work, then copies.
    fn read(&self, d: DevF, out: &mut [f32]) -> Result<(), String>;
    /// y[b * rows + r] = W[r] . x[b * cols ..]
    fn matmul(&self, w: DevMat, ty: GgmlType, rows: usize, cols: usize, x: DevF, y: DevF, nb: usize) -> Result<(), String>;
    /// `rows` rows of `n`: out = x / rms(x) * w (in place allowed)
    fn rms_norm(&self, x: DevF, w: DevF, out: DevF, n: usize, rows: usize, eps: f32) -> Result<(), String>;
    /// Rotary embedding; the rotated values are also multiplied by `mscale` (1 for most models).
    #[allow(clippy::too_many_arguments)]
    fn rope(&self, x: DevF, nb: usize, heads: usize, hd: usize, n_dims: usize, pos0: usize, pscale: f32, base: f32, ff: Option<DevF>, neox: bool, mscale: f32) -> Result<(), String>;
    #[allow(clippy::too_many_arguments)]
    fn attention(&self, q: DevF, kc: DevF, vc: DevF, out: DevF, scratch: DevF, nb: usize, n_head: usize, group: usize, hd: usize, kv_dim: usize, pos0: usize, window: usize, scale: f32, n_ctx: usize) -> Result<(), String>;
    fn add(&self, x: DevF, y: DevF, n: usize) -> Result<(), String>;
    fn add_bias(&self, x: DevF, bias: DevF, n: usize, total: usize) -> Result<(), String>;
    fn glu(&self, g: DevF, u: DevF, n: usize, gelu: bool) -> Result<(), String>;
    /// Start the queued work now (drivers may hold launches back until a wait); no wait.
    fn flush(&self) -> Result<(), String> {
        Ok(())
    }
    /// Whether `attention` (and the unfused q/k norm and rope) handle heads of `hd` values.
    fn attn_hd_ok(&self, hd: usize) -> bool {
        hd <= 256
    }
    /// Whether `scale` is there.
    fn can_scale(&self) -> bool {
        false
    }
    /// x *= s (`n` values)
    fn scale(&self, _x: DevF, _s: f32, _n: usize) -> Result<(), String> {
        Err("this GPU backend has no scale kernel".into())
    }
    /// Whether `glu_rows` is there.
    fn can_glu_rows(&self) -> bool {
        false
    }
    /// `rows` rows of `n`: g[r][i] = act(g[r][i]) * u[r * ustride + i] (gelu or silu)
    fn glu_rows(&self, _g: DevF, _u: DevF, _n: usize, _rows: usize, _ustride: usize, _gelu: bool) -> Result<(), String> {
        Err("this GPU backend has no glu_rows kernel".into())
    }
    /// `attention` with `srow` scratch floats per query row (n_ctx in `attention`); a bigger scratch lets the
    /// backend split short contexts over more blocks.
    #[allow(clippy::too_many_arguments)]
    fn attention_rows(&self, q: DevF, kc: DevF, vc: DevF, out: DevF, scratch: DevF, nb: usize, n_head: usize, group: usize, hd: usize, kv_dim: usize, pos0: usize, window: usize, scale: f32, n_ctx: usize, _srow: usize) -> Result<(), String> {
        self.attention(q, kc, vc, out, scratch, nb, n_head, group, hd, kv_dim, pos0, window, scale, n_ctx)
    }
    fn store_kv(&self, src: DevF, cache: DevF, n: usize, pos0: usize, total: usize) -> Result<(), String>;
    /// x += y, then out = rms_norm(x) * w (`rows` rows of `n`).
    #[allow(clippy::too_many_arguments)]
    fn add_rms_norm(&self, x: DevF, y: DevF, w: DevF, out: DevF, n: usize, rows: usize, eps: f32) -> Result<(), String> {
        self.add(x, y, n * rows)?;
        self.rms_norm(x, w, out, n, rows, eps)
    }
    /// x = (x + norm(y) * y_norm) * scale, then out = norm(x) * w: what lies between two branches of a layer, in as
    /// few steps as the backend can.
    fn norm_chain(&self, p: &NormChain) -> Result<(), String> {
        norm_chain_steps(self, p)
    }
    /// One token: y = act(W x) * u in one step (`rows` values). False: not supported, do it in steps.
    #[allow(clippy::too_many_arguments)]
    fn matmul_glu_row(&self, _w: (DevMat, GgmlType), _rows: usize, _cols: usize, _x: DevF, _u: DevF, _y: DevF, _nb: usize, _gelu: bool) -> Result<bool, String> {
        Ok(false)
    }
    /// Up to three products of the same input in one step (q, k and v). False: not supported, do them one by one.
    #[allow(clippy::too_many_arguments)]
    fn matmul3(&self, _w: [(DevMat, GgmlType, usize); 3], _cols: usize, _x: DevF, _y: [DevF; 3], _nb: usize) -> Result<bool, String> {
        Ok(false)
    }
    /// Whether this backend keeps the key/value cache in f16 for heads of `hd` values (then the cache buffers hold
    /// half as many floats, and only `qkv_post` and `attention` touch them).
    fn kv_half(&self, _hd: usize) -> bool {
        false
    }
    /// Biases, per-head q/k norms, rope and the KV-cache stores in one step. False: not supported, do them one by one.
    fn qkv_post(&self, _p: &QkvPost) -> Result<bool, String> {
        Ok(false)
    }
    /// y = act(Wg x) * (Wu x) in one pass. False: not supported for these formats / this batch, do it in steps.
    #[allow(clippy::too_many_arguments)]
    fn matmul_glu(&self, _gate: (DevMat, GgmlType), _up: (DevMat, GgmlType), _rows: usize, _cols: usize, _x: DevF, _y: DevF, _nb: usize, _gelu: bool) -> Result<bool, String> {
        Ok(false)
    }
    /// Whether this backend runs gated delta-net layers (and gated queries) with head size `d`.
    fn gdn_ok(&self, _d: usize) -> bool {
        false
    }
    /// Conv, delta rule and gated norm of one gated delta-net layer for `nb` tokens in order.
    fn gdn(&self, _p: &GdnPass) -> Result<(), String> {
        Err("this GPU backend has no gated delta-net kernels".into())
    }
    /// Gated query: per head [query | gate] (rows x 2*hd) into q and gate (rows x hd each).
    fn split_gate(&self, _qg: DevF, _q: DevF, _gate: DevF, _rows: usize, _hd: usize) -> Result<(), String> {
        Err("no split_gate".into())
    }
    /// x *= sigmoid(g)
    fn mul_sigmoid(&self, _x: DevF, _g: DevF, _n: usize) -> Result<(), String> {
        Err("no mul_sigmoid".into())
    }
    /// Whether `moe` handles experts in these formats.
    fn moe_ok(&self, _router: GgmlType, _gate: GgmlType, _up: GgmlType, _down: GgmlType) -> bool {
        false
    }
    /// Router, top-k choice, the chosen experts and their weighted sum, all on the GPU.
    fn moe(&self, _p: &MoePass) -> Result<(), String> {
        Err("this GPU backend has no mixture-of-experts kernels".into())
    }
    /// The position the next forward pass starts at, for backends that read it from GPU memory (so a recorded
    /// pass can be replayed for the next token). The `pos0` given to rope / attention / store_kv must equal it.
    fn set_pos(&self, _pos: usize) -> Result<(), String> {
        Ok(())
    }
    /// Run the pass recorded under `key` again (after `set_pos` and the new inputs are written), if there is
    /// one and nothing it uses has moved. False: record it instead.
    fn replay(&self, _key: u64) -> Result<bool, String> {
        Ok(false)
    }
    /// Start recording the operations that follow (CUDA Graphs); `end` runs them with one launch and keeps the
    /// recording under `key` for `replay`.
    fn begin(&self) -> Result<(), String> {
        Ok(())
    }
    fn end(&self, _key: u64) -> Result<(), String> {
        Ok(())
    }
}
