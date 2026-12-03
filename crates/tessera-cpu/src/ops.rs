//! The few math operations a transformer forward pass needs, on f32, CPU.

use crate::pool::{self, SharedMut};
use crate::qdot::{self, Act, Kind};
use crate::quant::{self, BlockFn};
use tessera_gguf::GgmlType;

/// A 2-D weight matrix in its file format: `rows` rows of `cols` values, rows stored one after another.
#[derive(Clone, Copy)]
pub struct QMatrix<'a> {
    pub ty: GgmlType,
    pub rows: usize,
    pub cols: usize,
    pub data: &'a [u8],
    f: BlockFn,
    kind: Option<Kind>,
    row_bytes: usize,
}

impl<'a> QMatrix<'a> {
    /// None if the type can't be run yet or the sizes don't add up.
    pub fn new(ty: GgmlType, rows: usize, cols: usize, data: &'a [u8]) -> Option<Self> {
        let f = quant::block_fn(ty)?;
        let row_bytes = ty.bytes_for(cols as u64)? as usize;
        (data.len() == row_bytes * rows).then_some(QMatrix { ty, rows, cols, data, f, kind: Kind::of(ty), row_bytes })
    }

    pub fn row(&self, r: usize) -> &'a [u8] {
        &self.data[r * self.row_bytes..(r + 1) * self.row_bytes]
    }

    /// Exact f32 dot product (dequantise, then multiply).
    pub fn row_dot(&self, r: usize, x: &[f32]) -> f32 {
        quant::row_dot(self.ty, self.f, self.row(r), x)
    }

    /// Fast dot product with a prepared activation (8-bit kernels where the type has one).
    #[inline]
    pub fn row_dot_act(&self, r: usize, a: &Act) -> f32 {
        match self.kind {
            Some(k) if k.usable(a) => qdot::row_dot(k, self.row(r), a),
            _ => self.row_dot(r, &a.f),
        }
    }

    /// out[n] = row r . acts[n] (at most qdot::MAX_N activations).
    #[inline]
    pub fn row_dots(&self, r: usize, acts: &[&Act], out: &mut [f32]) {
        match self.kind {
            Some(k) if k.usable(acts[0]) => qdot::rows_dot(k, self.row(r), acts, out),
            _ => {
                for (o, a) in out.iter_mut().zip(acts) {
                    *o = self.row_dot(r, &a.f);
                }
            }
        }
    }

    /// Row `r` as floats (embedding lookup).
    pub fn row_f32(&self, r: usize, out: &mut [f32]) {
        quant::dequantize(self.ty, self.row(r), out);
    }
}

/// out = W x on the shared thread pool.
pub fn matvec(w: &QMatrix, x: &Act, out: &mut [f32]) {
    matmul(w, std::slice::from_ref(x), out);
}

/// out[b * rows + r] = W x_b for every activation x_b: each weight row is read once for all of them
/// (prompt processing reads the weights once per batch instead of once per token).
pub fn matmul(w: &QMatrix, xs: &[Act], out: &mut [f32]) {
    let refs: Vec<&Act> = xs.iter().collect();
    matmul_refs(w, &refs, out);
}

/// `matmul` for a list of references (a subset of a batch, e.g. the tokens routed to one expert).
pub fn matmul_refs(w: &QMatrix, refs: &[&Act], out: &mut [f32]) {
    let (rows, nb) = (w.rows, refs.len());
    assert_eq!(out.len(), rows * nb);
    for x in refs {
        assert_eq!(x.f.len(), w.cols);
    }
    let pool = pool::global();
    let tasks = (pool.threads() * 4).min(rows).max(1);
    let per = rows.div_ceil(tasks);
    let o = SharedMut::new(out);
    let per_pass = crate::tune::acts_per_pass();
    // rows of a tile: about 64 KB of weights, so the tile stays in L2 while every group of activations (a few KB,
    // in L1) passes over it. Row by row instead, a long prompt streamed all its activations from L2 for every row
    // (Qwen3-0.6B, 128 tokens: 128 KB per row).
    let tile = if nb > per_pass { ((64usize << 10) / w.row_bytes.max(1)).clamp(1, 256) } else { usize::MAX };
    pool.run(rows.div_ceil(per), &|t| {
        let (r0, r1) = (t * per, ((t + 1) * per).min(rows));
        let mut tmp = [0f32; qdot::MAX_N];
        let mut ra = r0;
        while ra < r1 {
            let rb = ra.saturating_add(tile).min(r1);
            for (c, group) in refs.chunks(per_pass).enumerate() {
                for r in ra..rb {
                    w.row_dots(r, group, &mut tmp[..group.len()]);
                    for (k, v) in tmp[..group.len()].iter().enumerate() {
                        // SAFETY: task t writes only rows r0..r1 of each output
                        unsafe { *o.slice((c * per_pass + k) * rows + r, 1).get_unchecked_mut(0) = *v };
                    }
                }
            }
            ra = rb;
        }
    });
}

/// RMS norm: out = x / sqrt(mean(x^2) + eps) * w.
pub fn rms_norm(x: &[f32], w: &[f32], eps: f32, out: &mut [f32]) {
    let ss: f32 = x.iter().map(|v| v * v).sum::<f32>() / x.len() as f32;
    let scale = 1.0 / (ss + eps).sqrt();
    for ((o, v), g) in out.iter_mut().zip(x).zip(w) {
        *o = v * scale * g;
    }
}

/// In-place RMS norm.
pub fn rms_norm_inplace(x: &mut [f32], w: &[f32], eps: f32) {
    let ss: f32 = x.iter().map(|v| v * v).sum::<f32>() / x.len() as f32;
    let scale = 1.0 / (ss + eps).sqrt();
    for (v, g) in x.iter_mut().zip(w) {
        *v = *v * scale * g;
    }
}

pub fn softmax(x: &mut [f32]) {
    let max = x.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let mut sum = 0.0;
    for v in x.iter_mut() {
        *v = (*v - max).exp();
        sum += *v;
    }
    for v in x.iter_mut() {
        *v /= sum;
    }
}

#[inline]
pub fn silu(x: f32) -> f32 {
    x / (1.0 + (-x).exp())
}

/// GELU, tanh approximation (Gemma).
#[inline]
pub fn gelu(x: f32) -> f32 {
    const SQRT_2_OVER_PI: f32 = 0.797_884_6;
    0.5 * x * (1.0 + (SQRT_2_OVER_PI * x * (1.0 + 0.044_715 * x * x)).tanh())
}

/// cos/sin of every rotary pair's angle at `pos` (computed once per position, used by every head and layer).
/// `pos` may be scaled (linear RoPE scaling).
pub fn rope_table(pos: f32, n_dims: usize, base: f32, freq_factors: Option<&[f32]>, out: &mut Vec<(f32, f32)>) {
    out.clear();
    for i in 0..n_dims / 2 {
        let mut theta = pos * base.powf(-((2 * i) as f32) / n_dims as f32);
        if let Some(ff) = freq_factors {
            theta /= ff[i];
        }
        let (s, c) = theta.sin_cos();
        out.push((c, s));
    }
}

/// Rotary position embedding for one head with a table from `rope_table`.
#[inline]
pub fn rope_with(x: &mut [f32], table: &[(f32, f32)], neox: bool) {
    let half = table.len();
    for (i, &(cos, sin)) in table.iter().enumerate() {
        let (a, b) = if neox { (i, i + half) } else { (2 * i, 2 * i + 1) };
        let (x0, x1) = (x[a], x[b]);
        x[a] = x0 * cos - x1 * sin;
        x[b] = x0 * sin + x1 * cos;
    }
}

/// Rotary position embedding for one head, in place.
/// `neox`: pairs are (i, i + n_dims/2) (Qwen, GPT-NeoX); otherwise neighbours (2i, 2i+1) (Llama in GGUF).
/// `freq_factors` (Llama 3.1 rope_freqs): divides each pair's angle.
pub fn rope(x: &mut [f32], pos: usize, n_dims: usize, base: f32, neox: bool, freq_factors: Option<&[f32]>) {
    let half = n_dims / 2;
    for i in 0..half {
        let mut theta = pos as f32 * base.powf(-((2 * i) as f32) / n_dims as f32);
        if let Some(ff) = freq_factors {
            theta /= ff[i];
        }
        let (sin, cos) = theta.sin_cos();
        let (a, b) = if neox { (i, i + half) } else { (2 * i, 2 * i + 1) };
        let (x0, x1) = (x[a], x[b]);
        x[a] = x0 * cos - x1 * sin;
        x[b] = x0 * sin + x1 * cos;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn norm_softmax_rope() {
        let x = [1.0, -1.0, 1.0, -1.0];
        let mut out = [0.0; 4];
        rms_norm(&x, &[2.0; 4], 0.0, &mut out);
        assert_eq!(out, [2.0, -2.0, 2.0, -2.0]);
        let mut s = [1.0, 1.0, 1.0, 1.0];
        softmax(&mut s);
        assert!(s.iter().all(|v| (*v - 0.25).abs() < 1e-7));
        // position 0 doesn't rotate
        let mut h = [1.0, 2.0, 3.0, 4.0];
        rope(&mut h, 0, 4, 10000.0, false, None);
        assert_eq!(h, [1.0, 2.0, 3.0, 4.0]);
        // pair 0 at position 1 turns by 1 radian; the length stays
        let mut h = [1.0, 0.0, 0.0, 0.0];
        rope(&mut h, 1, 4, 10000.0, false, None);
        assert!((h[0] - 1f32.cos()).abs() < 1e-6 && (h[1] - 1f32.sin()).abs() < 1e-6);
        let mut h = [1.0, 0.0, 0.0, 0.0];
        rope(&mut h, 1, 4, 10000.0, true, None);
        assert!((h[0] - 1f32.cos()).abs() < 1e-6 && (h[2] - 1f32.sin()).abs() < 1e-6);
    }

    #[test]
    fn matvec_agrees_with_plain_dot() {
        let rows = 300;
        let cols = 64;
        let data: Vec<u8> = (0..rows * cols).flat_map(|i| ((i % 7) as f32 - 3.0).to_le_bytes()).collect();
        let w = QMatrix::new(GgmlType::F32, rows, cols, &data).unwrap();
        let x: Vec<f32> = (0..cols).map(|i| i as f32 * 0.5).collect();
        let mut a = vec![0.0; rows];
        matvec(&w, &Act::new(&x), &mut a);
        for (r, v) in a.iter().enumerate() {
            assert_eq!(*v, w.row_dot(r, &x), "row {r}");
        }
        let mut two = vec![0.0; 2 * rows];
        matmul(&w, &[Act::new(&x), Act::new(&x)], &mut two);
        assert_eq!(&two[..rows], &a[..]);
        assert_eq!(&two[rows..], &a[..]);
    }

}
