//! The few math operations a transformer forward pass needs, on f32, CPU.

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
    row_bytes: usize,
}

impl<'a> QMatrix<'a> {
    /// None if the type can't be run yet or the sizes don't add up.
    pub fn new(ty: GgmlType, rows: usize, cols: usize, data: &'a [u8]) -> Option<Self> {
        let f = quant::block_fn(ty)?;
        let row_bytes = ty.bytes_for(cols as u64)? as usize;
        (data.len() == row_bytes * rows).then_some(QMatrix { ty, rows, cols, data, f, row_bytes })
    }

    pub fn row(&self, r: usize) -> &'a [u8] {
        &self.data[r * self.row_bytes..(r + 1) * self.row_bytes]
    }

    pub fn row_dot(&self, r: usize, x: &[f32]) -> f32 {
        quant::row_dot(self.ty, self.f, self.row(r), x)
    }

    /// Row `r` as floats (embedding lookup).
    pub fn row_f32(&self, r: usize, out: &mut [f32]) {
        quant::dequantize(self.ty, self.row(r), out);
    }
}

/// out = W x, rows split over `threads` threads.
pub fn matvec(w: &QMatrix, x: &[f32], out: &mut [f32], threads: usize) {
    assert_eq!(x.len(), w.cols);
    assert_eq!(out.len(), w.rows);
    if threads <= 1 || w.rows < 256 {
        for (r, y) in out.iter_mut().enumerate() {
            *y = w.row_dot(r, x);
        }
        return;
    }
    let chunk = w.rows.div_ceil(threads);
    std::thread::scope(|s| {
        for (ci, part) in out.chunks_mut(chunk).enumerate() {
            s.spawn(move || {
                for (k, y) in part.iter_mut().enumerate() {
                    *y = w.row_dot(ci * chunk + k, x);
                }
            });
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
    fn matvec_threads_agree() {
        let rows = 300;
        let cols = 64;
        let data: Vec<u8> = (0..rows * cols).flat_map(|i| ((i % 7) as f32 - 3.0).to_le_bytes()).collect();
        let w = QMatrix::new(GgmlType::F32, rows, cols, &data).unwrap();
        let x: Vec<f32> = (0..cols).map(|i| i as f32 * 0.5).collect();
        let (mut a, mut b) = (vec![0.0; rows], vec![0.0; rows]);
        matvec(&w, &x, &mut a, 1);
        matvec(&w, &x, &mut b, 4);
        assert_eq!(a, b);
    }
}
