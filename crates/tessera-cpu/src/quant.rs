//! Dequantisation of ggml block formats to f32, written from the format definitions (block layouts in
//! ggml-common.h). Checked in CI against the `gguf` Python package's own dequantisers (tools/quant_vectors.py).
//!
//! Step 1 covers the formats almost every GGUF uses: F32, F16, BF16, Q4_0, Q4_1, Q5_0, Q5_1, Q8_0, Q8_1,
//! Q2_K..Q6_K, IQ4_NL, IQ4_XS. The grid-based I-quants (IQ1/IQ2/IQ3), ternary and FP4/FP8 types come next.

use crate::half::{bf16_to_f32, f16_at, f16_to_f32};
use crate::iquant;
use tessera_gguf::GgmlType;

/// Turns one block of `ty` into `block_size` floats.
pub type BlockFn = fn(&[u8], &mut [f32]);

/// The block decoder for `ty`, or None if this version can't run that type yet.
pub fn block_fn(ty: GgmlType) -> Option<BlockFn> {
    use GgmlType as T;
    Some(match ty {
        T::F32 => f32_block,
        T::F16 => f16_block,
        T::Bf16 => bf16_block,
        T::Q4_0 => q4_0,
        T::Q4_1 => q4_1,
        T::Q5_0 => q5_0,
        T::Q5_1 => q5_1,
        T::Q8_0 => q8_0,
        T::Q8_1 => q8_1,
        T::Q2K => q2_k,
        T::Q3K => q3_k,
        T::Q4K => q4_k,
        T::Q5K => q5_k,
        T::Q6K => q6_k,
        T::Iq4Nl => iq4_nl,
        T::Iq4Xs => iq4_xs,
        T::Iq2Xxs => iquant::iq2_xxs,
        T::Iq2Xs => iquant::iq2_xs,
        T::Iq2S => iquant::iq2_s,
        T::Iq3Xxs => iquant::iq3_xxs,
        T::Iq3S => iquant::iq3_s,
        T::Iq1S => iquant::iq1_s,
        T::Iq1M => iquant::iq1_m,
        T::Tq1_0 => iquant::tq1_0,
        T::Tq2_0 => iquant::tq2_0,
        T::Q1_0 => iquant::q1_0,
        T::Q2_0 => iquant::q2_0,
        T::Mxfp4 => iquant::mxfp4,
        T::Nvfp4 => iquant::nvfp4,
        T::F8E4m3 => iquant::f8_e4m3,
        // Q8_K and plain integer tensors don't hold model weights
        _ => return None,
    })
}

pub fn supported(ty: GgmlType) -> bool {
    block_fn(ty).is_some()
}

/// Dequantise `src` (a whole number of blocks of `ty`) into `dst`.
pub fn dequantize(ty: GgmlType, src: &[u8], dst: &mut [f32]) {
    let f = block_fn(ty).unwrap_or_else(|| panic!("{ty} can't be run yet"));
    let (bs, ts) = (ty.block_size() as usize, ty.type_size() as usize);
    assert_eq!(src.len() / ts * bs, dst.len(), "{ty}: {} bytes don't make {} values", src.len(), dst.len());
    for (b, out) in src.chunks_exact(ts).zip(dst.chunks_exact_mut(bs)) {
        f(b, out);
    }
}

/// Dot product of one quantised row with `x` (row length = x.len()).
pub fn row_dot(ty: GgmlType, f: BlockFn, row: &[u8], x: &[f32]) -> f32 {
    if ty == GgmlType::F32 {
        let mut s = 0.0f32;
        for (c, v) in row.chunks_exact(4).zip(x) {
            s += f32::from_le_bytes([c[0], c[1], c[2], c[3]]) * v;
        }
        return s;
    }
    let (bs, ts) = (ty.block_size() as usize, ty.type_size() as usize);
    let mut buf = [0f32; 256];
    let mut sum = 0.0f32;
    for (b, xs) in row.chunks_exact(ts).zip(x.chunks_exact(bs)) {
        let out = &mut buf[..bs];
        f(b, out);
        sum += dot(out, xs);
    }
    sum
}

/// Plain f32 dot product (8 lanes, so the compiler can vectorise it).
#[inline]
pub fn dot(a: &[f32], b: &[f32]) -> f32 {
    let mut acc = [0f32; 8];
    let (ca, cb) = (a.chunks_exact(8), b.chunks_exact(8));
    let (ra, rb) = (ca.remainder(), cb.remainder());
    for (x, y) in ca.zip(cb) {
        for i in 0..8 {
            acc[i] += x[i] * y[i];
        }
    }
    let mut s: f32 = acc.iter().sum();
    for (x, y) in ra.iter().zip(rb) {
        s += x * y;
    }
    s
}

fn f32_block(b: &[u8], y: &mut [f32]) {
    y[0] = f32::from_le_bytes([b[0], b[1], b[2], b[3]]);
}
fn f16_block(b: &[u8], y: &mut [f32]) {
    y[0] = f16_to_f32(u16::from_le_bytes([b[0], b[1]]));
}
fn bf16_block(b: &[u8], y: &mut [f32]) {
    y[0] = bf16_to_f32(u16::from_le_bytes([b[0], b[1]]));
}

// ---- 32-value blocks ----

fn q4_0(b: &[u8], y: &mut [f32]) {
    let d = f16_at(b, 0);
    let qs = &b[2..18];
    for j in 0..16 {
        y[j] = ((qs[j] & 0x0f) as i32 - 8) as f32 * d;
        y[j + 16] = ((qs[j] >> 4) as i32 - 8) as f32 * d;
    }
}

fn q4_1(b: &[u8], y: &mut [f32]) {
    let (d, m) = (f16_at(b, 0), f16_at(b, 2));
    let qs = &b[4..20];
    for j in 0..16 {
        y[j] = (qs[j] & 0x0f) as f32 * d + m;
        y[j + 16] = (qs[j] >> 4) as f32 * d + m;
    }
}

fn q5_0(b: &[u8], y: &mut [f32]) {
    let d = f16_at(b, 0);
    let qh = u32::from_le_bytes([b[2], b[3], b[4], b[5]]);
    let qs = &b[6..22];
    for j in 0..16 {
        let h0 = ((qh >> j) << 4) & 0x10;
        let h1 = (qh >> (j + 12)) & 0x10;
        y[j] = (((qs[j] & 0x0f) as u32 | h0) as i32 - 16) as f32 * d;
        y[j + 16] = (((qs[j] >> 4) as u32 | h1) as i32 - 16) as f32 * d;
    }
}

fn q5_1(b: &[u8], y: &mut [f32]) {
    let (d, m) = (f16_at(b, 0), f16_at(b, 2));
    let qh = u32::from_le_bytes([b[4], b[5], b[6], b[7]]);
    let qs = &b[8..24];
    for j in 0..16 {
        let h0 = ((qh >> j) << 4) & 0x10;
        let h1 = (qh >> (j + 12)) & 0x10;
        y[j] = ((qs[j] & 0x0f) as u32 | h0) as f32 * d + m;
        y[j + 16] = ((qs[j] >> 4) as u32 | h1) as f32 * d + m;
    }
}

fn q8_0(b: &[u8], y: &mut [f32]) {
    let d = f16_at(b, 0);
    for j in 0..32 {
        y[j] = (b[2 + j] as i8) as f32 * d;
    }
}

fn q8_1(b: &[u8], y: &mut [f32]) {
    // d, then s (sum, not needed to dequantise), then 32 signed bytes
    let d = f16_at(b, 0);
    for j in 0..32 {
        y[j] = (b[4 + j] as i8) as f32 * d;
    }
}

const KVALUES_IQ4NL: [i8; 16] = [-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113];

fn iq4_nl(b: &[u8], y: &mut [f32]) {
    let d = f16_at(b, 0);
    let qs = &b[2..18];
    for j in 0..16 {
        y[j] = d * KVALUES_IQ4NL[(qs[j] & 0x0f) as usize] as f32;
        y[j + 16] = d * KVALUES_IQ4NL[(qs[j] >> 4) as usize] as f32;
    }
}

// ---- 256-value super-blocks (k-quants) ----

/// 6-bit scale and min number `j` (0..8) packed in the 12 `scales` bytes of Q4_K / Q5_K.
#[inline]
fn scale_min_k4(j: usize, q: &[u8]) -> (u8, u8) {
    if j < 4 {
        (q[j] & 63, q[j + 4] & 63)
    } else {
        ((q[j + 4] & 0x0f) | ((q[j - 4] >> 6) << 4), (q[j + 4] >> 4) | ((q[j] >> 6) << 4))
    }
}

fn q2_k(b: &[u8], y: &mut [f32]) {
    let scales = &b[0..16];
    let qs = &b[16..80];
    let (d, min) = (f16_at(b, 80), f16_at(b, 82));
    let mut out = 0;
    let mut is = 0;
    for n in 0..2 {
        let q = &qs[n * 32..n * 32 + 32];
        let mut shift = 0;
        for _ in 0..4 {
            for half in 0..2 {
                let sc = scales[is];
                is += 1;
                let (dl, ml) = (d * (sc & 0x0f) as f32, min * (sc >> 4) as f32);
                for l in 0..16 {
                    y[out] = dl * ((q[l + 16 * half] >> shift) & 3) as f32 - ml;
                    out += 1;
                }
            }
            shift += 2;
        }
    }
}

fn q3_k(b: &[u8], y: &mut [f32]) {
    const KMASK1: u32 = 0x0303_0303;
    const KMASK2: u32 = 0x0f0f_0f0f;
    let hmask = &b[0..32];
    let qs = &b[32..96];
    let sb = &b[96..108];
    let d_all = f16_at(b, 108);
    let a = |i: usize| u32::from_le_bytes([sb[i * 4], sb[i * 4 + 1], sb[i * 4 + 2], sb[i * 4 + 3]]);
    let (a0, a1, tmp) = (a(0), a(1), a(2));
    let aux = [
        (a0 & KMASK2) | ((tmp & KMASK1) << 4),
        (a1 & KMASK2) | (((tmp >> 2) & KMASK1) << 4),
        ((a0 >> 4) & KMASK2) | (((tmp >> 4) & KMASK1) << 4),
        ((a1 >> 4) & KMASK2) | (((tmp >> 6) & KMASK1) << 4),
    ];
    let mut scales = [0i8; 16];
    for (i, w) in aux.iter().enumerate() {
        for (k, byte) in w.to_le_bytes().iter().enumerate() {
            scales[i * 4 + k] = *byte as i8;
        }
    }
    let mut out = 0;
    let mut is = 0;
    let mut m: u8 = 1;
    for n in 0..2 {
        let q = &qs[n * 32..n * 32 + 32];
        let mut shift = 0;
        for _ in 0..4 {
            for half in 0..2 {
                let dl = d_all * (scales[is] as i32 - 32) as f32;
                is += 1;
                for l in 0..16 {
                    let i = l + 16 * half;
                    let v = ((q[i] >> shift) & 3) as i32 - if hmask[i] & m != 0 { 0 } else { 4 };
                    y[out] = dl * v as f32;
                    out += 1;
                }
            }
            shift += 2;
            m <<= 1;
        }
    }
}

fn q4_k(b: &[u8], y: &mut [f32]) {
    let (d, min) = (f16_at(b, 0), f16_at(b, 2));
    let scales = &b[4..16];
    let qs = &b[16..144];
    for j in 0..4 {
        let q = &qs[j * 32..j * 32 + 32];
        let (s1, m1) = scale_min_k4(2 * j, scales);
        let (s2, m2) = scale_min_k4(2 * j + 1, scales);
        let (d1, m1, d2, m2) = (d * s1 as f32, min * m1 as f32, d * s2 as f32, min * m2 as f32);
        let o = j * 64;
        for l in 0..32 {
            y[o + l] = d1 * (q[l] & 0x0f) as f32 - m1;
            y[o + 32 + l] = d2 * (q[l] >> 4) as f32 - m2;
        }
    }
}

fn q5_k(b: &[u8], y: &mut [f32]) {
    let (d, min) = (f16_at(b, 0), f16_at(b, 2));
    let scales = &b[4..16];
    let qh = &b[16..48];
    let qs = &b[48..176];
    let (mut u1, mut u2) = (1u8, 2u8);
    for j in 0..4 {
        let ql = &qs[j * 32..j * 32 + 32];
        let (s1, m1) = scale_min_k4(2 * j, scales);
        let (s2, m2) = scale_min_k4(2 * j + 1, scales);
        let (d1, m1, d2, m2) = (d * s1 as f32, min * m1 as f32, d * s2 as f32, min * m2 as f32);
        let o = j * 64;
        for l in 0..32 {
            let h1 = if qh[l] & u1 != 0 { 16 } else { 0 };
            let h2 = if qh[l] & u2 != 0 { 16 } else { 0 };
            y[o + l] = d1 * ((ql[l] & 0x0f) + h1) as f32 - m1;
            y[o + 32 + l] = d2 * ((ql[l] >> 4) + h2) as f32 - m2;
        }
        u1 <<= 2;
        u2 <<= 2;
    }
}

fn q6_k(b: &[u8], y: &mut [f32]) {
    let ql_all = &b[0..128];
    let qh_all = &b[128..192];
    let sc_all = &b[192..208];
    let d = f16_at(b, 208);
    for n in 0..2 {
        let ql = &ql_all[n * 64..n * 64 + 64];
        let qh = &qh_all[n * 32..n * 32 + 32];
        let sc = &sc_all[n * 8..n * 8 + 8];
        let o = n * 128;
        for l in 0..32 {
            let is = l / 16;
            let q1 = ((ql[l] & 0x0f) | ((qh[l] & 3) << 4)) as i32 - 32;
            let q2 = ((ql[l + 32] & 0x0f) | (((qh[l] >> 2) & 3) << 4)) as i32 - 32;
            let q3 = ((ql[l] >> 4) | (((qh[l] >> 4) & 3) << 4)) as i32 - 32;
            let q4 = ((ql[l + 32] >> 4) | (((qh[l] >> 6) & 3) << 4)) as i32 - 32;
            y[o + l] = d * (sc[is] as i8) as f32 * q1 as f32;
            y[o + l + 32] = d * (sc[is + 2] as i8) as f32 * q2 as f32;
            y[o + l + 64] = d * (sc[is + 4] as i8) as f32 * q3 as f32;
            y[o + l + 96] = d * (sc[is + 6] as i8) as f32 * q4 as f32;
        }
    }
}

fn iq4_xs(b: &[u8], y: &mut [f32]) {
    let d = f16_at(b, 0);
    let scales_h = u16::from_le_bytes([b[2], b[3]]);
    let scales_l = &b[4..8];
    let qs_all = &b[8..136];
    for ib in 0..8 {
        let ls = ((scales_l[ib / 2] >> (4 * (ib % 2))) & 0x0f) as i32 | ((((scales_h >> (2 * ib)) & 3) as i32) << 4);
        let dl = d * (ls - 32) as f32;
        let qs = &qs_all[ib * 16..ib * 16 + 16];
        let o = ib * 32;
        for j in 0..16 {
            y[o + j] = dl * KVALUES_IQ4NL[(qs[j] & 0x0f) as usize] as f32;
            y[o + j + 16] = dl * KVALUES_IQ4NL[(qs[j] >> 4) as usize] as f32;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn q4_0_by_hand() {
        // d = 0.5 (f16 0x3800); byte 0x9F: low nibble 15 -> (15-8)*0.5 = 3.5, high nibble 9 -> 0.5
        let mut b = vec![0x00, 0x38];
        b.extend([0x9f; 16]);
        let mut y = [0f32; 32];
        dequantize(GgmlType::Q4_0, &b, &mut y);
        assert!(y[..16].iter().all(|v| *v == 3.5));
        assert!(y[16..].iter().all(|v| *v == 0.5));
    }

    #[test]
    fn q8_0_by_hand_and_dot() {
        let mut b = vec![0x00, 0x3c]; // d = 1
        b.extend((0..32).map(|i| (i as i8 - 16) as u8));
        let mut y = [0f32; 32];
        dequantize(GgmlType::Q8_0, &b, &mut y);
        assert_eq!(y[0], -16.0);
        assert_eq!(y[31], 15.0);
        let x = [1.0f32; 32];
        let f = block_fn(GgmlType::Q8_0).unwrap();
        assert_eq!(row_dot(GgmlType::Q8_0, f, &b, &x), -16.0);
    }

    /// Compares every supported type with reference values made by the `gguf` Python package
    /// (tools/quant_vectors.py). CI sets TESSERA_QUANT_VECTORS; locally the test is skipped without it.
    #[test]
    fn matches_gguf_py() {
        let Ok(dir) = std::env::var("TESSERA_QUANT_VECTORS") else {
            eprintln!("TESSERA_QUANT_VECTORS not set: skipped");
            return;
        };
        let mut checked = Vec::new();
        for ty in GgmlType::all().filter(|t| supported(*t) && t.block_size() > 1 && *t != GgmlType::Q8_1) {
            let path = std::path::Path::new(&dir).join(format!("{}.bin", ty.name()));
            let Ok(raw) = std::fs::read(&path) else {
                eprintln!("{ty}: no reference vectors (the gguf package can't make them)");
                continue;
            };
            let (bs, ts) = (ty.block_size() as usize, ty.type_size() as usize);
            let nb = raw.len() / (ts + 4 * bs);
            assert!(nb > 0 && raw.len() == nb * (ts + 4 * bs), "{ty}: odd vector file size");
            let (q, want) = raw.split_at(nb * ts);
            let want: Vec<f32> = want.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();
            let mut got = vec![0f32; nb * bs];
            dequantize(ty, q, &mut got);
            for (i, (g, w)) in got.iter().zip(&want).enumerate() {
                let ok = (g.is_nan() && w.is_nan()) || g == w || (g - w).abs() <= 1e-6 * w.abs().max(1.0);
                assert!(ok, "{ty}: value {i} is {g}, gguf-py says {w}");
            }
            checked.push(ty);
        }
        eprintln!("checked against gguf-py: {}", checked.iter().map(|t| t.name()).collect::<Vec<_>>().join(" "));
        for core in [GgmlType::Q4_0, GgmlType::Q8_0, GgmlType::Q4K, GgmlType::Q6K, GgmlType::Iq4Xs, GgmlType::Iq2Xxs, GgmlType::Iq3S, GgmlType::Iq1S] {
            assert!(checked.contains(&core), "{core} was not checked");
        }
    }
}
