//! Hand-written AVX2 kernels for the most used formats: Q4_0, Q8_0, Q4_K, Q5_K, Q6_K (Q4_K_M / Q5_K_M / Q8_0
//! models are almost entirely these). Each takes one weight row and up to 4 activations, so the weights are
//! unpacked once and used for every activation (prompt processing). Same arithmetic as the portable kernels:
//! integer dot products per block, scaled to f32 per block.
#![cfg(target_arch = "x86_64")]

use crate::qdot::{Act, Kind};
use std::arch::x86_64::*;

pub const MAX_N: usize = 4;

#[target_feature(enable = "avx2,fma,f16c")]
#[inline]
unsafe fn f16(b: &[u8], o: usize) -> f32 {
    _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(u16::from_le_bytes([b[o], b[o + 1]]) as i32)))
}

#[target_feature(enable = "avx2,fma,f16c")]
#[inline]
unsafe fn hsum(x: __m256) -> f32 {
    let r = _mm_add_ps(_mm256_castps256_ps128(x), _mm256_extractf128_ps(x, 1));
    let r = _mm_add_ps(r, _mm_movehl_ps(r, r));
    let r = _mm_add_ss(r, _mm_movehdup_ps(r));
    _mm_cvtss_f32(r)
}

/// Signed i8 x signed i8, 32 pairs -> 8 x i32 lanes as f32.
#[target_feature(enable = "avx2,fma,f16c")]
#[inline]
unsafe fn mul_i8(x: __m256i, y: __m256i) -> __m256 {
    let ax = _mm256_sign_epi8(x, x);
    let sy = _mm256_sign_epi8(y, x);
    let p = _mm256_maddubs_epi16(ax, sy);
    _mm256_cvtepi32_ps(_mm256_madd_epi16(p, _mm256_set1_epi16(1)))
}

#[target_feature(enable = "avx2,fma,f16c")]
#[inline]
unsafe fn load(p: &[i8]) -> __m256i {
    debug_assert!(p.len() >= 32);
    _mm256_loadu_si256(p.as_ptr() as *const __m256i)
}

#[target_feature(enable = "avx2,fma,f16c")]
#[inline]
unsafe fn loadb(p: &[u8]) -> __m256i {
    debug_assert!(p.len() >= 32);
    _mm256_loadu_si256(p.as_ptr() as *const __m256i)
}

/// Whether this module has a kernel for `kind`.
pub fn has(kind: Kind) -> bool {
    matches!(kind, Kind::Q4_0 | Kind::Q8_0 | Kind::Q4K | Kind::Q5K | Kind::Q6K)
}

/// out[n] = row . acts[n] for n < acts.len() <= MAX_N.
#[target_feature(enable = "avx2,fma,f16c")]
pub unsafe fn rows_dot(kind: Kind, row: &[u8], acts: &[&Act], out: &mut [f32]) {
    // the number of activations is a compile-time constant in each kernel, so their sums stay in registers
    macro_rules! go {
        ($f:ident) => {
            match acts.len() {
                1 => $f::<1>(row, acts, out),
                2 => $f::<2>(row, acts, out),
                3 => $f::<3>(row, acts, out),
                _ => $f::<4>(row, acts, out),
            }
        };
    }
    match kind {
        Kind::Q8_0 => go!(q8_0),
        Kind::Q4_0 => go!(q4_0),
        Kind::Q4K => go!(q4_k),
        Kind::Q5K => go!(q5_k),
        Kind::Q6K => go!(q6_k),
        _ => unreachable!(),
    }
}

#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn q8_0<const N: usize>(row: &[u8], acts: &[&Act], out: &mut [f32]) {
    let n = N;
    let mut acc = [_mm256_setzero_ps(); N];
    for (i, b) in row.chunks_exact(34).enumerate() {
        let d = f16(b, 0);
        let qx = loadb(&b[2..34]);
        for k in 0..n {
            let y = acts[k].q32.get_unchecked(i);
            acc[k] = _mm256_fmadd_ps(_mm256_set1_ps(d * y.d), mul_i8(qx, load(&y.qs)), acc[k]);
        }
    }
    for k in 0..n {
        out[k] = hsum(acc[k]);
    }
}

#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn q4_0<const N: usize>(row: &[u8], acts: &[&Act], out: &mut [f32]) {
    let n = N;
    let mut acc = [_mm256_setzero_ps(); N];
    let low = _mm256_set1_epi8(0x0f);
    let eight = _mm256_set1_epi8(8);
    for (i, b) in row.chunks_exact(18).enumerate() {
        let d = f16(b, 0);
        let t = _mm_loadu_si128(b[2..18].as_ptr() as *const __m128i);
        let both = _mm256_insertf128_si256(_mm256_castsi128_si256(t), _mm_srli_epi16(t, 4), 1);
        let qx = _mm256_sub_epi8(_mm256_and_si256(both, low), eight);
        for k in 0..n {
            let y = acts[k].q32.get_unchecked(i);
            acc[k] = _mm256_fmadd_ps(_mm256_set1_ps(d * y.d), mul_i8(qx, load(&y.qs)), acc[k]);
        }
    }
    for k in 0..n {
        out[k] = hsum(acc[k]);
    }
}

#[inline]
fn scale_min_k4(j: usize, q: &[u8]) -> (i16, i16) {
    if j < 4 {
        ((q[j] & 63) as i16, (q[j + 4] & 63) as i16)
    } else {
        (((q[j + 4] & 0x0f) | ((q[j - 4] >> 6) << 4)) as i16, ((q[j + 4] >> 4) | ((q[j] >> 6) << 4)) as i16)
    }
}

#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn q4_k<const N: usize>(row: &[u8], acts: &[&Act], out: &mut [f32]) {
    let n = N;
    let mut acc = [_mm256_setzero_ps(); N];
    let mut accm = [0f32; N];
    let low = _mm256_set1_epi8(0x0f);
    for (i, b) in row.chunks_exact(144).enumerate() {
        let (d, dmin) = (f16(b, 0), f16(b, 2));
        let scales = &b[4..16];
        let mut sc = [(0i16, 0i16); 8];
        for (j, s) in sc.iter_mut().enumerate() {
            *s = scale_min_k4(j, scales);
        }
        let mut sumi = [_mm256_setzero_si256(); N];
        for j in 0..4 {
            let q = loadb(&b[16 + 32 * j..16 + 32 * j + 32]);
            let ql = _mm256_and_si256(q, low);
            let qh = _mm256_and_si256(_mm256_srli_epi16(q, 4), low);
            let (s1, s2) = (_mm256_set1_epi16(sc[2 * j].0), _mm256_set1_epi16(sc[2 * j + 1].0));
            for k in 0..n {
                let y = &acts[k].q256.get_unchecked(i).qs;
                let pl = _mm256_madd_epi16(_mm256_maddubs_epi16(ql, load(&y[64 * j..])), s1);
                let ph = _mm256_madd_epi16(_mm256_maddubs_epi16(qh, load(&y[64 * j + 32..])), s2);
                sumi[k] = _mm256_add_epi32(sumi[k], _mm256_add_epi32(pl, ph));
            }
        }
        for k in 0..n {
            let yb = acts[k].q256.get_unchecked(i);
            let mut summ = 0i32;
            for j in 0..8 {
                summ += sc[j].1 as i32 * (yb.bsums[2 * j] as i32 + yb.bsums[2 * j + 1] as i32);
            }
            acc[k] = _mm256_fmadd_ps(_mm256_set1_ps(d * yb.d), _mm256_cvtepi32_ps(sumi[k]), acc[k]);
            accm[k] -= dmin * yb.d * summ as f32;
        }
    }
    for k in 0..n {
        out[k] = hsum(acc[k]) + accm[k];
    }
}

#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn q5_k<const N: usize>(row: &[u8], acts: &[&Act], out: &mut [f32]) {
    let n = N;
    let mut acc = [_mm256_setzero_ps(); N];
    let mut accm = [0f32; N];
    let low = _mm256_set1_epi8(0x0f);
    let one = _mm256_set1_epi8(1);
    for (i, b) in row.chunks_exact(176).enumerate() {
        let (d, dmin) = (f16(b, 0), f16(b, 2));
        let scales = &b[4..16];
        let hbits = loadb(&b[16..48]);
        let mut sc = [(0i16, 0i16); 8];
        for (j, s) in sc.iter_mut().enumerate() {
            *s = scale_min_k4(j, scales);
        }
        let mut sumi = [_mm256_setzero_si256(); N];
        for j in 0..4 {
            let q = loadb(&b[48 + 32 * j..48 + 32 * j + 32]);
            let sh_lo = _mm_cvtsi32_si128(2 * j as i32);
            let sh_hi = _mm_cvtsi32_si128(2 * j as i32 + 1);
            let hl = _mm256_slli_epi16(_mm256_and_si256(_mm256_srl_epi16(hbits, sh_lo), one), 4);
            let hh = _mm256_slli_epi16(_mm256_and_si256(_mm256_srl_epi16(hbits, sh_hi), one), 4);
            let ql = _mm256_or_si256(_mm256_and_si256(q, low), hl);
            let qh = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(q, 4), low), hh);
            let (s1, s2) = (_mm256_set1_epi16(sc[2 * j].0), _mm256_set1_epi16(sc[2 * j + 1].0));
            for k in 0..n {
                let y = &acts[k].q256.get_unchecked(i).qs;
                let pl = _mm256_madd_epi16(_mm256_maddubs_epi16(ql, load(&y[64 * j..])), s1);
                let ph = _mm256_madd_epi16(_mm256_maddubs_epi16(qh, load(&y[64 * j + 32..])), s2);
                sumi[k] = _mm256_add_epi32(sumi[k], _mm256_add_epi32(pl, ph));
            }
        }
        for k in 0..n {
            let yb = acts[k].q256.get_unchecked(i);
            let mut summ = 0i32;
            for j in 0..8 {
                summ += sc[j].1 as i32 * (yb.bsums[2 * j] as i32 + yb.bsums[2 * j + 1] as i32);
            }
            acc[k] = _mm256_fmadd_ps(_mm256_set1_ps(d * yb.d), _mm256_cvtepi32_ps(sumi[k]), acc[k]);
            accm[k] -= dmin * yb.d * summ as f32;
        }
    }
    for k in 0..n {
        out[k] = hsum(acc[k]) + accm[k];
    }
}

#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn q6_k<const N: usize>(row: &[u8], acts: &[&Act], out: &mut [f32]) {
    let n = N;
    let mut acc = [_mm256_setzero_ps(); N];
    let mut accm = [0f32; N];
    let low = _mm256_set1_epi8(0x0f);
    let m03 = _mm256_set1_epi8(0x03);
    let m0c = _mm256_set1_epi8(0x0c);
    let m30 = _mm256_set1_epi8(0x30);
    let mc0 = _mm256_set1_epi8(0xc0u8 as i8);
    for (i, b) in row.chunks_exact(210).enumerate() {
        let d = f16(b, 208);
        let sc: [i8; 16] = std::array::from_fn(|k| b[192 + k] as i8);
        let mut sumi = [_mm256_setzero_si256(); N];
        for h in 0..2 {
            let q1 = loadb(&b[64 * h..64 * h + 32]);
            let q2 = loadb(&b[64 * h + 32..64 * h + 64]);
            let qh = loadb(&b[128 + 32 * h..128 + 32 * h + 32]);
            let u = [
                _mm256_or_si256(_mm256_and_si256(q1, low), _mm256_slli_epi16(_mm256_and_si256(qh, m03), 4)),
                _mm256_or_si256(_mm256_and_si256(q2, low), _mm256_slli_epi16(_mm256_and_si256(qh, m0c), 2)),
                _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(q1, 4), low), _mm256_and_si256(qh, m30)),
                _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(q2, 4), low), _mm256_srli_epi16(_mm256_and_si256(qh, mc0), 2)),
            ];
            for (g, ug) in u.iter().enumerate() {
                let s = 8 * h + 2 * g;
                let scl = _mm256_set_m128i(_mm_set1_epi16(sc[s + 1] as i16), _mm_set1_epi16(sc[s] as i16));
                for k in 0..n {
                    let y = &acts[k].q256.get_unchecked(i).qs;
                    let p = _mm256_madd_epi16(_mm256_maddubs_epi16(*ug, load(&y[128 * h + 32 * g..])), scl);
                    sumi[k] = _mm256_add_epi32(sumi[k], p);
                }
            }
        }
        for k in 0..n {
            let yb = acts[k].q256.get_unchecked(i);
            // the values were stored +32: take 32 * sum(scale * y) back off
            let mut corr = 0i32;
            for s in 0..16 {
                corr += sc[s] as i32 * yb.bsums[s] as i32;
            }
            acc[k] = _mm256_fmadd_ps(_mm256_set1_ps(d * yb.d), _mm256_cvtepi32_ps(sumi[k]), acc[k]);
            accm[k] -= d * yb.d * 32.0 * corr as f32;
        }
    }
    for k in 0..n {
        out[k] = hsum(acc[k]) + accm[k];
    }
}
