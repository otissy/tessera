//! Hand-written AVX2 kernels for the most used formats: Q4_0, Q8_0, Q4_K, Q5_K, Q6_K (Q4_K_M / Q5_K_M / Q8_0
//! models are almost entirely these) and IQ4_XS, IQ2_XXS, IQ2_XS, IQ3_XXS (the low-bit MoE quants). Each takes one weight row and up to 8 activations, so the weights are
//! unpacked once and used for every activation (prompt processing). Same arithmetic as the portable kernels:
//! integer dot products per block, scaled to f32 per block.
#![cfg(target_arch = "x86_64")]

use crate::grids::{IQ1S_GRID, IQ2S_GRID, IQ2XS_GRID, IQ2XXS_GRID, IQ3S_GRID, IQ3XXS_GRID};
use crate::iquant::IQ1S_DELTA;
use crate::qdot::{Act, Kind, KV4};
use std::arch::x86_64::*;

pub const MAX_N: usize = 8;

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
    matches!(kind, Kind::Q4_0 | Kind::Q8_0 | Kind::Q4K | Kind::Q5K | Kind::Q6K | Kind::Iq4Xs | Kind::Iq2Xxs | Kind::Iq2Xs | Kind::Iq3Xxs | Kind::Iq2S | Kind::Iq3S | Kind::Iq1S)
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
                4 => $f::<4>(row, acts, out),
                5 => $f::<5>(row, acts, out),
                6 => $f::<6>(row, acts, out),
                7 => $f::<7>(row, acts, out),
                _ => $f::<8>(row, acts, out),
            }
        };
    }
    match kind {
        Kind::Q8_0 => go!(q8_0),
        Kind::Q4_0 => go!(q4_0),
        Kind::Q4K => go!(q4_k),
        Kind::Q5K => go!(q5_k),
        Kind::Q6K => go!(q6_k),
        Kind::Iq4Xs => go!(iq4_xs),
        Kind::Iq2Xxs => go!(iq2_xxs),
        Kind::Iq2Xs => go!(iq2_xs),
        Kind::Iq3Xxs => go!(iq3_xxs),
        Kind::Iq2S => go!(iq2_s),
        Kind::Iq3S => go!(iq3_s),
        Kind::Iq1S => go!(iq1_s),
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

/// The 8 six-bit scales and 8 mins of a Q4_K / Q5_K superblock (12 bytes), as ggml unpacks them: bytes of the
/// first two words are the scales, bytes of the last two the mins.
#[inline]
fn k4_scales(q: &[u8]) -> [u32; 4] {
    const M1: u32 = 0x3f3f_3f3f;
    const M2: u32 = 0x0f0f_0f0f;
    const M3: u32 = 0x0303_0303;
    let w = |i: usize| u32::from_le_bytes([q[4 * i], q[4 * i + 1], q[4 * i + 2], q[4 * i + 3]]);
    let (u0, u1, u2) = (w(0), w(1), w(2));
    let u3 = ((u2 >> 4) & M2) | (((u1 >> 6) & M3) << 4);
    let mins_lo = u1 & M1;
    let sc_hi = (u2 & M2) | (((u0 >> 6) & M3) << 4);
    [u0 & M1, sc_hi, mins_lo, u3]
}

/// sum over the 8 sub-blocks of min[j] * (sum of the activation's 32 values in sub-block j), as 8 i32 lanes
#[target_feature(enable = "avx2,fma,f16c")]
#[inline]
unsafe fn k4_min_terms(u: &[u32; 4], bsums: &[i16; 16]) -> __m256i {
    let mins = _mm256_cvtepu8_epi32(_mm_set_epi32(0, 0, u[3] as i32, u[2] as i32));
    let pair = _mm256_madd_epi16(_mm256_loadu_si256(bsums.as_ptr() as *const __m256i), _mm256_set1_epi16(1));
    _mm256_mullo_epi32(pair, mins)
}

#[inline]
#[allow(dead_code)]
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
    let low = _mm256_set1_epi8(0x0f);
    for (i, b) in row.chunks_exact(144).enumerate() {
        let (d, dmin) = (f16(b, 0), f16(b, 2));
        let u = k4_scales(&b[4..16]);
        let sc = (u[0] as u64 | (u[1] as u64) << 32).to_le_bytes();
        let mut sumi = [_mm256_setzero_si256(); N];
        for j in 0..4 {
            let q = loadb(&b[16 + 32 * j..16 + 32 * j + 32]);
            let ql = _mm256_and_si256(q, low);
            let qh = _mm256_and_si256(_mm256_srli_epi16(q, 4), low);
            let (s1, s2) = (_mm256_set1_epi16(sc[2 * j] as i16), _mm256_set1_epi16(sc[2 * j + 1] as i16));
            for k in 0..n {
                let y = &acts[k].q256.get_unchecked(i).qs;
                let pl = _mm256_madd_epi16(_mm256_maddubs_epi16(ql, load(&y[64 * j..])), s1);
                let ph = _mm256_madd_epi16(_mm256_maddubs_epi16(qh, load(&y[64 * j + 32..])), s2);
                sumi[k] = _mm256_add_epi32(sumi[k], _mm256_add_epi32(pl, ph));
            }
        }
        for k in 0..n {
            let yb = acts[k].q256.get_unchecked(i);
            acc[k] = _mm256_fmadd_ps(_mm256_set1_ps(d * yb.d), _mm256_cvtepi32_ps(sumi[k]), acc[k]);
            acc[k] = _mm256_fnmadd_ps(_mm256_set1_ps(dmin * yb.d), _mm256_cvtepi32_ps(k4_min_terms(&u, &yb.bsums)), acc[k]);
        }
    }
    for k in 0..n {
        out[k] = hsum(acc[k]);
    }
}

#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn q5_k<const N: usize>(row: &[u8], acts: &[&Act], out: &mut [f32]) {
    let n = N;
    let mut acc = [_mm256_setzero_ps(); N];
    let low = _mm256_set1_epi8(0x0f);
    let one = _mm256_set1_epi8(1);
    for (i, b) in row.chunks_exact(176).enumerate() {
        let (d, dmin) = (f16(b, 0), f16(b, 2));
        let scales = &b[4..16];
        let hbits = loadb(&b[16..48]);
        let u = k4_scales(scales);
        let sc = (u[0] as u64 | (u[1] as u64) << 32).to_le_bytes();
        let mut sumi = [_mm256_setzero_si256(); N];
        for j in 0..4 {
            let q = loadb(&b[48 + 32 * j..48 + 32 * j + 32]);
            let sh_lo = _mm_cvtsi32_si128(2 * j as i32);
            let sh_hi = _mm_cvtsi32_si128(2 * j as i32 + 1);
            let hl = _mm256_slli_epi16(_mm256_and_si256(_mm256_srl_epi16(hbits, sh_lo), one), 4);
            let hh = _mm256_slli_epi16(_mm256_and_si256(_mm256_srl_epi16(hbits, sh_hi), one), 4);
            let ql = _mm256_or_si256(_mm256_and_si256(q, low), hl);
            let qh = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(q, 4), low), hh);
            let (s1, s2) = (_mm256_set1_epi16(sc[2 * j] as i16), _mm256_set1_epi16(sc[2 * j + 1] as i16));
            for k in 0..n {
                let y = &acts[k].q256.get_unchecked(i).qs;
                let pl = _mm256_madd_epi16(_mm256_maddubs_epi16(ql, load(&y[64 * j..])), s1);
                let ph = _mm256_madd_epi16(_mm256_maddubs_epi16(qh, load(&y[64 * j + 32..])), s2);
                sumi[k] = _mm256_add_epi32(sumi[k], _mm256_add_epi32(pl, ph));
            }
        }
        for k in 0..n {
            let yb = acts[k].q256.get_unchecked(i);
            acc[k] = _mm256_fmadd_ps(_mm256_set1_ps(d * yb.d), _mm256_cvtepi32_ps(sumi[k]), acc[k]);
            acc[k] = _mm256_fnmadd_ps(_mm256_set1_ps(dmin * yb.d), _mm256_cvtepi32_ps(k4_min_terms(&u, &yb.bsums)), acc[k]);
        }
    }
    for k in 0..n {
        out[k] = hsum(acc[k]);
    }
}

#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn q6_k<const N: usize>(row: &[u8], acts: &[&Act], out: &mut [f32]) {
    let n = N;
    let mut acc = [_mm256_setzero_ps(); N];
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
        let sc16 = _mm256_cvtepi8_epi16(_mm_loadu_si128(b[192..208].as_ptr() as *const __m128i));
        for k in 0..n {
            let yb = acts[k].q256.get_unchecked(i);
            // the values were stored +32: take 32 * sum(scale * y) back off
            let corr = _mm256_madd_epi16(sc16, _mm256_loadu_si256(yb.bsums.as_ptr() as *const __m256i));
            acc[k] = _mm256_fmadd_ps(_mm256_set1_ps(d * yb.d), _mm256_cvtepi32_ps(sumi[k]), acc[k]);
            acc[k] = _mm256_fnmadd_ps(_mm256_set1_ps(d * yb.d * 32.0), _mm256_cvtepi32_ps(corr), acc[k]);
        }
    }
    for k in 0..n {
        out[k] = hsum(acc[k]);
    }
}

/// IQ4_XS: 4-bit indices into a 16-value table (one byte shuffle), a 6-bit scale per 32 values.
#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn iq4_xs<const N: usize>(row: &[u8], acts: &[&Act], out: &mut [f32]) {
    let mut acc = [_mm256_setzero_ps(); N];
    let tbl = _mm256_broadcastsi128_si256(_mm_loadu_si128(KV4.as_ptr() as *const __m128i));
    let low = _mm256_set1_epi8(0x0f);
    for (i, b) in row.chunks_exact(136).enumerate() {
        let d = f16(b, 0);
        let sh = u16::from_le_bytes([b[2], b[3]]) as i32;
        let mut sumi = [_mm256_setzero_si256(); N];
        for ib in 0..8 {
            let ls = (((b[4 + ib / 2] >> (4 * (ib % 2))) & 0x0f) as i32 | ((sh >> (2 * ib)) & 3) << 4) - 32;
            let t = _mm_loadu_si128(b[8 + 16 * ib..].as_ptr() as *const __m128i);
            let qx = _mm256_shuffle_epi8(tbl, _mm256_and_si256(_mm256_set_m128i(_mm_srli_epi16(t, 4), t), low));
            let ax = _mm256_sign_epi8(qx, qx);
            let scl = _mm256_set1_epi16(ls as i16);
            for k in 0..N {
                let y = load(&acts[k].q256.get_unchecked(i).qs[32 * ib..]);
                let p = _mm256_madd_epi16(_mm256_maddubs_epi16(ax, _mm256_sign_epi8(y, qx)), scl);
                sumi[k] = _mm256_add_epi32(sumi[k], p);
            }
        }
        for k in 0..N {
            let yd = acts[k].q256.get_unchecked(i).d;
            acc[k] = _mm256_fmadd_ps(_mm256_set1_ps(d * yd), _mm256_cvtepi32_ps(sumi[k]), acc[k]);
        }
    }
    for k in 0..N {
        out[k] = hsum(acc[k]);
    }
}

// ---- grid I-quants (IQ2_XXS, IQ2_XS, IQ3_XXS): four grid entries gathered into one vector, the signs applied to
// the activation with sign_epi8, one maddubs per 32 values (ggml's AVX2 approach). Indices are read straight from
// the block (no per-byte bounds checks) and IQ2_XS picks its scales with one shuffle: these loops are bound by the
// instruction count, not by memory. ----

/// The 8 sign bytes (+1 / -1) for a 7-bit sign index: bit j negative, the 8th sign makes the count even.
const fn signs8() -> [u64; 128] {
    let mut t = [0u64; 128];
    let mut i = 0;
    while i < 128 {
        let s = i as u32 | ((i as u32).count_ones() & 1) << 7;
        let mut v = 0u64;
        let mut j = 0;
        while j < 8 {
            let b: u64 = if s & (1 << j) != 0 { 0xff } else { 0x01 };
            v |= b << (8 * j);
            j += 1;
        }
        t[i] = v;
        i += 1;
    }
    t
}
static SIGNS8: [u64; 128] = signs8();

/// IQ2_XS scale shuffles: for group ib, i16 lanes of the low half = scale byte 2*ib, of the high half = 2*ib+1
/// (bytes of `2*nibble+1`, low nibble first).
const fn scale_pick() -> [[u8; 32]; 8] {
    let mut t = [[0u8; 32]; 8];
    let mut ib = 0;
    while ib < 8 {
        let mut j = 0;
        while j < 16 {
            t[ib][j] = if j % 2 == 0 { 2 * ib as u8 } else { 0x80 };
            t[ib][16 + j] = if j % 2 == 0 { 2 * ib as u8 + 1 } else { 0x80 };
            j += 1;
        }
        ib += 1;
    }
    t
}
static SCALE_PICK: [[u8; 32]; 8] = scale_pick();

#[target_feature(enable = "avx2,fma,f16c")]
#[inline]
unsafe fn sgn(i: u32) -> i64 {
    *SIGNS8.get_unchecked((i & 127) as usize) as i64
}

#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn iq2_xxs<const N: usize>(row: &[u8], acts: &[&Act], out: &mut [f32]) {
    let mut acc = [_mm256_setzero_ps(); N];
    let grid = IQ2XXS_GRID.as_ptr();
    for (i, b) in row.chunks_exact(66).enumerate() {
        let p = b.as_ptr();
        let d = f16(b, 0);
        let ys: [*const i8; N] = std::array::from_fn(|k| acts[k].q256.get_unchecked(i).qs.as_ptr());
        let mut sumi = [_mm256_setzero_si256(); N];
        for ib in 0..8 {
            let o = p.add(2 + 8 * ib);
            let a1 = (o.add(4) as *const u32).read_unaligned();
            let g = |l: usize| *grid.add(*o.add(l) as usize) as i64;
            let gv = _mm256_set_epi64x(g(3), g(2), g(1), g(0));
            let sv = _mm256_set_epi64x(sgn(a1 >> 21), sgn(a1 >> 14), sgn(a1 >> 7), sgn(a1));
            let scl = _mm256_set1_epi16(2 * (a1 >> 28) as i16 + 1);
            for k in 0..N {
                let y = _mm256_loadu_si256(ys[k].add(32 * ib) as *const __m256i);
                let pr = _mm256_madd_epi16(_mm256_maddubs_epi16(gv, _mm256_sign_epi8(y, sv)), scl);
                sumi[k] = _mm256_add_epi32(sumi[k], pr);
            }
        }
        for k in 0..N {
            let yd = acts[k].q256.get_unchecked(i).d;
            acc[k] = _mm256_fmadd_ps(_mm256_set1_ps(d * yd * 0.125), _mm256_cvtepi32_ps(sumi[k]), acc[k]);
        }
    }
    for k in 0..N {
        out[k] = hsum(acc[k]);
    }
}

#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn iq2_xs<const N: usize>(row: &[u8], acts: &[&Act], out: &mut [f32]) {
    let mut acc = [_mm256_setzero_ps(); N];
    let grid = IQ2XS_GRID.as_ptr();
    let (m4, one) = (_mm_set1_epi8(0x0f), _mm_set1_epi8(1));
    for (i, b) in row.chunks_exact(74).enumerate() {
        let p = b.as_ptr();
        let d = f16(b, 0);
        // the block's 16 scales as bytes 2*s+1 (low nibble of byte ib first), in both halves
        let sc = _mm_loadl_epi64(p.add(66) as *const __m128i);
        let lohi = _mm_unpacklo_epi8(_mm_and_si128(sc, m4), _mm_and_si128(_mm_srli_epi16(sc, 4), m4));
        let sc16 = _mm256_broadcastsi128_si256(_mm_add_epi8(_mm_add_epi8(lohi, lohi), one));
        let qs = p.add(2) as *const u16;
        let ys: [*const i8; N] = std::array::from_fn(|k| acts[k].q256.get_unchecked(i).qs.as_ptr());
        let mut sumi = [_mm256_setzero_si256(); N];
        for ib in 0..8 {
            let q = |l: usize| qs.add(4 * ib + l).read_unaligned() as usize;
            let (q0, q1, q2, q3) = (q(0), q(1), q(2), q(3));
            let gv = _mm256_set_epi64x(*grid.add(q3 & 511) as i64, *grid.add(q2 & 511) as i64, *grid.add(q1 & 511) as i64, *grid.add(q0 & 511) as i64);
            let sv = _mm256_set_epi64x(sgn(q3 as u32 >> 9), sgn(q2 as u32 >> 9), sgn(q1 as u32 >> 9), sgn(q0 as u32 >> 9));
            let scl = _mm256_shuffle_epi8(sc16, _mm256_loadu_si256(SCALE_PICK.get_unchecked(ib).as_ptr() as *const __m256i));
            for k in 0..N {
                let y = _mm256_loadu_si256(ys[k].add(32 * ib) as *const __m256i);
                let pr = _mm256_madd_epi16(_mm256_maddubs_epi16(gv, _mm256_sign_epi8(y, sv)), scl);
                sumi[k] = _mm256_add_epi32(sumi[k], pr);
            }
        }
        for k in 0..N {
            let yd = acts[k].q256.get_unchecked(i).d;
            acc[k] = _mm256_fmadd_ps(_mm256_set1_ps(d * yd * 0.125), _mm256_cvtepi32_ps(sumi[k]), acc[k]);
        }
    }
    for k in 0..N {
        out[k] = hsum(acc[k]);
    }
}

#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn iq3_xxs<const N: usize>(row: &[u8], acts: &[&Act], out: &mut [f32]) {
    let mut acc = [_mm256_setzero_ps(); N];
    let grid = IQ3XXS_GRID.as_ptr();
    for (i, b) in row.chunks_exact(98).enumerate() {
        let p = b.as_ptr();
        let d = f16(b, 0);
        let ys: [*const i8; N] = std::array::from_fn(|k| acts[k].q256.get_unchecked(i).qs.as_ptr());
        let mut sumi = [_mm256_setzero_si256(); N];
        for ib in 0..8 {
            let q = p.add(2 + 8 * ib);
            let aux = (p.add(66 + 4 * ib) as *const u32).read_unaligned();
            let g = |j: usize| *grid.add(*q.add(j) as usize) as i32;
            let gv = _mm256_set_epi32(g(7), g(6), g(5), g(4), g(3), g(2), g(1), g(0));
            let sv = _mm256_set_epi64x(sgn(aux >> 21), sgn(aux >> 14), sgn(aux >> 7), sgn(aux));
            let scl = _mm256_set1_epi16(2 * (aux >> 28) as i16 + 1);
            for k in 0..N {
                let y = _mm256_loadu_si256(ys[k].add(32 * ib) as *const __m256i);
                let pr = _mm256_madd_epi16(_mm256_maddubs_epi16(gv, _mm256_sign_epi8(y, sv)), scl);
                sumi[k] = _mm256_add_epi32(sumi[k], pr);
            }
        }
        for k in 0..N {
            let yd = acts[k].q256.get_unchecked(i).d;
            acc[k] = _mm256_fmadd_ps(_mm256_set1_ps(d * yd * 0.25), _mm256_cvtepi32_ps(sumi[k]), acc[k]);
        }
    }
    for k in 0..N {
        out[k] = hsum(acc[k]);
    }
}

/// 32 sign bytes (+1 / -1) from 4 bytes of explicit sign bits (IQ2_S, IQ3_S: bit j of byte l = value 8l+j).
#[target_feature(enable = "avx2,fma,f16c")]
#[inline]
unsafe fn signs_from_bits(p: *const u8) -> __m256i {
    let s = _mm256_set1_epi32((p as *const i32).read_unaligned());
    let pick = _mm256_setr_epi8(0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 2, 2, 2, 2, 2, 2, 2, 2, 3, 3, 3, 3, 3, 3, 3, 3);
    let bits = _mm256_set1_epi64x(0x8040_2010_0804_0201u64 as i64);
    let neg = _mm256_cmpeq_epi8(_mm256_and_si256(_mm256_shuffle_epi8(s, pick), bits), bits);
    _mm256_or_si256(neg, _mm256_set1_epi8(1))
}

#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn iq2_s<const N: usize>(row: &[u8], acts: &[&Act], out: &mut [f32]) {
    let mut acc = [_mm256_setzero_ps(); N];
    let grid = IQ2S_GRID.as_ptr();
    let (m4, one) = (_mm_set1_epi8(0x0f), _mm_set1_epi8(1));
    for (i, b) in row.chunks_exact(82).enumerate() {
        let p = b.as_ptr();
        let d = f16(b, 0);
        // layout: d, qs[32] (low 8 index bits), signs[32], qh[8] (2 high bits per value), scales[8] (two nibbles)
        let sc = _mm_loadl_epi64(p.add(74) as *const __m128i);
        let lohi = _mm_unpacklo_epi8(_mm_and_si128(sc, m4), _mm_and_si128(_mm_srli_epi16(sc, 4), m4));
        let sc16 = _mm256_broadcastsi128_si256(_mm_add_epi8(_mm_add_epi8(lohi, lohi), one));
        let ys: [*const i8; N] = std::array::from_fn(|k| acts[k].q256.get_unchecked(i).qs.as_ptr());
        let mut sumi = [_mm256_setzero_si256(); N];
        for ib in 0..8 {
            let q = p.add(2 + 4 * ib);
            let h = *p.add(66 + ib) as usize;
            let g = |l: usize| *grid.add(*q.add(l) as usize | ((h << (8 - 2 * l)) & 0x300)) as i64;
            let gv = _mm256_set_epi64x(g(3), g(2), g(1), g(0));
            let sv = signs_from_bits(p.add(34 + 4 * ib));
            let scl = _mm256_shuffle_epi8(sc16, _mm256_loadu_si256(SCALE_PICK.get_unchecked(ib).as_ptr() as *const __m256i));
            for k in 0..N {
                let y = _mm256_loadu_si256(ys[k].add(32 * ib) as *const __m256i);
                let pr = _mm256_madd_epi16(_mm256_maddubs_epi16(gv, _mm256_sign_epi8(y, sv)), scl);
                sumi[k] = _mm256_add_epi32(sumi[k], pr);
            }
        }
        for k in 0..N {
            let yd = acts[k].q256.get_unchecked(i).d;
            acc[k] = _mm256_fmadd_ps(_mm256_set1_ps(d * yd * 0.125), _mm256_cvtepi32_ps(sumi[k]), acc[k]);
        }
    }
    for k in 0..N {
        out[k] = hsum(acc[k]);
    }
}

#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn iq3_s<const N: usize>(row: &[u8], acts: &[&Act], out: &mut [f32]) {
    let mut acc = [_mm256_setzero_ps(); N];
    let grid = IQ3S_GRID.as_ptr();
    for (i, b) in row.chunks_exact(110).enumerate() {
        let p = b.as_ptr();
        let d = f16(b, 0);
        // layout: d, qs[64] (low 8 index bits), qh[8] (9th bit per value), signs[32], scales[4] (two nibbles)
        let ys: [*const i8; N] = std::array::from_fn(|k| acts[k].q256.get_unchecked(i).qs.as_ptr());
        let mut sumi = [_mm256_setzero_si256(); N];
        for sub in 0..8 {
            let q = p.add(2 + 8 * sub);
            let h = *p.add(66 + sub) as usize;
            let g = |j: usize| *grid.add(*q.add(j) as usize | ((h >> j) & 1) << 8) as i32;
            let gv = _mm256_set_epi32(g(7), g(6), g(5), g(4), g(3), g(2), g(1), g(0));
            let sv = signs_from_bits(p.add(74 + 4 * sub));
            let ls = 1 + 2 * ((*p.add(106 + sub / 2) >> (4 * (sub % 2))) & 0x0f) as i16;
            let scl = _mm256_set1_epi16(ls);
            for k in 0..N {
                let y = _mm256_loadu_si256(ys[k].add(32 * sub) as *const __m256i);
                let pr = _mm256_madd_epi16(_mm256_maddubs_epi16(gv, _mm256_sign_epi8(y, sv)), scl);
                sumi[k] = _mm256_add_epi32(sumi[k], pr);
            }
        }
        for k in 0..N {
            let yd = acts[k].q256.get_unchecked(i).d;
            acc[k] = _mm256_fmadd_ps(_mm256_set1_ps(d * yd), _mm256_cvtepi32_ps(sumi[k]), acc[k]);
        }
    }
    for k in 0..N {
        out[k] = hsum(acc[k]);
    }
}

/// IQ1_S: grid values are -1 / 0 / +1; +1 makes them unsigned for maddubs, and the extra sum of the activation
/// (from its 16-value sums) comes off together with the block's delta term.
#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn iq1_s<const N: usize>(row: &[u8], acts: &[&Act], out: &mut [f32]) {
    let mut acc = [_mm256_setzero_ps(); N];
    let mut extra = [0f32; N];
    let grid = IQ1S_GRID.as_ptr();
    let one = _mm256_set1_epi8(1);
    for (i, b) in row.chunks_exact(50).enumerate() {
        let p = b.as_ptr();
        let d = f16(b, 0);
        let ybs: [&crate::qdot::Q8b256; N] = std::array::from_fn(|k| acts[k].q256.get_unchecked(i));
        let mut sumi = [_mm256_setzero_si256(); N];
        let mut corr = [0f32; N];
        for ib in 0..8 {
            let qh = (p.add(34 + 2 * ib) as *const u16).read_unaligned() as usize;
            let ls = 2 * ((qh >> 12) & 7) as i32 + 1;
            let delta = if qh & 0x8000 != 0 { -IQ1S_DELTA } else { IQ1S_DELTA };
            let q = p.add(2 + 4 * ib);
            let g = |l: usize| *grid.add(*q.add(l) as usize | ((qh >> (3 * l)) & 7) << 8) as i64;
            let gv = _mm256_add_epi8(_mm256_set_epi64x(g(3), g(2), g(1), g(0)), one);
            let scl = _mm256_set1_epi16(ls as i16);
            for k in 0..N {
                let y = _mm256_loadu_si256(ybs[k].qs.as_ptr().add(32 * ib) as *const __m256i);
                sumi[k] = _mm256_add_epi32(sumi[k], _mm256_madd_epi16(_mm256_maddubs_epi16(gv, y), scl));
                let ysum = ybs[k].bsums[2 * ib] as i32 + ybs[k].bsums[2 * ib + 1] as i32;
                corr[k] += ls as f32 * (delta - 1.0) * ysum as f32;
            }
        }
        for k in 0..N {
            let dy = d * ybs[k].d;
            acc[k] = _mm256_fmadd_ps(_mm256_set1_ps(dy), _mm256_cvtepi32_ps(sumi[k]), acc[k]);
            extra[k] += dy * corr[k];
        }
    }
    for k in 0..N {
        out[k] = hsum(acc[k]) + extra[k];
    }
}
