//! Fast dot products of quantised weight rows with an activation vector.
//!
//! The activation is rounded to 8-bit integers once per matrix product (`Act`): 32-value blocks (Q8_0-like, for
//! Q4_0..Q8_0 and IQ4_NL weights) and 256-value blocks with partial sums (Q8_K-like, for the k-quants and IQ4_XS).
//! Each kernel then works on small integers, which is what makes CPU decoding fast (llama.cpp does the same).
//! The kernels are plain Rust written so the compiler vectorises them; on x86-64 they are compiled a second time
//! with AVX2+FMA enabled and picked at runtime.

use crate::grids::*;
use crate::iquant::IQ1S_DELTA;
use crate::half::f16_at;
use tessera_gguf::GgmlType;

#[derive(Clone, Copy)]
pub struct Q8b32 {
    pub d: f32,
    pub sum: i32,
    pub qs: [i8; 32],
}

#[derive(Clone, Copy)]
pub struct Q8b256 {
    pub d: f32,
    pub qs: [i8; 256],
    pub bsums: [i16; 16],
}

/// An activation vector in f32 plus its 8-bit forms.
pub struct Act {
    pub f: Vec<f32>,
    pub q32: Vec<Q8b32>,
    pub q256: Vec<Q8b256>,
}

/// Round to the nearest integer, ties to even, as ggml's quantisers do; no libm call (f32::round is one on
/// baseline x86-64, and it was a quarter of CPU decoding time). |v| < 2^22.
#[inline]
fn nearest(v: f32) -> i32 {
    let f = v + 12582912.0;
    (f.to_bits() & 0x007f_ffff) as i32 - 0x0040_0000
}

#[inline]
fn round_i8(v: f32) -> i8 {
    nearest(v).clamp(-127, 127) as i8
}

impl Act {
    pub fn new(x: &[f32]) -> Act {
        let mut a = Act { f: Vec::new(), q32: Vec::new(), q256: Vec::new() };
        a.set(x);
        a
    }

    /// Re-use the buffers for a new vector.
    pub fn set(&mut self, x: &[f32]) {
        self.f.clear();
        self.f.extend_from_slice(x);
        self.q32.clear();
        if x.len() % 32 == 0 {
            for c in x.chunks_exact(32) {
                let amax = c.iter().fold(0f32, |m, v| m.max(v.abs()));
                let d = amax / 127.0;
                let id = if d != 0.0 { 1.0 / d } else { 0.0 };
                let mut qs = [0i8; 32];
                let mut sum = 0i32;
                for (q, v) in qs.iter_mut().zip(c) {
                    *q = round_i8(v * id);
                    sum += *q as i32;
                }
                self.q32.push(Q8b32 { d, sum, qs });
            }
        }
        self.q256.clear();
        if x.len() % 256 == 0 {
            for c in x.chunks_exact(256) {
                // like ggml's Q8_K: scale from the signed value with the largest magnitude
                let mut max = 0f32;
                for v in c {
                    if v.abs() > max.abs() {
                        max = *v;
                    }
                }
                let mut b = Q8b256 { d: 0.0, qs: [0; 256], bsums: [0; 16] };
                if max != 0.0 {
                    // -127 as current ggml uses (never -128, so the AVX2 I-quant kernels can flip signs of it)
                    let iscale = -127.0 / max;
                    for (q, v) in b.qs.iter_mut().zip(c) {
                        *q = nearest(iscale * v).min(127) as i8;
                    }
                    b.d = 1.0 / iscale;
                    for (s, g) in b.bsums.iter_mut().zip(b.qs.chunks_exact(16)) {
                        *s = g.iter().map(|&q| q as i16).sum();
                    }
                }
                self.q256.push(b);
            }
        }
    }
}

/// Which kernel a weight type uses.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Kind {
    Iq2Xxs,
    Iq2Xs,
    Iq2S,
    Iq3Xxs,
    Iq3S,
    Iq1S,
    Q4_0,
    Q4_1,
    Q5_0,
    Q5_1,
    Q8_0,
    Iq4Nl,
    Q2K,
    Q3K,
    Q4K,
    Q5K,
    Q6K,
    Iq4Xs,
    F32,
    F16,
    Bf16,
}

impl Kind {
    pub fn of(ty: GgmlType) -> Option<Kind> {
        use GgmlType as T;
        Some(match ty {
            T::Q4_0 => Kind::Q4_0,
            T::Q4_1 => Kind::Q4_1,
            T::Q5_0 => Kind::Q5_0,
            T::Q5_1 => Kind::Q5_1,
            T::Q8_0 => Kind::Q8_0,
            T::Iq4Nl => Kind::Iq4Nl,
            T::Q2K => Kind::Q2K,
            T::Q3K => Kind::Q3K,
            T::Q4K => Kind::Q4K,
            T::Q5K => Kind::Q5K,
            T::Q6K => Kind::Q6K,
            T::Iq4Xs => Kind::Iq4Xs,
            T::Iq2Xxs => Kind::Iq2Xxs,
            T::Iq2Xs => Kind::Iq2Xs,
            T::Iq2S => Kind::Iq2S,
            T::Iq3Xxs => Kind::Iq3Xxs,
            T::Iq3S => Kind::Iq3S,
            T::Iq1S => Kind::Iq1S,
            T::F32 => Kind::F32,
            T::F16 => Kind::F16,
            T::Bf16 => Kind::Bf16,
            _ => return None,
        })
    }

    /// Whether `act` has the form this kernel needs (rows not a whole number of blocks fall back to f32).
    pub fn usable(self, act: &Act) -> bool {
        match self {
            Kind::Q4_0 | Kind::Q4_1 | Kind::Q5_0 | Kind::Q5_1 | Kind::Q8_0 | Kind::Iq4Nl => !act.q32.is_empty(),
            Kind::Q2K | Kind::Q3K | Kind::Q4K | Kind::Q5K | Kind::Q6K | Kind::Iq4Xs => !act.q256.is_empty(),
            Kind::Iq2Xxs | Kind::Iq2Xs | Kind::Iq2S | Kind::Iq3Xxs | Kind::Iq3S | Kind::Iq1S => !act.q256.is_empty(),
            Kind::F32 | Kind::F16 | Kind::Bf16 => true,
        }
    }
}

/// Dot product of one weight row with `act` (picks the AVX2 build when the CPU has it).
#[inline]
pub fn row_dot(kind: Kind, row: &[u8], act: &Act) -> f32 {
    let mut out = [0f32];
    rows_dot(kind, row, &[act], &mut out);
    out[0]
}

/// out[n] = row . acts[n]; the weight row is unpacked once for all activations (at most `MAX_N`).
#[inline]
pub fn rows_dot(kind: Kind, row: &[u8], acts: &[&Act], out: &mut [f32]) {
    debug_assert!(acts.len() <= MAX_N && out.len() >= acts.len());
    #[cfg(target_arch = "x86_64")]
    {
        if has_avx2() {
            if crate::avx2::has(kind) {
                // SAFETY: AVX2, FMA and F16C are present (checked once at runtime)
                unsafe { crate::avx2::rows_dot(kind, row, acts, out) };
            } else {
                for (o, a) in out.iter_mut().zip(acts) {
                    // SAFETY: as above
                    *o = unsafe { avx2::row_dot(kind, row, a) };
                }
            }
            return;
        }
    }
    for (o, a) in out.iter_mut().zip(acts) {
        *o = generic(kind, row, a);
    }
}

/// Most activations one `rows_dot` call takes.
pub const MAX_N: usize = 8;

#[cfg(target_arch = "x86_64")]
fn has_avx2() -> bool {
    use std::sync::OnceLock;
    static HAS: OnceLock<bool> = OnceLock::new();
    *HAS.get_or_init(|| is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") && is_x86_feature_detected!("f16c") && std::env::var_os("TESSERA_NO_AVX2").is_none())
}

/// Name of the kernel set in use, for logs.
pub fn backend_name() -> &'static str {
    #[cfg(target_arch = "x86_64")]
    {
        if has_avx2() {
            return "avx2";
        }
    }
    "generic"
}

#[cfg(target_arch = "x86_64")]
mod avx2 {
    use super::*;
    #[target_feature(enable = "avx2,fma")]
    pub unsafe fn row_dot(kind: Kind, row: &[u8], act: &Act) -> f32 {
        generic(kind, row, act)
    }
}

#[inline(always)]
fn generic(kind: Kind, row: &[u8], a: &Act) -> f32 {
    match kind {
        Kind::Q4_0 => q4_0(row, &a.q32),
        Kind::Q4_1 => q4_1(row, &a.q32),
        Kind::Q5_0 => q5_0(row, &a.q32),
        Kind::Q5_1 => q5_1(row, &a.q32),
        Kind::Q8_0 => q8_0(row, &a.q32),
        Kind::Iq4Nl => iq4_nl(row, &a.q32),
        Kind::Q2K => q2_k(row, &a.q256),
        Kind::Q3K => q3_k(row, &a.q256),
        Kind::Q4K => q4_k(row, &a.q256),
        Kind::Q5K => q5_k(row, &a.q256),
        Kind::Q6K => q6_k(row, &a.q256),
        Kind::Iq4Xs => iq4_xs(row, &a.q256),
        Kind::Iq2Xxs => iq2_xxs(row, &a.q256),
        Kind::Iq2Xs => iq2_xs(row, &a.q256),
        Kind::Iq2S => iq2_s(row, &a.q256),
        Kind::Iq3Xxs => iq3_xxs(row, &a.q256),
        Kind::Iq3S => iq3_s(row, &a.q256),
        Kind::Iq1S => iq1_s(row, &a.q256),
        Kind::F32 => f32_row(row, &a.f),
        Kind::F16 => f16_row(row, &a.f),
        Kind::Bf16 => bf16_row(row, &a.f),
    }
}

#[inline(always)]
fn dot32(a: &[i8; 32], b: &[i8]) -> i32 {
    let mut s = 0i32;
    for i in 0..32 {
        s += a[i] as i32 * b[i] as i32;
    }
    s
}

#[inline(always)]
fn dot16(a: &[i8], b: &[i8]) -> i32 {
    let mut s = 0i32;
    for i in 0..16 {
        s += a[i] as i32 * b[i] as i32;
    }
    s
}

#[inline(always)]
fn fdot(a: &[f32], b: &[f32]) -> f32 {
    let mut acc = [0f32; 16];
    let (ca, cb) = (a.chunks_exact(16), b.chunks_exact(16));
    let (ra, rb) = (ca.remainder(), cb.remainder());
    for (x, y) in ca.zip(cb) {
        for i in 0..16 {
            acc[i] = x[i].mul_add(y[i], acc[i]);
        }
    }
    let mut s: f32 = acc.iter().sum();
    for (x, y) in ra.iter().zip(rb) {
        s += x * y;
    }
    s
}

#[inline(always)]
fn f32_row(row: &[u8], x: &[f32]) -> f32 {
    let mut acc = [0f32; 16];
    for (c, y) in row.chunks_exact(64).zip(x.chunks_exact(16)) {
        for i in 0..16 {
            let w = f32::from_le_bytes([c[4 * i], c[4 * i + 1], c[4 * i + 2], c[4 * i + 3]]);
            acc[i] = w.mul_add(y[i], acc[i]);
        }
    }
    let mut s: f32 = acc.iter().sum();
    let done = row.len() / 64 * 16;
    for (c, y) in row[done * 4..].chunks_exact(4).zip(&x[done..]) {
        s += f32::from_le_bytes([c[0], c[1], c[2], c[3]]) * y;
    }
    s
}

#[inline(always)]
fn f16_row(row: &[u8], x: &[f32]) -> f32 {
    let mut buf = [0f32; 64];
    let mut s = 0f32;
    for (c, y) in row.chunks(128).zip(x.chunks(64)) {
        let n = y.len();
        for i in 0..n {
            buf[i] = f16_at(c, 2 * i);
        }
        s += fdot(&buf[..n], y);
    }
    s
}

#[inline(always)]
fn bf16_row(row: &[u8], x: &[f32]) -> f32 {
    let mut buf = [0f32; 64];
    let mut s = 0f32;
    for (c, y) in row.chunks(128).zip(x.chunks(64)) {
        let n = y.len();
        for i in 0..n {
            buf[i] = f32::from_bits((u16::from_le_bytes([c[2 * i], c[2 * i + 1]]) as u32) << 16);
        }
        s += fdot(&buf[..n], y);
    }
    s
}

// ---- 32-value blocks ----

#[inline(always)]
fn q4_0(w: &[u8], y: &[Q8b32]) -> f32 {
    let mut sum = 0f32;
    for (b, yb) in w.chunks_exact(18).zip(y) {
        let mut t = [0i8; 32];
        for j in 0..16 {
            t[j] = (b[2 + j] & 0x0f) as i8 - 8;
            t[j + 16] = (b[2 + j] >> 4) as i8 - 8;
        }
        sum += f16_at(b, 0) * yb.d * dot32(&t, &yb.qs) as f32;
    }
    sum
}

#[inline(always)]
fn q4_1(w: &[u8], y: &[Q8b32]) -> f32 {
    let mut sum = 0f32;
    for (b, yb) in w.chunks_exact(20).zip(y) {
        let mut t = [0i8; 32];
        for j in 0..16 {
            t[j] = (b[4 + j] & 0x0f) as i8;
            t[j + 16] = (b[4 + j] >> 4) as i8;
        }
        sum += yb.d * (f16_at(b, 0) * dot32(&t, &yb.qs) as f32 + f16_at(b, 2) * yb.sum as f32);
    }
    sum
}

#[inline(always)]
fn q5_0(w: &[u8], y: &[Q8b32]) -> f32 {
    let mut sum = 0f32;
    for (b, yb) in w.chunks_exact(22).zip(y) {
        let qh = u32::from_le_bytes([b[2], b[3], b[4], b[5]]);
        let mut t = [0i8; 32];
        for j in 0..16 {
            let h0 = (((qh >> j) << 4) & 0x10) as u8;
            let h1 = ((qh >> (j + 12)) & 0x10) as u8;
            t[j] = ((b[6 + j] & 0x0f) | h0) as i8 - 16;
            t[j + 16] = ((b[6 + j] >> 4) | h1) as i8 - 16;
        }
        sum += f16_at(b, 0) * yb.d * dot32(&t, &yb.qs) as f32;
    }
    sum
}

#[inline(always)]
fn q5_1(w: &[u8], y: &[Q8b32]) -> f32 {
    let mut sum = 0f32;
    for (b, yb) in w.chunks_exact(24).zip(y) {
        let qh = u32::from_le_bytes([b[4], b[5], b[6], b[7]]);
        let mut t = [0i8; 32];
        for j in 0..16 {
            let h0 = (((qh >> j) << 4) & 0x10) as u8;
            let h1 = ((qh >> (j + 12)) & 0x10) as u8;
            t[j] = ((b[8 + j] & 0x0f) | h0) as i8;
            t[j + 16] = ((b[8 + j] >> 4) | h1) as i8;
        }
        sum += yb.d * (f16_at(b, 0) * dot32(&t, &yb.qs) as f32 + f16_at(b, 2) * yb.sum as f32);
    }
    sum
}

#[inline(always)]
fn q8_0(w: &[u8], y: &[Q8b32]) -> f32 {
    let mut sum = 0f32;
    for (b, yb) in w.chunks_exact(34).zip(y) {
        let mut t = [0i8; 32];
        for j in 0..32 {
            t[j] = b[2 + j] as i8;
        }
        sum += f16_at(b, 0) * yb.d * dot32(&t, &yb.qs) as f32;
    }
    sum
}

pub(crate) const KV4: [i8; 16] = [-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113];

#[inline(always)]
fn iq4_nl(w: &[u8], y: &[Q8b32]) -> f32 {
    let mut sum = 0f32;
    for (b, yb) in w.chunks_exact(18).zip(y) {
        let mut t = [0i8; 32];
        for j in 0..16 {
            t[j] = KV4[(b[2 + j] & 0x0f) as usize];
            t[j + 16] = KV4[(b[2 + j] >> 4) as usize];
        }
        sum += f16_at(b, 0) * yb.d * dot32(&t, &yb.qs) as f32;
    }
    sum
}

// ---- 256-value super-blocks ----

#[inline(always)]
fn scale_min_k4(j: usize, q: &[u8]) -> (i32, i32) {
    if j < 4 {
        ((q[j] & 63) as i32, (q[j + 4] & 63) as i32)
    } else {
        (((q[j + 4] & 0x0f) | ((q[j - 4] >> 6) << 4)) as i32, ((q[j + 4] >> 4) | ((q[j] >> 6) << 4)) as i32)
    }
}

#[inline(always)]
fn q4_k(w: &[u8], y: &[Q8b256]) -> f32 {
    let mut sum = 0f32;
    for (b, yb) in w.chunks_exact(144).zip(y) {
        let scales = &b[4..16];
        let qs = &b[16..144];
        let (mut sumi, mut summ) = (0i32, 0i32);
        for j in 0..4 {
            let q = &qs[j * 32..j * 32 + 32];
            let (s1, m1) = scale_min_k4(2 * j, scales);
            let (s2, m2) = scale_min_k4(2 * j + 1, scales);
            let mut lo = [0i8; 32];
            let mut hi = [0i8; 32];
            for l in 0..32 {
                lo[l] = (q[l] & 0x0f) as i8;
                hi[l] = (q[l] >> 4) as i8;
            }
            sumi += s1 * dot32(&lo, &yb.qs[64 * j..64 * j + 32]) + s2 * dot32(&hi, &yb.qs[64 * j + 32..64 * j + 64]);
            let bs = &yb.bsums[4 * j..4 * j + 4];
            summ += m1 * (bs[0] as i32 + bs[1] as i32) + m2 * (bs[2] as i32 + bs[3] as i32);
        }
        sum += yb.d * (f16_at(b, 0) * sumi as f32 - f16_at(b, 2) * summ as f32);
    }
    sum
}

#[inline(always)]
fn q5_k(w: &[u8], y: &[Q8b256]) -> f32 {
    let mut sum = 0f32;
    for (b, yb) in w.chunks_exact(176).zip(y) {
        let scales = &b[4..16];
        let qh = &b[16..48];
        let qs = &b[48..176];
        let (mut sumi, mut summ) = (0i32, 0i32);
        for j in 0..4 {
            let q = &qs[j * 32..j * 32 + 32];
            let (u1, u2) = (1u8 << (2 * j), 2u8 << (2 * j));
            let (s1, m1) = scale_min_k4(2 * j, scales);
            let (s2, m2) = scale_min_k4(2 * j + 1, scales);
            let mut lo = [0i8; 32];
            let mut hi = [0i8; 32];
            for l in 0..32 {
                lo[l] = ((q[l] & 0x0f) + if qh[l] & u1 != 0 { 16 } else { 0 }) as i8;
                hi[l] = ((q[l] >> 4) + if qh[l] & u2 != 0 { 16 } else { 0 }) as i8;
            }
            sumi += s1 * dot32(&lo, &yb.qs[64 * j..64 * j + 32]) + s2 * dot32(&hi, &yb.qs[64 * j + 32..64 * j + 64]);
            let bs = &yb.bsums[4 * j..4 * j + 4];
            summ += m1 * (bs[0] as i32 + bs[1] as i32) + m2 * (bs[2] as i32 + bs[3] as i32);
        }
        sum += yb.d * (f16_at(b, 0) * sumi as f32 - f16_at(b, 2) * summ as f32);
    }
    sum
}

#[inline(always)]
fn q6_k(w: &[u8], y: &[Q8b256]) -> f32 {
    let mut sum = 0f32;
    for (b, yb) in w.chunks_exact(210).zip(y) {
        let mut sumi = 0i32;
        for n in 0..2 {
            let ql = &b[64 * n..64 * n + 64];
            let qh = &b[128 + 32 * n..128 + 32 * n + 32];
            let sc = &b[192 + 8 * n..192 + 8 * n + 8];
            let mut q = [[0i8; 32]; 4];
            for l in 0..32 {
                q[0][l] = ((ql[l] & 0x0f) | ((qh[l] & 3) << 4)) as i8 - 32;
                q[1][l] = ((ql[l + 32] & 0x0f) | (((qh[l] >> 2) & 3) << 4)) as i8 - 32;
                q[2][l] = ((ql[l] >> 4) | (((qh[l] >> 4) & 3) << 4)) as i8 - 32;
                q[3][l] = ((ql[l + 32] >> 4) | (((qh[l] >> 6) & 3) << 4)) as i8 - 32;
            }
            for (g, qg) in q.iter().enumerate() {
                let o = 128 * n + 32 * g;
                sumi += (sc[2 * g] as i8) as i32 * dot16(&qg[..16], &yb.qs[o..o + 16])
                    + (sc[2 * g + 1] as i8) as i32 * dot16(&qg[16..], &yb.qs[o + 16..o + 32]);
            }
        }
        sum += f16_at(b, 208) * yb.d * sumi as f32;
    }
    sum
}

#[inline(always)]
fn q2_k(w: &[u8], y: &[Q8b256]) -> f32 {
    let mut sum = 0f32;
    for (b, yb) in w.chunks_exact(84).zip(y) {
        let scales = &b[0..16];
        let qs = &b[16..80];
        let (mut sumi, mut summ) = (0i32, 0i32);
        for n in 0..2 {
            let q = &qs[32 * n..32 * n + 32];
            for j in 0..4 {
                let shift = 2 * j;
                let mut t = [0i8; 32];
                for l in 0..32 {
                    t[l] = ((q[l] >> shift) & 3) as i8;
                }
                for half in 0..2 {
                    let is = 8 * n + 2 * j + half;
                    let o = 16 * is;
                    sumi += (scales[is] & 0x0f) as i32 * dot16(&t[16 * half..16 * half + 16], &yb.qs[o..o + 16]);
                    summ += (scales[is] >> 4) as i32 * yb.bsums[is] as i32;
                }
            }
        }
        sum += yb.d * (f16_at(b, 80) * sumi as f32 - f16_at(b, 82) * summ as f32);
    }
    sum
}

#[inline(always)]
fn q3_k(w: &[u8], y: &[Q8b256]) -> f32 {
    const KMASK1: u32 = 0x0303_0303;
    const KMASK2: u32 = 0x0f0f_0f0f;
    let mut sum = 0f32;
    for (b, yb) in w.chunks_exact(110).zip(y) {
        let hmask = &b[0..32];
        let qs = &b[32..96];
        let sb = &b[96..108];
        let a = |i: usize| u32::from_le_bytes([sb[i * 4], sb[i * 4 + 1], sb[i * 4 + 2], sb[i * 4 + 3]]);
        let (a0, a1, tmp) = (a(0), a(1), a(2));
        let aux = [
            (a0 & KMASK2) | ((tmp & KMASK1) << 4),
            (a1 & KMASK2) | (((tmp >> 2) & KMASK1) << 4),
            ((a0 >> 4) & KMASK2) | (((tmp >> 4) & KMASK1) << 4),
            ((a1 >> 4) & KMASK2) | (((tmp >> 6) & KMASK1) << 4),
        ];
        let mut scales = [0i32; 16];
        for (i, wd) in aux.iter().enumerate() {
            for (k, byte) in wd.to_le_bytes().iter().enumerate() {
                scales[i * 4 + k] = (*byte as i8) as i32 - 32;
            }
        }
        let mut sumi = 0i32;
        let mut m = 1u8;
        for n in 0..2 {
            let q = &qs[32 * n..32 * n + 32];
            let hm = &hmask[..];
            for j in 0..4 {
                let shift = 2 * j;
                let mut t = [0i8; 32];
                for l in 0..32 {
                    t[l] = ((q[l] >> shift) & 3) as i8 - if hm[l] & m != 0 { 0 } else { 4 };
                }
                for half in 0..2 {
                    let is = 8 * n + 2 * j + half;
                    let o = 16 * is;
                    sumi += scales[is] * dot16(&t[16 * half..16 * half + 16], &yb.qs[o..o + 16]);
                }
                m <<= 1;
            }
        }
        sum += f16_at(b, 108) * yb.d * sumi as f32;
    }
    sum
}

#[inline(always)]
fn iq4_xs(w: &[u8], y: &[Q8b256]) -> f32 {
    let mut sum = 0f32;
    for (b, yb) in w.chunks_exact(136).zip(y) {
        let scales_h = u16::from_le_bytes([b[2], b[3]]);
        let mut sumi = 0i32;
        for ib in 0..8 {
            let ls = ((b[4 + ib / 2] >> (4 * (ib % 2))) & 0x0f) as i32 | ((((scales_h >> (2 * ib)) & 3) as i32) << 4);
            let qs = &b[8 + 16 * ib..8 + 16 * ib + 16];
            let mut t = [0i8; 32];
            for j in 0..16 {
                t[j] = KV4[(qs[j] & 0x0f) as usize];
                t[j + 16] = KV4[(qs[j] >> 4) as usize];
            }
            sumi += (ls - 32) * dot32(&t, &yb.qs[32 * ib..32 * ib + 32]);
        }
        sum += f16_at(b, 0) * yb.d * sumi as f32;
    }
    sum
}


// ---- grid I-quants on 8-bit activations: each group of 8 weights comes from a codebook (grid) with signs; the
// integer dot is taken per group and scaled once per block (ggml's vec_dot_iq*_q8_K, written for the compiler) ----

#[inline(always)]
fn u16_le(b: &[u8], o: usize) -> u16 {
    u16::from_le_bytes([b[o], b[o + 1]])
}
#[inline(always)]
fn u32_le(b: &[u8], o: usize) -> u32 {
    u32::from_le_bytes([b[o], b[o + 1], b[o + 2], b[o + 3]])
}

/// sum of grid[j] (+/- by the sign bits) * y[j] over 8 values
#[inline(always)]
fn grid8(grid: [u8; 8], signs: u8, y: &[i8]) -> i32 {
    let mut s = 0i32;
    for j in 0..8 {
        let g = grid[j] as i32 * y[j] as i32;
        s += if signs & (1 << j) != 0 { -g } else { g };
    }
    s
}

fn iq2_xxs(w: &[u8], y: &[Q8b256]) -> f32 {
    let mut sum = 0f32;
    for (b, yb) in w.chunks_exact(66).zip(y) {
        let mut bsum = 0i32;
        for ib in 0..8 {
            let o = 2 + 8 * ib;
            let a1 = u32_le(b, o + 4);
            let ls = 2 * (a1 >> 28) as i32 + 1;
            let mut s = 0i32;
            for l in 0..4 {
                let grid = IQ2XXS_GRID[b[o + l] as usize].to_le_bytes();
                let signs = KSIGNS_IQ2XS[((a1 >> (7 * l)) & 127) as usize];
                s += grid8(grid, signs, &yb.qs[32 * ib + 8 * l..]);
            }
            bsum += ls * s;
        }
        sum += f16_at(b, 0) * yb.d * 0.125 * bsum as f32;
    }
    sum
}

fn iq2_xs(w: &[u8], y: &[Q8b256]) -> f32 {
    let mut sum = 0f32;
    for (b, yb) in w.chunks_exact(74).zip(y) {
        let mut bsum = 0i32;
        for ib in 0..8 {
            let sc = b[66 + ib];
            let ls = [2 * (sc & 0x0f) as i32 + 1, 2 * (sc >> 4) as i32 + 1];
            for l in 0..4 {
                let q = u16_le(b, 2 + 2 * (4 * ib + l));
                let grid = IQ2XS_GRID[(q & 511) as usize].to_le_bytes();
                let signs = KSIGNS_IQ2XS[(q >> 9) as usize];
                bsum += ls[l / 2] * grid8(grid, signs, &yb.qs[32 * ib + 8 * l..]);
            }
        }
        sum += f16_at(b, 0) * yb.d * 0.125 * bsum as f32;
    }
    sum
}

fn iq2_s(w: &[u8], y: &[Q8b256]) -> f32 {
    let mut sum = 0f32;
    for (b, yb) in w.chunks_exact(82).zip(y) {
        let (qs, signs, qh, scales) = (&b[2..34], &b[34..66], &b[66..74], &b[74..82]);
        let mut bsum = 0i32;
        for ib in 0..8 {
            let ls = [2 * (scales[ib] & 0x0f) as i32 + 1, 2 * (scales[ib] >> 4) as i32 + 1];
            for l in 0..4 {
                let idx = qs[4 * ib + l] as usize | (((qh[ib] as usize) << (8 - 2 * l)) & 0x300);
                let grid = IQ2S_GRID[idx].to_le_bytes();
                bsum += ls[l / 2] * grid8(grid, signs[4 * ib + l], &yb.qs[32 * ib + 8 * l..]);
            }
        }
        sum += f16_at(b, 0) * yb.d * 0.125 * bsum as f32;
    }
    sum
}

fn iq3_xxs(w: &[u8], y: &[Q8b256]) -> f32 {
    let mut sum = 0f32;
    for (b, yb) in w.chunks_exact(98).zip(y) {
        let qs = &b[2..66];
        let mut bsum = 0i32;
        for ib in 0..8 {
            let aux = u32_le(b, 66 + 4 * ib);
            let ls = 2 * (aux >> 28) as i32 + 1;
            let mut s = 0i32;
            for l in 0..4 {
                let signs = KSIGNS_IQ2XS[((aux >> (7 * l)) & 127) as usize];
                let g1 = IQ3XXS_GRID[qs[8 * ib + 2 * l] as usize].to_le_bytes();
                let g2 = IQ3XXS_GRID[qs[8 * ib + 2 * l + 1] as usize].to_le_bytes();
                let grid = [g1[0], g1[1], g1[2], g1[3], g2[0], g2[1], g2[2], g2[3]];
                s += grid8(grid, signs, &yb.qs[32 * ib + 8 * l..]);
            }
            bsum += ls * s;
        }
        sum += f16_at(b, 0) * yb.d * 0.25 * bsum as f32;
    }
    sum
}

fn iq3_s(w: &[u8], y: &[Q8b256]) -> f32 {
    let mut sum = 0f32;
    for (b, yb) in w.chunks_exact(110).zip(y) {
        let (qs, qh, signs, scales) = (&b[2..66], &b[66..74], &b[74..106], &b[106..110]);
        let mut bsum = 0i32;
        for sub in 0..8 {
            let ls = 1 + 2 * ((scales[sub / 2] >> (4 * (sub % 2))) & 0x0f) as i32;
            let (q, h, s) = (&qs[8 * sub..8 * sub + 8], qh[sub] as usize, &signs[4 * sub..4 * sub + 4]);
            let mut t = 0i32;
            for l in 0..4 {
                let g1 = IQ3S_GRID[q[2 * l] as usize | ((h << (8 - 2 * l)) & 256)].to_le_bytes();
                let g2 = IQ3S_GRID[q[2 * l + 1] as usize | ((h << (7 - 2 * l)) & 256)].to_le_bytes();
                let grid = [g1[0], g1[1], g1[2], g1[3], g2[0], g2[1], g2[2], g2[3]];
                t += grid8(grid, s[l], &yb.qs[32 * sub + 8 * l..]);
            }
            bsum += ls * t;
        }
        sum += f16_at(b, 0) * yb.d * bsum as f32;
    }
    sum
}

fn iq1_s(w: &[u8], y: &[Q8b256]) -> f32 {
    let mut sum = 0f32;
    for (b, yb) in w.chunks_exact(50).zip(y) {
        let qs = &b[2..34];
        let mut acc = 0f32;
        for ib in 0..8 {
            let qh = u16_le(b, 34 + 2 * ib);
            let ls = 2 * ((qh >> 12) & 7) as i32 + 1;
            let mut s = 0i32;
            for l in 0..4 {
                let idx = qs[4 * ib + l] as usize | ((((qh >> (3 * l)) & 7) as usize) << 8);
                let grid = IQ1S_GRID[idx].to_le_bytes();
                for j in 0..8 {
                    s += (grid[j] as i8) as i32 * yb.qs[32 * ib + 8 * l + j] as i32;
                }
            }
            let delta = if qh & 0x8000 != 0 { -IQ1S_DELTA } else { IQ1S_DELTA };
            let ysum = yb.bsums[2 * ib] as i32 + yb.bsums[2 * ib + 1] as i32;
            acc += ls as f32 * (s as f32 + delta * ysum as f32);
        }
        sum += f16_at(b, 0) * yb.d * acc;
    }
    sum
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::quant;

    /// Every kernel must agree with "dequantise to f32, then dot" up to the 8-bit rounding of the activation.
    #[test]
    fn kernels_match_dequantised_dot() {
        let mut seed = 12345u64;
        let mut rnd = || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            seed
        };
        let n = 512;
        let x: Vec<f32> = (0..n).map(|_| (rnd() % 2001) as f32 / 1000.0 - 1.0).collect();
        let act = Act::new(&x);
        for ty in GgmlType::all() {
            let Some(kind) = Kind::of(ty) else { continue };
            let bytes = ty.bytes_for(n as u64).unwrap() as usize;
            let ts = ty.type_size() as usize;
            let mut row: Vec<u8> = (0..bytes).map(|_| rnd() as u8).collect();
            // keep the f16 scales sane (small positive), like real weights
            let f16_offsets: &[usize] = match ty {
                GgmlType::Q4_0 | GgmlType::Q5_0 | GgmlType::Q8_0 | GgmlType::Iq4Nl | GgmlType::Iq4Xs => &[0],
                GgmlType::Iq2Xxs | GgmlType::Iq2Xs | GgmlType::Iq2S | GgmlType::Iq3Xxs | GgmlType::Iq3S | GgmlType::Iq1S => &[0],
                GgmlType::Q4_1 | GgmlType::Q5_1 | GgmlType::Q4K | GgmlType::Q5K => &[0, 2],
                GgmlType::Q2K => &[80, 82],
                GgmlType::Q3K => &[108],
                GgmlType::Q6K => &[208],
                _ => &[],
            };
            if ts > 4 {
                for blk in row.chunks_exact_mut(ts) {
                    for &o in f16_offsets {
                        blk[o] = 0x00;
                        blk[o + 1] = 0x20; // 2^-7
                    }
                }
            } else if ty == GgmlType::F32 {
                for c in row.chunks_exact_mut(4) {
                    c.copy_from_slice(&((rnd() % 1000) as f32 / 1000.0).to_le_bytes());
                }
            } else if ty == GgmlType::F16 || ty == GgmlType::Bf16 {
                for c in row.chunks_exact_mut(2) {
                    c[1] &= 0x3f; // no inf/NaN, modest size
                }
            }
            let mut wf = vec![0f32; n];
            quant::dequantize(ty, &row, &mut wf);
            let want: f32 = wf.iter().zip(&x).map(|(a, b)| a * b).sum();
            let got = row_dot(kind, &row, &act);
            let scale: f32 = wf.iter().zip(&x).map(|(a, b)| (a * b).abs()).sum::<f32>().max(1e-6);
            assert!((got - want).abs() / scale < 0.02, "{ty}: kernel {got}, dequantised {want}");
            assert!((generic(kind, &row, &act) - got).abs() <= 1e-3 * scale, "{ty}: generic vs dispatched");
            // several activations at once give the same as one at a time
            let x2: Vec<f32> = x.iter().map(|v| v * -0.5 + 0.1).collect();
            let act2 = Act::new(&x2);
            let mut three = [0f32; 3];
            rows_dot(kind, &row, &[&act, &act2, &act], &mut three);
            assert!((three[0] - got).abs() <= 1e-4 * scale && (three[2] - got).abs() <= 1e-4 * scale, "{ty}: batch vs single");
            assert!((three[1] - row_dot(kind, &row, &act2)).abs() <= 1e-4 * scale, "{ty}: batch vs single (2nd)");
        }
    }
}
