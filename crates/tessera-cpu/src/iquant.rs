//! Dequantisation of the remaining ggml formats: grid I-quants (IQ1_S, IQ1_M, IQ2_XXS, IQ2_XS, IQ2_S, IQ3_XXS,
//! IQ3_S), ternary (TQ1_0, TQ2_0), 1/2-bit (Q1_0, Q2_0), FP4 (MXFP4, NVFP4) and FP8 (E4M3). Ported from the
//! format definitions in ggml (ggml-quants.c); checked in CI against the `gguf` Python package where it has them.

use crate::grids::*;
use crate::half::f16_at;

#[inline]
fn u16_at(b: &[u8], o: usize) -> u16 {
    u16::from_le_bytes([b[o], b[o + 1]])
}
#[inline]
fn u32_at(b: &[u8], o: usize) -> u32 {
    u32::from_le_bytes([b[o], b[o + 1], b[o + 2], b[o + 3]])
}
#[inline]
fn sign(signs: u8, j: usize) -> f32 {
    if signs & KMASK_IQ2XS[j] != 0 {
        -1.0
    } else {
        1.0
    }
}

pub fn q1_0(b: &[u8], y: &mut [f32]) {
    let d = f16_at(b, 0);
    for j in 0..128 {
        y[j] = if (b[2 + j / 8] >> (j % 8)) & 1 != 0 { d } else { -d };
    }
}

pub fn q2_0(b: &[u8], y: &mut [f32]) {
    let d = f16_at(b, 0);
    for j in 0..64 {
        let q = (b[2 + j / 4] >> ((j % 4) * 2)) & 3;
        y[j] = (q as i32 - 1) as f32 * d;
    }
}

/// e2m1 values doubled (MXFP4 / NVFP4)
const KVALUES_FP4: [i8; 16] = [0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12];

/// E8M0 scale / 2 (the FP4 table above is doubled)
fn e8m0_half(x: u8) -> f32 {
    let bits = if x < 2 { 0x0020_0000u32 << x } else { ((x as u32) - 1) << 23 };
    f32::from_bits(bits)
}

/// UE4M3 scale * 0.5 (NVFP4)
fn ue4m3(x: u8) -> f32 {
    if x == 0 || x == 0x7f {
        return 0.0;
    }
    let (e, m) = (((x >> 3) & 0x0f) as i32, (x & 7) as f32);
    let raw = if e == 0 { m * 2f32.powi(-9) } else { (1.0 + m / 8.0) * 2f32.powi(e - 7) };
    raw * 0.5
}

pub fn mxfp4(b: &[u8], y: &mut [f32]) {
    let d = e8m0_half(b[0]);
    for j in 0..16 {
        y[j] = KVALUES_FP4[(b[1 + j] & 0x0f) as usize] as f32 * d;
        y[j + 16] = KVALUES_FP4[(b[1 + j] >> 4) as usize] as f32 * d;
    }
}

pub fn nvfp4(b: &[u8], y: &mut [f32]) {
    for s in 0..4 {
        let d = ue4m3(b[s]);
        let qs = &b[4 + 8 * s..4 + 8 * s + 8];
        for j in 0..8 {
            y[16 * s + j] = KVALUES_FP4[(qs[j] & 0x0f) as usize] as f32 * d;
            y[16 * s + j + 8] = KVALUES_FP4[(qs[j] >> 4) as usize] as f32 * d;
        }
    }
}

/// OCP FP8 E4M3
pub fn f8_e4m3_value(x: u8) -> f32 {
    let ax = x & 0x7f;
    if ax == 0x7f {
        return f32::NAN;
    }
    let (e, m) = (((ax >> 3) & 0x0f) as u32, (ax & 7) as u32);
    let v = if e == 0 { m as f32 / 512.0 } else { f32::from_bits(((e + 120) << 23) | (m << 20)) };
    f32::from_bits(v.to_bits() | (((x & 0x80) as u32) << 24))
}

pub fn f8_e4m3(b: &[u8], y: &mut [f32]) {
    y[0] = f8_e4m3_value(b[0]);
}

pub fn tq1_0(b: &[u8], y: &mut [f32]) {
    const POW3: [u8; 6] = [1, 3, 9, 27, 81, 243];
    let qs = &b[0..48];
    let qh = &b[48..52];
    let d = f16_at(b, 52);
    let mut o = 0;
    let tern = |q: u8, n: usize| -> f32 {
        let q = q.wrapping_mul(POW3[n]);
        let xi = ((q as u16 * 3) >> 8) as i32;
        (xi - 1) as f32
    };
    for n in 0..5 {
        for m in 0..32 {
            y[o] = tern(qs[m], n) * d;
            o += 1;
        }
    }
    for n in 0..5 {
        for m in 0..16 {
            y[o] = tern(qs[32 + m], n) * d;
            o += 1;
        }
    }
    for n in 0..4 {
        for q in qh {
            y[o] = tern(*q, n) * d;
            o += 1;
        }
    }
}

pub fn tq2_0(b: &[u8], y: &mut [f32]) {
    let d = f16_at(b, 64);
    let mut o = 0;
    for j in (0..64).step_by(32) {
        for l in 0..4 {
            for m in 0..32 {
                let q = (b[j + m] >> (2 * l)) & 3;
                y[o] = (q as i32 - 1) as f32 * d;
                o += 1;
            }
        }
    }
}

pub fn iq2_xxs(b: &[u8], y: &mut [f32]) {
    let d = f16_at(b, 0);
    for ib in 0..8 {
        let o = 2 + 8 * ib;
        let a1 = u32_at(b, o + 4);
        let db = d * (0.5 + (a1 >> 28) as f32) * 0.25;
        for l in 0..4 {
            let grid = IQ2XXS_GRID[b[o + l] as usize].to_le_bytes();
            let signs = KSIGNS_IQ2XS[((a1 >> (7 * l)) & 127) as usize];
            for j in 0..8 {
                y[32 * ib + 8 * l + j] = db * grid[j] as f32 * sign(signs, j);
            }
        }
    }
}

pub fn iq2_xs(b: &[u8], y: &mut [f32]) {
    let d = f16_at(b, 0);
    for ib in 0..8 {
        let sc = b[66 + ib];
        let db = [d * (0.5 + (sc & 0x0f) as f32) * 0.25, d * (0.5 + (sc >> 4) as f32) * 0.25];
        for l in 0..4 {
            let q = u16_at(b, 2 + 2 * (4 * ib + l));
            let grid = IQ2XS_GRID[(q & 511) as usize].to_le_bytes();
            let signs = KSIGNS_IQ2XS[(q >> 9) as usize];
            for j in 0..8 {
                y[32 * ib + 8 * l + j] = db[l / 2] * grid[j] as f32 * sign(signs, j);
            }
        }
    }
}

pub fn iq2_s(b: &[u8], y: &mut [f32]) {
    let d = f16_at(b, 0);
    let qs = &b[2..34];
    let signs = &b[34..66];
    let qh = &b[66..74];
    let scales = &b[74..82];
    for ib in 0..8 {
        let db = [d * (0.5 + (scales[ib] & 0x0f) as f32) * 0.25, d * (0.5 + (scales[ib] >> 4) as f32) * 0.25];
        for l in 0..4 {
            let idx = qs[4 * ib + l] as usize | (((qh[ib] as usize) << (8 - 2 * l)) & 0x300);
            let grid = IQ2S_GRID[idx].to_le_bytes();
            let s = signs[4 * ib + l];
            for j in 0..8 {
                y[32 * ib + 8 * l + j] = db[l / 2] * grid[j] as f32 * sign(s, j);
            }
        }
    }
}

pub fn iq3_xxs(b: &[u8], y: &mut [f32]) {
    let d = f16_at(b, 0);
    let qs = &b[2..66];
    for ib in 0..8 {
        let aux = u32_at(b, 66 + 4 * ib);
        let db = d * (0.5 + (aux >> 28) as f32) * 0.5;
        for l in 0..4 {
            let signs = KSIGNS_IQ2XS[((aux >> (7 * l)) & 127) as usize];
            let g1 = IQ3XXS_GRID[qs[8 * ib + 2 * l] as usize].to_le_bytes();
            let g2 = IQ3XXS_GRID[qs[8 * ib + 2 * l + 1] as usize].to_le_bytes();
            for j in 0..4 {
                y[32 * ib + 8 * l + j] = db * g1[j] as f32 * sign(signs, j);
                y[32 * ib + 8 * l + j + 4] = db * g2[j] as f32 * sign(signs, j + 4);
            }
        }
    }
}

pub fn iq3_s(b: &[u8], y: &mut [f32]) {
    let d = f16_at(b, 0);
    let qs = &b[2..66];
    let qh = &b[66..74];
    let signs = &b[74..106];
    let scales = &b[106..110];
    let mut o = 0;
    for ib in (0..8).step_by(2) {
        let dbs = [d * (1 + 2 * (scales[ib / 2] & 0x0f) as i32) as f32, d * (1 + 2 * (scales[ib / 2] >> 4) as i32) as f32];
        for (half, db) in dbs.iter().enumerate() {
            let sub = ib + half;
            let (q, h, s) = (&qs[8 * sub..8 * sub + 8], qh[sub] as usize, &signs[4 * sub..4 * sub + 4]);
            for l in 0..4 {
                let g1 = IQ3S_GRID[q[2 * l] as usize | ((h << (8 - 2 * l)) & 256)].to_le_bytes();
                let g2 = IQ3S_GRID[q[2 * l + 1] as usize | ((h << (7 - 2 * l)) & 256)].to_le_bytes();
                for j in 0..4 {
                    y[o + j] = db * g1[j] as f32 * sign(s[l], j);
                    y[o + j + 4] = db * g2[j] as f32 * sign(s[l], j + 4);
                }
                o += 8;
            }
        }
    }
}

pub const IQ1S_DELTA: f32 = 0.125;

pub fn iq1_s(b: &[u8], y: &mut [f32]) {
    let d = f16_at(b, 0);
    let qs = &b[2..34];
    for ib in 0..8 {
        let qh = u16_at(b, 34 + 2 * ib);
        let dl = d * (2 * ((qh >> 12) & 7) + 1) as f32;
        let delta = if qh & 0x8000 != 0 { -IQ1S_DELTA } else { IQ1S_DELTA };
        for l in 0..4 {
            let idx = qs[4 * ib + l] as usize | ((((qh >> (3 * l)) & 7) as usize) << 8);
            let grid = IQ1S_GRID[idx].to_le_bytes();
            for j in 0..8 {
                y[32 * ib + 8 * l + j] = dl * ((grid[j] as i8) as f32 + delta);
            }
        }
    }
}

pub fn iq1_m(b: &[u8], y: &mut [f32]) {
    let qs = &b[0..32];
    let qh = &b[32..48];
    let sc = [u16_at(b, 48), u16_at(b, 50), u16_at(b, 52), u16_at(b, 54)];
    let scale = (sc[0] >> 12) | ((sc[1] >> 8) & 0x00f0) | ((sc[2] >> 4) & 0x0f00) | (sc[3] & 0xf000);
    let d = crate::half::f16_to_f32(scale);
    for ib in 0..8 {
        let dl1 = d * (2 * ((sc[ib / 2] >> (6 * (ib % 2))) & 7) + 1) as f32;
        let dl2 = d * (2 * ((sc[ib / 2] >> (6 * (ib % 2) + 3)) & 7) + 1) as f32;
        let (h0, h1) = (qh[2 * ib] as usize, qh[2 * ib + 1] as usize);
        let idx = [
            qs[4 * ib] as usize | ((h0 << 8) & 0x700),
            qs[4 * ib + 1] as usize | ((h0 << 4) & 0x700),
            qs[4 * ib + 2] as usize | ((h1 << 8) & 0x700),
            qs[4 * ib + 3] as usize | ((h1 << 4) & 0x700),
        ];
        let delta = [
            if h0 & 0x08 != 0 { -IQ1S_DELTA } else { IQ1S_DELTA },
            if h0 & 0x80 != 0 { -IQ1S_DELTA } else { IQ1S_DELTA },
            if h1 & 0x08 != 0 { -IQ1S_DELTA } else { IQ1S_DELTA },
            if h1 & 0x80 != 0 { -IQ1S_DELTA } else { IQ1S_DELTA },
        ];
        for l in 0..4 {
            let dl = if l < 2 { dl1 } else { dl2 };
            let grid = IQ1S_GRID[idx[l]].to_le_bytes();
            for j in 0..8 {
                y[32 * ib + 8 * l + j] = dl * ((grid[j] as i8) as f32 + delta[l]);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn small_formats_by_hand() {
        // Q1_0: d = 1, bit set = +d, clear = -d
        let mut b = vec![0x00, 0x3c];
        b.extend([0b0000_0101u8; 16]);
        let mut y = [0f32; 128];
        q1_0(&b, &mut y);
        assert_eq!(&y[..4], &[1.0, -1.0, 1.0, -1.0]);
        // Q2_0: 0b11_10_01_00 = 2, 1, 0, -1 (low bits first)
        let mut b = vec![0x00, 0x3c];
        b.extend([0b1110_0100u8; 16]);
        let mut y = [0f32; 64];
        q2_0(&b, &mut y);
        assert_eq!(&y[..4], &[-1.0, 0.0, 1.0, 2.0]);
        // FP8 E4M3
        assert_eq!(f8_e4m3_value(0x38), 1.0);
        assert_eq!(f8_e4m3_value(0xc0), -2.0);
        assert_eq!(f8_e4m3_value(0x7e), 448.0);
        assert!(f8_e4m3_value(0x7f).is_nan());
        // E8M0 / 2: 127 -> 0.5
        assert_eq!(e8m0_half(127), 0.5);
        assert_eq!(ue4m3(0x38), 0.5);
    }
}
