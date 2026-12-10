//! iqgrid.rs - the grid IQ types (IQ2_XXS, IQ2_XS, IQ2_S, IQ3_XXS and IQ1_M) read a block at a time for the vector
//! passes (x86mm::iqg_pass, neon::iqg_matmul). A block comes out as its 256 unsigned levels, one sign byte per eight
//! weights (bit j set: weight j of the eight is negative) and one integer scale per sixteen weights. With those, a
//! block's dot is the exact integer sum of scale x (signed level . activation) over its sixteen runs, the sum the
//! portable kernels in iq2_xxs.rs, iq2_xs.rs, iq2_s.rs and iq3_xxs.rs form; acc = fma(d x d8, sum, acc) and the final
//! scale (1/8 for the IQ2 types, 1/4 for IQ3_XXS) follow as they do there, so the bits are the same (parity tests).
//!
//! IQ1_M (iq1_m.rs) fits the same form: its portable dot is sumi1 + sumi2 / 8, sumi1 the grid values (-1, 0, 1) and
//! sumi2 the sub-block's shift sign, each times the run's scale. One signed level per weight, 8 x grid + shift (so
//! -9..9), gives the integer 8 x sumi1 + sumi2 exactly, and 1/8 as the final factor gives the same bits: every one of
//! those sums is far below 2^24, so the float steps are exact, and scaling by a power of two commutes with the fma.

use crate::quant::iq1_m::IQ1_M_BLOCK;
use crate::quant::iq1s_grid::IQ1S_GRID;
use crate::quant::iq2s_grid::IQ2S_GRID;
use crate::quant::iq2xs_grid::IQ2XS_GRID;
use crate::quant::iq2xxs_grid::IQ2XXS_GRID;
use crate::quant::iq3xxs_grid::IQ3XXS_GRID;
use crate::quant::ksigns::KSIGNS_IQ2XS;
use crate::{IQ2_S_BLOCK, IQ2_XS_BLOCK, IQ2_XXS_BLOCK, IQ3_XXS_BLOCK};

/// ggml's type numbers for the five.
pub const GGML_IQ2_XXS: u32 = 16;
pub const GGML_IQ2_XS: u32 = 17;
pub const GGML_IQ3_XXS: u32 = 18;
pub const GGML_IQ2_S: u32 = 22;
pub const GGML_IQ1_M: u32 = 29;

/// Whether ty is one of the five.
#[inline(always)]
pub fn iqg_covers(ty: u32) -> bool {
    matches!(ty, 16 | 17 | 18 | 22 | 29)
}

/// Whether the engine takes these vector passes for ty: one of the five, with TORC_IQG=1. Off by default until
/// they have been measured on every model that reaches them; off, the portable kernels run, with the same bits.
#[inline(always)]
pub fn iqg_on(ty: u32) -> bool {
    static ON: std::sync::LazyLock<bool> = std::sync::LazyLock::new(|| crate::switches::on("TORC_IQG"));
    iqg_covers(ty) && *ON
}

/// The bytes of one block of type T.
#[inline(always)]
pub const fn iqg_block_bytes(t: u32) -> usize {
    match t {
        16 => IQ2_XXS_BLOCK,
        17 => IQ2_XS_BLOCK,
        18 => IQ3_XXS_BLOCK,
        29 => IQ1_M_BLOCK,
        _ => IQ2_S_BLOCK,
    }
}

/// The factor the whole dot is scaled by at the end: the grids hold 8x (IQ2) or 4x (IQ3_XXS) the weights, and IQ1_M's
/// levels are 8x its own (see the top of this file).
#[inline(always)]
pub const fn iqg_final(t: u32) -> f32 {
    if t == 18 { 0.25 } else { 0.125 }
}

/// The fp16 bits of block blk's scale: its first two bytes, or for IQ1_M the top nibbles of its four scale words.
#[inline(always)]
pub fn iqg_d<const T: u32>(blk: &[u8]) -> u16 {
    if T == 29 {
        let sc = |i: usize| u16::from_le_bytes([blk[48 + 2 * i], blk[49 + 2 * i]]);
        (sc(0) >> 12) | ((sc(1) >> 8) & 0x00f0) | ((sc(2) >> 4) & 0x0f00) | (sc(3) & 0xf000)
    } else {
        u16::from_le_bytes([blk[0], blk[1]])
    }
}

/// Group g (weights 32g .. 32g + 31) of block blk of type T: its 32 unsigned levels, its 32 sign bits (bit e set:
/// weight e is negative), and the scales of its two runs of sixteen. Small enough to stay in registers, so the
/// passes build each group where they use it.
#[inline(always)]
pub fn iqg_group<const T: u32>(blk: &[u8], g: usize) -> ([u8; 32], u32, [i16; 2]) {
    let word = |at: usize| u32::from_le_bytes([blk[at], blk[at + 1], blk[at + 2], blk[at + 3]]);
    let mut l = [0u8; 32];
    let mut s = 0u32;
    let sc;
    match T {
        // IQ2_XXS: per 32 weights, four grid bytes then a word of four 7-bit sign codes and a 4-bit exponent
        16 => {
            let (a0, a1) = (word(2 + 8 * g), word(6 + 8 * g));
            let ls = (2 * (a1 >> 28) + 1) as i16;
            sc = [ls, ls];
            for k in 0..4 {
                l[8 * k..8 * k + 8].copy_from_slice(&IQ2XXS_GRID[((a0 >> (8 * k)) & 255) as usize].to_le_bytes());
                s |= (KSIGNS_IQ2XS[((a1 >> (7 * k)) & 127) as usize] as u32) << (8 * k);
            }
        }
        // IQ2_XS: a u16 per eight weights (9 index bits, a 7-bit sign code), and a byte of two exponents per 32
        17 => {
            let e = blk[66 + g];
            sc = [(2 * (e & 15) + 1) as i16, (2 * (e >> 4) + 1) as i16];
            for k in 0..4 {
                let at = 2 + 2 * (4 * g + k);
                let q2 = u16::from_le_bytes([blk[at], blk[at + 1]]) as usize;
                l[8 * k..8 * k + 8].copy_from_slice(&IQ2XS_GRID[q2 & 511].to_le_bytes());
                s |= (KSIGNS_IQ2XS[q2 >> 9] as u32) << (8 * k);
            }
        }
        // IQ3_XXS: 64 grid bytes of four levels each, then per 32 weights a word of four sign codes and an exponent
        18 => {
            let aux = word(66 + 4 * g);
            let ls = (2 * (aux >> 28) + 1) as i16;
            sc = [ls, ls];
            for k in 0..4 {
                let q = 2 + 8 * g + 2 * k;
                l[8 * k..8 * k + 4].copy_from_slice(&IQ3XXS_GRID[blk[q] as usize].to_le_bytes());
                l[8 * k + 4..8 * k + 8].copy_from_slice(&IQ3XXS_GRID[blk[q + 1] as usize].to_le_bytes());
                s |= (KSIGNS_IQ2XS[((aux >> (7 * k)) & 127) as usize] as u32) << (8 * k);
            }
        }
        // IQ1_M: per 32 weights, four index bytes, two bytes of three more index bits and a shift sign per eight
        // weights, and two 3-bit scales (one per 16) in the scale words; the level is |8 x grid value + shift|, its
        // sign the sign
        29 => {
            let e = u16::from_le_bytes([blk[48 + 2 * (g / 2)], blk[49 + 2 * (g / 2)]]) >> (6 * (g % 2));
            sc = [(2 * (e & 7) + 1) as i16, (2 * ((e >> 3) & 7) + 1) as i16];
            // eight grid bytes (0, 1 or -1) at once: with a shift of +1 the levels are 1, 9 and 7, negative where the
            // value is -1; with -1 they are 1, 7 and 9, negative where it is 0 or -1
            const LO: u64 = 0x0101_0101_0101_0101;
            for k in 0..4 {
                let h = blk[32 + 2 * g + k / 2] as usize;
                let idx = blk[4 * g + k] as usize | ((h << (8 - 4 * (k % 2))) & 0x700);
                let v = IQ1S_GRID[idx];
                let neg = (v >> 7) & LO;
                let pos = v & LO & !neg;
                // all ones when the shift is -1; no branch (the shift bit is as good as random)
                let mm = 0u64.wrapping_sub(((h >> (3 + 4 * (k % 2))) & 1) as u64);
                let nz = pos | neg;
                l[8 * k..8 * k + 8].copy_from_slice(&(LO + 6 * nz + 2 * ((pos & !mm) | (neg & mm))).to_le_bytes());
                let sign = neg | (mm & LO & !nz);
                // bit j of the sign byte from byte j's low bit
                s |= ((sign.wrapping_mul(0x0102_0408_1020_4080) >> 56) as u32) << (8 * k);
            }
        }
        // IQ2_S: 32 index bytes, their 32 sign bytes, 8 bytes of two top index bits each, 8 bytes of two exponents
        _ => {
            let (h, e) = (blk[66 + g] as usize, blk[74 + g]);
            sc = [(1 + 2 * (e & 15)) as i16, (1 + 2 * (e >> 4)) as i16];
            for k in 0..4 {
                let idx = blk[2 + 4 * g + k] as usize | ((h << (8 - 2 * k)) & 0x300);
                l[8 * k..8 * k + 8].copy_from_slice(&IQ2S_GRID[idx].to_le_bytes());
            }
            s = word(34 + 4 * g);
        }
    }
    (l, s, sc)
}

/// IQ1_M group g as the vector passes take it: its four words of eight grid values (bytes 0, 1 or -1), the four
/// words of its shifts (each byte the shift of its eight weights, 1 or -1), and the scales of its two runs of sixteen.
/// The weight times eight is 8 x grid + shift, so a pass forms it in a register with two adds and needs no levels.
#[inline(always)]
pub fn iq1m_parts(blk: &[u8], g: usize) -> ([u64; 4], [u64; 4], [i16; 2]) {
    const ONES: u64 = 0x0101_0101_0101_0101;
    let e = u16::from_le_bytes([blk[48 + 2 * (g / 2)], blk[49 + 2 * (g / 2)]]) >> (6 * (g % 2));
    let sc = [(2 * (e & 7) + 1) as i16, (2 * ((e >> 3) & 7) + 1) as i16];
    let (mut gr, mut sh) = ([0u64; 4], [0u64; 4]);
    for k in 0..4 {
        let h = blk[32 + 2 * g + k / 2] as usize;
        gr[k] = IQ1S_GRID[blk[4 * g + k] as usize | ((h << (8 - 4 * (k % 2))) & 0x700)];
        // -1 in every byte (all ones) when the shift bit is set, else 1 in every byte
        sh[k] = if (h >> (3 + 4 * (k % 2))) & 1 == 1 { u64::MAX } else { ONES };
    }
    (gr, sh, sc)
}

/// Block blk of type T into its levels (lv), sign bytes (sb) and the scale of each run of sixteen (sc): iqg_group for
/// each of its eight groups.
#[inline(always)]
pub fn iqg_unpack<const T: u32>(blk: &[u8], lv: &mut [u8; 256], sb: &mut [u8; 32], sc: &mut [i16; 16]) {
    for g in 0..8 {
        let (l, s, c) = iqg_group::<T>(blk, g);
        lv[32 * g..32 * g + 32].copy_from_slice(&l);
        sb[4 * g..4 * g + 4].copy_from_slice(&s.to_le_bytes());
        (sc[2 * g], sc[2 * g + 1]) = (c[0], c[1]);
    }
}

/// Test helper: a block of type t with every byte from next(), its fp16 scale kept finite and small.
#[cfg(test)]
pub(crate) fn iqg_test_block(t: u32, next: &mut impl FnMut() -> u64) -> Vec<u8> {
    let mut b: Vec<u8> = (0..iqg_block_bytes(t)).map(|_| next() as u8).collect();
    let h = (next() as u16 & 0x83ff) | ((((next() % 12) + 6) as u16) << 10);
    if t == 29 {
        // IQ1_M: the scale's four nibbles are the top nibbles of the four scale words (bytes 49, 51, 53, 55)
        for i in 0..4 {
            b[49 + 2 * i] = (b[49 + 2 * i] & 0x0f) | ((((h >> (4 * i)) & 15) as u8) << 4);
        }
    } else {
        b[..2].copy_from_slice(&h.to_le_bytes());
    }
    b
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The unpacked block gives the portable kernels' exact integer sum against any activations, for each type.
    #[test]
    fn unpack_matches_portable_sum() {
        let mut s = 0x2545_f491_4f6c_dd1du64;
        let mut next = move || {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            s
        };
        for t in [16u32, 17, 18, 22, 29] {
            for _ in 0..50 {
                let blk = iqg_test_block(t, &mut next);
                let x: Vec<f32> = (0..256).map(|_| (next() >> 40) as f32 / (1u64 << 23) as f32 - 1.0).collect();
                let mut xq = crate::Q8::new(1);
                crate::q8k::quantize(&x, xq.view_mut());
                let xa = &xq.view().k[0];
                let (mut lv, mut sb, mut sc) = ([0u8; 256], [0u8; 32], [0i16; 16]);
                match t {
                    16 => iqg_unpack::<16>(&blk, &mut lv, &mut sb, &mut sc),
                    17 => iqg_unpack::<17>(&blk, &mut lv, &mut sb, &mut sc),
                    18 => iqg_unpack::<18>(&blk, &mut lv, &mut sb, &mut sc),
                    22 => iqg_unpack::<22>(&blk, &mut lv, &mut sb, &mut sc),
                    _ => iqg_unpack::<29>(&blk, &mut lv, &mut sb, &mut sc),
                }
                let mut sum = 0i64;
                for e in 0..256 {
                    let neg = (sb[e / 8] >> (e % 8)) & 1 == 1;
                    let w = if neg { -(lv[e] as i64) } else { lv[e] as i64 };
                    sum += sc[e / 16] as i64 * w * xa.qs[e] as i64;
                }
                let dh = if t == 29 { iqg_d::<29>(&blk) } else { iqg_d::<16>(&blk) };
                let d = crate::f16_to_f32(dh) * xa.d;
                let want = d.mul_add(sum as f32, 0.0) * iqg_final(t);
                let mut y = [0f32; 1];
                let k = std::slice::from_ref(xa);
                match t {
                    16 => crate::iq2xxs_matmul_scalar(&blk, blk.len(), 1, k, 1, &mut y, 1),
                    17 => crate::iq2xs_matmul_scalar(&blk, blk.len(), 1, k, 1, &mut y, 1),
                    18 => crate::iq3xxs_matmul_scalar(&blk, blk.len(), 1, k, 1, &mut y, 1),
                    22 => crate::iq2s_matmul_scalar(&blk, blk.len(), 1, k, 1, &mut y, 1),
                    _ => crate::iq1m_matmul_scalar(&blk, blk.len(), 1, k, 1, &mut y, 1),
                }
                assert_eq!(want.to_bits(), y[0].to_bits(), "type {t}");
            }
        }
    }

    /// Ignored: the unpacking alone, ns per block, each type. cargo test --release -p torc-kernels --lib bench_unpack
    /// -- --ignored --nocapture
    #[test]
    #[ignore]
    fn bench_unpack() {
        let mut s = 0x9e37_79b9_7f4a_7c15u64;
        let mut next = move || {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            s
        };
        for t in [16u32, 17, 18, 22, 29] {
            let blocks: Vec<Vec<u8>> = (0..64).map(|_| iqg_test_block(t, &mut next)).collect();
            let (mut lv, mut sb, mut sc) = ([0u8; 256], [0u8; 32], [0i16; 16]);
            let n = 200_000;
            let t0 = std::time::Instant::now();
            for i in 0..n {
                let b = &blocks[i % 64];
                match t {
                    16 => iqg_unpack::<16>(b, &mut lv, &mut sb, &mut sc),
                    17 => iqg_unpack::<17>(b, &mut lv, &mut sb, &mut sc),
                    18 => iqg_unpack::<18>(b, &mut lv, &mut sb, &mut sc),
                    22 => iqg_unpack::<22>(b, &mut lv, &mut sb, &mut sc),
                    _ => iqg_unpack::<29>(b, &mut lv, &mut sb, &mut sc),
                }
                std::hint::black_box((&lv, &sb, &sc));
            }
            println!("type {t}: unpack {:.1} ns a block", t0.elapsed().as_secs_f64() * 1e9 / n as f64);
        }
    }
}
