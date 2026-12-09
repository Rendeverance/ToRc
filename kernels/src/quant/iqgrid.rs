//! iqgrid.rs - the grid IQ types (IQ2_XXS, IQ2_XS, IQ2_S and IQ3_XXS) read a block at a time for the vector passes
//! (x86mm::iqg_pass, neon::iqg_matmul). A block comes out as its 256 unsigned levels, one sign byte per eight weights
//! (bit j set: weight j of the eight is negative) and one integer scale per sixteen weights. With those, a block's dot
//! is the exact integer sum of scale x (signed level . activation) over its sixteen runs, the sum the portable kernels
//! in iq2_xxs.rs, iq2_xs.rs, iq2_s.rs and iq3_xxs.rs form; acc = fma(d x d8, sum, acc) and the final scale (1/8 for
//! the IQ2 types, 1/4 for IQ3_XXS) follow as they do there, so the bits are the same (parity tests).

use crate::quant::iq2s_grid::IQ2S_GRID;
use crate::quant::iq2xs_grid::IQ2XS_GRID;
use crate::quant::iq2xxs_grid::IQ2XXS_GRID;
use crate::quant::iq3xxs_grid::IQ3XXS_GRID;
use crate::quant::ksigns::KSIGNS_IQ2XS;
use crate::{IQ2_S_BLOCK, IQ2_XS_BLOCK, IQ2_XXS_BLOCK, IQ3_XXS_BLOCK};

/// ggml's type numbers for the four.
pub const GGML_IQ2_XXS: u32 = 16;
pub const GGML_IQ2_XS: u32 = 17;
pub const GGML_IQ3_XXS: u32 = 18;
pub const GGML_IQ2_S: u32 = 22;

/// Whether ty is one of the four.
#[inline(always)]
pub fn iqg_covers(ty: u32) -> bool {
    matches!(ty, 16 | 17 | 18 | 22)
}

/// The bytes of one block of type T.
#[inline(always)]
pub const fn iqg_block_bytes(t: u32) -> usize {
    match t {
        16 => IQ2_XXS_BLOCK,
        17 => IQ2_XS_BLOCK,
        18 => IQ3_XXS_BLOCK,
        _ => IQ2_S_BLOCK,
    }
}

/// The factor the whole dot is scaled by at the end: the grids hold 8x (IQ2) or 4x (IQ3_XXS) the weights.
#[inline(always)]
pub const fn iqg_final(t: u32) -> f32 {
    if t == 18 { 0.25 } else { 0.125 }
}

/// Block blk of type T into its levels (lv), sign bytes (sb) and the scale of each run of sixteen (sc).
#[inline(always)]
pub fn iqg_unpack<const T: u32>(blk: &[u8], lv: &mut [u8; 256], sb: &mut [u8; 32], sc: &mut [i16; 16]) {
    let word = |at: usize| u32::from_le_bytes([blk[at], blk[at + 1], blk[at + 2], blk[at + 3]]);
    match T {
        // IQ2_XXS: per 32 weights, four grid bytes then a word of four 7-bit sign codes and a 4-bit exponent
        16 => {
            for ib in 0..8 {
                let (a0, a1) = (word(2 + 8 * ib), word(6 + 8 * ib));
                let ls = (2 * (a1 >> 28) + 1) as i16;
                (sc[2 * ib], sc[2 * ib + 1]) = (ls, ls);
                for l in 0..4 {
                    let at = 32 * ib + 8 * l;
                    lv[at..at + 8].copy_from_slice(&IQ2XXS_GRID[((a0 >> (8 * l)) & 255) as usize].to_le_bytes());
                    sb[4 * ib + l] = KSIGNS_IQ2XS[((a1 >> (7 * l)) & 127) as usize];
                }
            }
        }
        // IQ2_XS: a u16 per eight weights (9 index bits, a 7-bit sign code), and a byte of two exponents per 32
        17 => {
            for ib in 0..8 {
                let s = blk[66 + ib];
                (sc[2 * ib], sc[2 * ib + 1]) = ((2 * (s & 15) + 1) as i16, (2 * (s >> 4) + 1) as i16);
                for l in 0..4 {
                    let at = 2 + 2 * (4 * ib + l);
                    let q2 = u16::from_le_bytes([blk[at], blk[at + 1]]) as usize;
                    let o = 32 * ib + 8 * l;
                    lv[o..o + 8].copy_from_slice(&IQ2XS_GRID[q2 & 511].to_le_bytes());
                    sb[4 * ib + l] = KSIGNS_IQ2XS[q2 >> 9];
                }
            }
        }
        // IQ3_XXS: 64 grid bytes of four levels each, then per 32 weights a word of four sign codes and an exponent
        18 => {
            for ib in 0..8 {
                let aux = word(66 + 4 * ib);
                let ls = (2 * (aux >> 28) + 1) as i16;
                (sc[2 * ib], sc[2 * ib + 1]) = (ls, ls);
                for l in 0..4 {
                    let (o, q) = (32 * ib + 8 * l, 2 + 8 * ib + 2 * l);
                    lv[o..o + 4].copy_from_slice(&IQ3XXS_GRID[blk[q] as usize].to_le_bytes());
                    lv[o + 4..o + 8].copy_from_slice(&IQ3XXS_GRID[blk[q + 1] as usize].to_le_bytes());
                    sb[4 * ib + l] = KSIGNS_IQ2XS[((aux >> (7 * l)) & 127) as usize];
                }
            }
        }
        // IQ2_S: 32 index bytes, their 32 sign bytes, 8 bytes of two top index bits each, 8 bytes of two exponents
        _ => {
            for ib in 0..8 {
                let (h, s) = (blk[66 + ib] as usize, blk[74 + ib]);
                (sc[2 * ib], sc[2 * ib + 1]) = ((1 + 2 * (s & 15)) as i16, (1 + 2 * (s >> 4)) as i16);
                for l in 0..4 {
                    let idx = blk[2 + 4 * ib + l] as usize | ((h << (8 - 2 * l)) & 0x300);
                    let o = 32 * ib + 8 * l;
                    lv[o..o + 8].copy_from_slice(&IQ2S_GRID[idx].to_le_bytes());
                    sb[4 * ib + l] = blk[34 + 4 * ib + l];
                }
            }
        }
    }
}

/// Test helper: a block of type t with every byte from next(), its fp16 scale kept finite and small.
#[cfg(test)]
pub(crate) fn iqg_test_block(t: u32, next: &mut impl FnMut() -> u64) -> Vec<u8> {
    let mut b: Vec<u8> = (0..iqg_block_bytes(t)).map(|_| next() as u8).collect();
    let h = (next() as u16 & 0x83ff) | ((((next() % 12) + 6) as u16) << 10);
    b[..2].copy_from_slice(&h.to_le_bytes());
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
        for t in [16u32, 17, 18, 22] {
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
                    _ => iqg_unpack::<22>(&blk, &mut lv, &mut sb, &mut sc),
                }
                let mut sum = 0i64;
                for e in 0..256 {
                    let neg = (sb[e / 8] >> (e % 8)) & 1 == 1;
                    let w = if neg { -(lv[e] as i64) } else { lv[e] as i64 };
                    sum += sc[e / 16] as i64 * w * xa.qs[e] as i64;
                }
                let d = crate::f16_to_f32(u16::from_le_bytes([blk[0], blk[1]])) * xa.d;
                let want = d.mul_add(sum as f32, 0.0) * iqg_final(t);
                let mut y = [0f32; 1];
                let k = std::slice::from_ref(xa);
                match t {
                    16 => crate::iq2xxs_matmul_scalar(&blk, blk.len(), 1, k, 1, &mut y, 1),
                    17 => crate::iq2xs_matmul_scalar(&blk, blk.len(), 1, k, 1, &mut y, 1),
                    18 => crate::iq3xxs_matmul_scalar(&blk, blk.len(), 1, k, 1, &mut y, 1),
                    _ => crate::iq2s_matmul_scalar(&blk, blk.len(), 1, k, 1, &mut y, 1),
                }
                assert_eq!(want.to_bits(), y[0].to_bits(), "type {t}");
            }
        }
    }
}
