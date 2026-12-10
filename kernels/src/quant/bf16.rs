//! bf16.rs - BF16 weight rows against Q8_K activations, for BF16 matrices that reach the shared row kernels (ISTA's
//! GSQ-RCO Qwen4 files keep attention K and V in BF16). Each weight widens exactly to f32, and its product with an
//! int8 activation is exact. A block's 256 products are summed in eight f32 lanes in a fixed order, the lanes are
//! added in a fixed tree, and the sum is scaled by the block's d, so the bits are the same on every CPU and for any
//! number of vectors.

use crate::BlockQ8K;

/// The bytes of 256 BF16 weights (one Q8_K block of columns).
pub const BF16_BLOCK: usize = 512;

/// One row (nb blocks of BF16_BLOCK bytes) against one vector's nb Q8_K blocks.
#[inline]
pub fn bf16_dot_q8k(w: &[u8], x: &[BlockQ8K]) -> f32 {
    let mut acc = 0f32;
    for (b, xb) in x.iter().enumerate() {
        let wb = &w[b * BF16_BLOCK..(b + 1) * BF16_BLOCK];
        let mut l = [0f32; 8];
        for j in (0..256).step_by(8) {
            for (k, lk) in l.iter_mut().enumerate() {
                let i = j + k;
                let wv = f32::from_bits((u16::from_le_bytes([wb[2 * i], wb[2 * i + 1]]) as u32) << 16);
                *lk += wv * xb.qs[i] as f32;
            }
        }
        let s = ((l[0] + l[4]) + (l[1] + l[5])) + ((l[2] + l[6]) + (l[3] + l[7]));
        acc += xb.d * s;
    }
    acc
}

/// Rows of BF16 weights against nv vectors (x is nv x nb blocks); vector v's outputs go to y[v * y_stride + r].
pub fn bf16_matmul_q8k(
    w: &[u8],
    row_bytes: usize,
    rows: usize,
    x: &[BlockQ8K],
    nv: usize,
    y: &mut [f32],
    y_stride: usize,
) {
    let nb = x.len() / nv.max(1);
    assert!(nv >= 1 && x.len() == nv * nb && row_bytes >= nb * BF16_BLOCK && w.len() >= rows * row_bytes);
    assert!(y.len() > (nv - 1) * y_stride + rows - 1);
    for r in 0..rows {
        let wr = &w[r * row_bytes..r * row_bytes + nb * BF16_BLOCK];
        for v in 0..nv {
            y[v * y_stride + r] = bf16_dot_q8k(wr, &x[v * nb..(v + 1) * nb]);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn block(seed: u32) -> BlockQ8K {
        let mut b = BlockQ8K::default();
        let mut s = seed;
        for q in b.qs.iter_mut() {
            s = s.wrapping_mul(1_103_515_245).wrapping_add(12345);
            *q = (((s >> 16) % 255) as i32 - 127) as i8;
        }
        b.d = 0.0123 + seed as f32 * 1e-4;
        b
    }

    /// Within f32 rounding of an f64 reference, and one vector at a time gives the same bits as several at once.
    #[test]
    fn bf16_rows_match_f64_and_vector_counts() {
        let (rows, nb, nv) = (5usize, 3usize, 4usize);
        let mut w = vec![0u8; rows * nb * BF16_BLOCK];
        let mut s = 7u32;
        for c in w.chunks_exact_mut(2) {
            s = s.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            let v = ((s >> 8) as f32 / 16_777_216.0 - 0.5) * 0.2;
            c.copy_from_slice(&((v.to_bits() >> 16) as u16).to_le_bytes());
        }
        let x: Vec<BlockQ8K> = (0..nv * nb).map(|i| block(i as u32 + 1)).collect();
        let mut y = vec![0f32; nv * rows];
        bf16_matmul_q8k(&w, nb * BF16_BLOCK, rows, &x, nv, &mut y, rows);
        for v in 0..nv {
            let mut y1 = vec![0f32; rows];
            bf16_matmul_q8k(&w, nb * BF16_BLOCK, rows, &x[v * nb..(v + 1) * nb], 1, &mut y1, rows);
            for r in 0..rows {
                assert_eq!(y1[r].to_bits(), y[v * rows + r].to_bits());
                let mut want = 0f64;
                for b in 0..nb {
                    let mut sb = 0f64;
                    for i in 0..256 {
                        let o = (r * nb + b) * BF16_BLOCK + 2 * i;
                        let wv = f32::from_bits((u16::from_le_bytes([w[o], w[o + 1]]) as u32) << 16);
                        sb += wv as f64 * x[v * nb + b].qs[i] as f64;
                    }
                    want += sb * x[v * nb + b].d as f64;
                }
                assert!(
                    (y[v * rows + r] as f64 - want).abs() <= 1e-5 * want.abs().max(1.0),
                    "{} v {}",
                    y[v * rows + r],
                    want
                );
            }
        }
    }
}
