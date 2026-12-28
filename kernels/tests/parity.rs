//! parity - the native kernels against each other and against the types' definitions.
//!
//! Two properties, per weight type the kernels take:
//! - consistency: every path for a type (one vector or many, rows a pass, SMMLA, VNNI) gives the same bits for the
//!   same row and vector. The engine depends on this: a token's logits are the same whichever block it is read in.
//! - correctness: each product is within float rounding of an f64 product of the weights dequantised by ggml's
//!   definitions (quant::dequant) and the Q8_K activations (either of the block's two encodings: 256-blocks, d * qs,
//!   or 32-blocks, d32 * qs32).
//!
//! The Q8_K quantiser's native path against its scalar definition, bit for bit. The DeltaNet steps: tests/gdn32.rs.

use kernels::{Q8, Q8s, QK};

struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }
    /// roughly normal, from 4 uniforms
    fn normal(&mut self) -> f32 {
        (0..4).map(|_| (self.next() >> 40) as f32 / (1u64 << 24) as f32).sum::<f32>() - 2.0
    }
}

/// Activations with the awkward cases: outliers, an all-zero block, tiny values, exact half-steps.
fn activations(rng: &mut Rng, nb: usize) -> Vec<f32> {
    let mut x: Vec<f32> = (0..nb * QK).map(|_| rng.normal()).collect();
    if nb > 1 {
        x[QK..2 * QK].fill(0.0);
    }
    if nb > 2 {
        x[2 * QK + 5] = 300.0;
        x[2 * QK + 40] = -1e-30;
    }
    if nb > 3 {
        // values on exact half-steps of the scale (ties to even)
        for i in 0..QK {
            x[3 * QK + i] = (i as f32 % 64.0) - 31.5;
        }
        x[3 * QK] = 127.0;
    }
    x
}

fn quantized(rng: &mut Rng, nv: usize, nb: usize) -> Q8 {
    let mut xq = Q8::new(nv * nb);
    for v in 0..nv {
        kernels::q8k_quantize(&activations(rng, nb), xq.sub_mut(v * nb..(v + 1) * nb));
    }
    xq
}

/// (ggml type, block bytes, numbers a block, offsets of its fp16 fields): the types the row kernels take.
const TYPES: [(u32, usize, usize, &[usize]); 20] = [
    (2, 18, 32, &[0]),        // Q4_0
    (3, 20, 32, &[0, 2]),     // Q4_1
    (6, 22, 32, &[0]),        // Q5_0
    (7, 24, 32, &[0, 2]),     // Q5_1
    (8, 34, 32, &[0]),        // Q8_0
    (10, 84, 256, &[80, 82]), // Q2_K
    (11, 110, 256, &[108]),   // Q3_K
    (12, 144, 256, &[0, 2]),  // Q4_K
    (13, 176, 256, &[0, 2]),  // Q5_K
    (14, 210, 256, &[208]),   // Q6_K
    (16, 66, 256, &[0]),      // IQ2_XXS
    (17, 74, 256, &[0]),      // IQ2_XS
    (18, 98, 256, &[0]),      // IQ3_XXS
    (20, 18, 32, &[0]),       // IQ4_NL
    (21, 110, 256, &[0]),     // IQ3_S
    (22, 82, 256, &[0]),      // IQ2_S
    (23, 136, 256, &[0]),     // IQ4_XS
    (29, 56, 256, &[]),       // IQ1_M (its scale is four nibbles, set in weights)
    (42, 18, 64, &[0]),       // Q2_0
    (39, 17, 32, &[]),        // MXFP4 (its scale is one E8M0 byte, set in weights)
];

fn geometry(ty: u32) -> (usize, usize, &'static [usize]) {
    let t = TYPES.iter().find(|t| t.0 == ty).unwrap();
    (t.1, t.2, t.3)
}

/// `rows` rows of nb x 256 numbers of type ty: random bytes, every fp16 field a finite number of either sign over a
/// wide range (2^-11 .. 2^8).
fn weights(rng: &mut Rng, ty: u32, rows: usize, nb: usize) -> (Vec<u8>, usize) {
    let (bs, qk, f16s) = geometry(ty);
    let rb = nb * QK / qk * bs;
    let mut w = vec![0u8; rows * rb];
    for b in w.iter_mut() {
        *b = rng.next() as u8;
    }
    for blk in w.chunks_exact_mut(bs) {
        for &o in f16s {
            let h = (rng.next() as u16 & 0x83ff) | ((((rng.next() % 20) + 4) as u16) << 10);
            blk[o..o + 2].copy_from_slice(&h.to_le_bytes());
        }
        if ty == 39 {
            // an E8M0 scale over the same range, 2^-11 .. 2^8
            blk[0] = (117 + rng.next() % 20) as u8;
        }
        if ty == 29 {
            // IQ1_M has no fp16 field: its scale's exponent is four nibbles of the block's last bytes, two of them
            // here. Same range as the f16 fields above.
            let e = ((rng.next() % 20) + 4) as u8;
            blk[53] = (blk[53] & 0x3f) | ((e & 3) << 6);
            blk[55] = (blk[55] & 0x0f) | ((e >> 2) << 4);
        }
    }
    (w, rb)
}

/// The f64 products of every row with every vector under each activation encoding, and the sum of |w x| (the scale
/// of the rounding a product may carry): y[v * rows + r].
fn reference(ty: u32, w: &[u8], rb: usize, rows: usize, xq: Q8s, nv: usize) -> (Vec<[f64; 2]>, Vec<f64>) {
    let nb = xq.len() / nv;
    let n = nb * QK;
    let mut wf = vec![0f32; n];
    let (mut out, mut mag) = (vec![[0f64; 2]; nv * rows], vec![0f64; nv * rows]);
    for r in 0..rows {
        assert!(kernels::dequant::dequantize(ty, &w[r * rb..(r + 1) * rb], &mut wf), "type {ty}");
        for v in 0..nv {
            let (mut a, mut b, mut m) = (0f64, 0f64, 0f64);
            for (i, &wi) in wf.iter().enumerate() {
                let (blk, g) = (&xq.k[v * nb + i / QK], &xq.g[v * nb + i / QK]);
                let j = i % QK;
                let x256 = blk.d as f64 * blk.qs[j] as f64;
                let x32 = g.d[j / 32] as f64 * g.qs[j] as f64;
                a += wi as f64 * x256;
                b += wi as f64 * x32;
                m += (wi as f64 * x256).abs().max((wi as f64 * x32).abs());
            }
            out[v * rows + r] = [a, b];
            mag[v * rows + r] = m;
        }
    }
    (out, mag)
}

fn assert_close(ty: u32, what: &str, got: &[f32], want: &[[f64; 2]], mag: &[f64]) {
    for (i, (&g, (w, &m))) in got.iter().zip(want.iter().zip(mag)).enumerate() {
        let tol = 1e-4 * m + 1e-30;
        let ok = w.iter().any(|&w| (g as f64 - w).abs() <= tol);
        assert!(ok, "type {ty} {what}: product {i} = {g}, want {} or {} (tolerance {tol})", w[0], w[1]);
    }
}

fn bits(v: &[f32]) -> Vec<u32> {
    v.iter().map(|x| x.to_bits()).collect()
}

/// Rows against nv vectors by the type's multi-vector row kernel, y[v * rows + r].
#[cfg(target_arch = "aarch64")]
fn matmul(ty: u32, w: &[u8], rb: usize, rows: usize, xq: Q8s, nv: usize) -> Vec<f32> {
    use kernels::neon;
    let mut y = vec![0f32; nv * rows];
    if is_portable(ty) {
        portable(ty, w, rb, rows, xq, nv, &mut y);
        return y;
    }
    let p = y.as_mut_ptr();
    // SAFETY: FEAT_DotProd checked by the caller; y holds nv x rows; the kernels assert the slice sizes
    unsafe {
        match ty {
            2 => neon::q4_0_matmul(w, rb, rows, xq.g, nv, p, rows),
            3 => neon::q4_1_matmul(w, rb, rows, xq.g, nv, p, rows),
            6 => neon::q5_0_matmul(w, rb, rows, xq.g, nv, p, rows),
            7 => neon::dm_matmul(true, w, rb, rows, xq.g, nv, p, rows),
            8 => neon::q8_0_matmul(w, rb, rows, xq.g, nv, p, rows),
            11 => neon::q3k_matmul(w, rb, rows, xq.k, nv, p, rows),
            12 => neon::q45k_matmul(false, w, rb, rows, xq.k, nv, p, rows),
            13 => neon::q45k_matmul(true, w, rb, rows, xq.k, nv, p, rows),
            14 => neon::q6k_matmul(w, rb, rows, xq.k, nv, p, rows),
            20 => neon::iq4nl_matmul(w, rb, rows, xq.g, nv, p, rows),
            39 => neon::mxfp4_matmul(w, rb, rows, xq.g, nv, p, rows),
            21 => neon::iq3s_matmul(w, rb, rows, xq.k, nv, p, rows),
            23 => neon::iq4xs_matmul(w, rb, rows, xq.k, nv, p, rows),
            16 | 17 | 18 | 22 | 29 => neon::iqg_matmul(ty, w, rb, rows, xq.k, nv, p, rows),
            _ => unreachable!(),
        }
    }
    y
}

#[cfg(all(target_arch = "x86_64", target_feature = "avx2", target_feature = "fma", target_feature = "f16c"))]
fn matmul(ty: u32, w: &[u8], rb: usize, rows: usize, xq: Q8s, nv: usize) -> Vec<f32> {
    let mut y = vec![0f32; nv * rows];
    if is_portable(ty) {
        portable(ty, w, rb, rows, xq, nv, &mut y);
        return y;
    }
    // SAFETY: AVX2, FMA and F16C are the build's target; y holds nv x rows; the kernels assert the slice sizes
    unsafe {
        if ty == 2 {
            kernels::x86::q4_0_dot_multi(w, rb, rows, xq.g, nv, y.as_mut_ptr(), rows);
        } else {
            kernels::x86mm::matmul(ty, w, rb, rows, xq, nv, y.as_mut_ptr(), rows);
        }
    }
    y
}

/// The types with no vector kernel on any CPU go through this crate's portable ones here, as the engine routes them
/// in model/src/layers/moe.rs::native_multi.
#[cfg(any(
    target_arch = "aarch64",
    all(target_arch = "x86_64", target_feature = "avx2", target_feature = "fma", target_feature = "f16c")
))]
fn is_portable(ty: u32) -> bool {
    matches!(ty, 10 | 42)
}

#[cfg(any(
    target_arch = "aarch64",
    all(target_arch = "x86_64", target_feature = "avx2", target_feature = "fma", target_feature = "f16c")
))]
fn portable(ty: u32, w: &[u8], rb: usize, rows: usize, xq: Q8s, nv: usize, y: &mut [f32]) {
    match ty {
        10 => kernels::q2k_matmul_scalar(w, rb, rows, xq.k, nv, y, rows),
        16 => kernels::iq2xxs_matmul_scalar(w, rb, rows, xq.k, nv, y, rows),
        17 => kernels::iq2xs_matmul_scalar(w, rb, rows, xq.k, nv, y, rows),
        18 => kernels::iq3xxs_matmul_scalar(w, rb, rows, xq.k, nv, y, rows),
        22 => kernels::iq2s_matmul_scalar(w, rb, rows, xq.k, nv, y, rows),
        29 => kernels::iq1m_matmul_scalar(w, rb, rows, xq.k, nv, y, rows),
        // Q2_0's blocks are 64 wide, so its activations are the 32-wide groups, as in the model's dispatch.
        _ => kernels::q2_0_matmul_scalar(w, rb, rows, xq.g, nv, y, rows),
    }
}

fn native() -> bool {
    #[cfg(target_arch = "aarch64")]
    return std::arch::is_aarch64_feature_detected!("dotprod");
    #[cfg(all(target_arch = "x86_64", target_feature = "avx2", target_feature = "fma", target_feature = "f16c"))]
    return true;
    #[allow(unreachable_code)]
    false
}

/// Every type: the multi-vector kernel over nv vectors gives each vector the bits of the same kernel over that
/// vector alone, and every product is within rounding of the f64 reference.
#[cfg(any(
    target_arch = "aarch64",
    all(target_arch = "x86_64", target_feature = "avx2", target_feature = "fma", target_feature = "f16c")
))]
#[test]
fn multi_vector_consistent_and_correct() {
    if !native() {
        return;
    }
    let mut rng = Rng(0x9e3779b97f4a7c15);
    for &(ty, ..) in &TYPES {
        for (nb, rows) in [(1usize, 7usize), (3, 64), (8, 33)] {
            let (w, rb) = weights(&mut rng, ty, rows, nb);
            for nv in [1usize, 2, 3, 4, 5, 8, 9, 16, 17, 32, 33] {
                let xq = quantized(&mut rng, nv, nb);
                let all = matmul(ty, &w, rb, rows, xq.view(), nv);
                let (want, mag) = reference(ty, &w, rb, rows, xq.view(), nv);
                assert_close(ty, &format!("nb {nb} rows {rows} nv {nv}"), &all, &want, &mag);
                for v in 0..nv {
                    let one = matmul(ty, &w, rb, rows, xq.sub(v * nb..(v + 1) * nb), 1);
                    assert_eq!(
                        bits(&all[v * rows..(v + 1) * rows]),
                        bits(&one),
                        "type {ty} nb {nb} rows {rows}: vector {v} of {nv} differs from it alone"
                    );
                }
            }
        }
    }
}

/// The grid IQ types (IQ2_XXS, IQ2_XS, IQ3_XXS, IQ2_S): the vector kernel gives exactly the portable kernel's bits,
/// for one vector and for many.
#[cfg(any(
    target_arch = "aarch64",
    all(target_arch = "x86_64", target_feature = "avx2", target_feature = "fma", target_feature = "f16c")
))]
#[test]
fn iq_grid_vector_matches_portable() {
    if !native() {
        return;
    }
    let mut rng = Rng(0x51ed_270b_9a3c_4e1f);
    for ty in [16u32, 17, 18, 22, 29] {
        for (nb, rows) in [(1usize, 7usize), (3, 64), (8, 33)] {
            let (w, rb) = weights(&mut rng, ty, rows, nb);
            for nv in [1usize, 2, 3, 4, 5, 8, 9, 17] {
                let xq = quantized(&mut rng, nv, nb);
                let fast = matmul(ty, &w, rb, rows, xq.view(), nv);
                let mut slow = vec![0f32; nv * rows];
                portable(ty, &w, rb, rows, xq.view(), nv, &mut slow);
                assert_eq!(bits(&fast), bits(&slow), "type {ty} nb {nb} rows {rows} nv {nv}");
            }
        }
    }
}

/// ARM with I8MM: the SMMLA grid IQ rows (gemm_iqg, vectors packed by pack_q6) give the portable kernels' bits, every
/// type, odd vector counts included; for IQ3_S (21) and IQ4_XS (23), iq3s_matmul's and iq4xs_matmul's bits (themselves
/// checked against the reference).
#[cfg(target_arch = "aarch64")]
#[test]
fn gemm_iqg_matches_portable() {
    if !native() || !std::arch::is_aarch64_feature_detected!("i8mm") {
        return;
    }
    use kernels::neon;
    let mut rng = Rng(0x9e11_4c2b_07d3_51a8);
    for ty in [16u32, 17, 18, 22, 29, 21, 23] {
        for (nb, rows) in [(1usize, 4usize), (2, 20), (3, 64), (8, 36), (18, 8)] {
            let (w, rb) = weights(&mut rng, ty, rows, nb);
            for nv in [1usize, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 16, 17, 40] {
                let xq = quantized(&mut rng, nv, nb);
                let mut slow = vec![0f32; nv * rows];
                if ty == 21 {
                    // SAFETY: DotProd (native); the kernel asserts the sizes; slow holds nv x rows
                    unsafe { neon::iq3s_matmul(&w, rb, rows, &xq.k, nv, slow.as_mut_ptr(), rows) };
                } else if ty == 23 {
                    // SAFETY: as above
                    unsafe { neon::iq4xs_matmul(&w, rb, rows, &xq.k, nv, slow.as_mut_ptr(), rows) };
                } else {
                    portable(ty, &w, rb, rows, xq.view(), nv, &mut slow);
                }
                let mut pk = vec![neon::PackedQ6::default(); neon::pack_q6_len(nv, nb)];
                neon::pack_q6(&xq.k, nv, &mut pk);
                let mut y = vec![0f32; nv * rows];
                // SAFETY: I8MM checked; rows a multiple of 4; pk is pack_q6 of xq; y holds nv x rows
                unsafe { neon::gemm_iqg(ty, &w, rb, rows, &pk, nv, nb, y.as_mut_ptr(), rows) };
                assert_eq!(bits(&y), bits(&slow), "gemm_iqg type {ty} nb {nb} rows {rows} nv {nv}");
            }
        }
    }
}

/// IQ3_S laid out as nibbles (iq3s_lay4) through iq3s_lay_matmul gives iq3s_matmul's bits, for 1-3 vectors.
#[cfg(target_arch = "aarch64")]
#[test]
fn iq3s_lay_matches_iq3s() {
    if !native() {
        return;
    }
    use kernels::neon;
    let mut rng = Rng(0x3a5c_0d1e_9f27_4b86);
    let lb = neon::IQ3S_LAY_BLOCK;
    for (nb, rows) in [(1usize, 4usize), (2, 20), (3, 8), (8, 36), (18, 8)] {
        let (w, rb) = weights(&mut rng, 21, rows, nb);
        let mut lay = vec![0u8; rows * nb * lb];
        for (q, o) in lay.chunks_mut(4 * nb * lb).enumerate() {
            neon::iq3s_lay4(&w[4 * q * rb..], rb, nb, o);
        }
        for nv in 1..=3usize {
            let xq = quantized(&mut rng, nv, nb);
            let (mut want, mut y) = (vec![0f32; nv * rows], vec![0f32; nv * rows]);
            // SAFETY: DotProd (native); the kernels assert the sizes; both outputs hold nv x rows
            unsafe {
                neon::iq3s_matmul(&w, rb, rows, &xq.k, nv, want.as_mut_ptr(), rows);
                neon::iq3s_lay_matmul(&lay, rows, &xq.k, nv, y.as_mut_ptr(), rows);
            }
            assert_eq!(bits(&y), bits(&want), "iq3s_lay nb {nb} rows {rows} nv {nv}");
        }
        // and through SMMLA (gemm_iq3s_lay) against gemm_iqg over the source rows, odd vector counts included
        if std::arch::is_aarch64_feature_detected!("i8mm") {
            for nv in [2usize, 3, 4, 5, 7, 9, 11, 16, 17] {
                let xq = quantized(&mut rng, nv, nb);
                let mut pk = vec![neon::PackedQ6::default(); neon::pack_q6_len(nv, nb)];
                neon::pack_q6(&xq.k, nv, &mut pk);
                let (mut want, mut y) = (vec![0f32; nv * rows], vec![0f32; nv * rows]);
                // SAFETY: I8MM checked; rows a multiple of 4; pk packs xq; both outputs hold nv x rows
                unsafe {
                    neon::gemm_iqg(21, &w, rb, rows, &pk, nv, nb, want.as_mut_ptr(), rows);
                    neon::gemm_iq3s_lay(&lay, rows, &pk, nv, nb, y.as_mut_ptr(), rows);
                }
                assert_eq!(bits(&y), bits(&want), "gemm_iq3s_lay nb {nb} rows {rows} nv {nv}");
            }
        }
    }
}

/// IQ3_XXS laid out as nibbles (iq3xxs_lay4) through iq3xxs_lay_matmul gives iqg_matmul's bits for 1-3 vectors, and
/// through gemm_iq3xxs_lay gemm_iqg's.
#[cfg(target_arch = "aarch64")]
#[test]
fn iq3xxs_lay_matches_iqg() {
    if !native() {
        return;
    }
    use kernels::neon;
    let mut rng = Rng(0x18_3c5d_7e9f_0a1b);
    let lb = neon::IQ3S_LAY_BLOCK;
    for (nb, rows) in [(1usize, 4usize), (2, 20), (3, 8), (8, 36), (18, 8)] {
        let (w, rb) = weights(&mut rng, 18, rows, nb);
        let mut lay = vec![0u8; rows * nb * lb];
        for (q, o) in lay.chunks_mut(4 * nb * lb).enumerate() {
            neon::iq3xxs_lay4(&w[4 * q * rb..], rb, nb, o);
        }
        for nv in 1..=3usize {
            let xq = quantized(&mut rng, nv, nb);
            let (mut want, mut y) = (vec![0f32; nv * rows], vec![0f32; nv * rows]);
            // SAFETY: DotProd (native); the kernels assert the sizes; both outputs hold nv x rows
            unsafe {
                neon::iqg_matmul(18, &w, rb, rows, &xq.k, nv, want.as_mut_ptr(), rows);
                neon::iq3xxs_lay_matmul(&lay, rows, &xq.k, nv, y.as_mut_ptr(), rows);
            }
            assert_eq!(bits(&y), bits(&want), "iq3xxs_lay nb {nb} rows {rows} nv {nv}");
        }
        if std::arch::is_aarch64_feature_detected!("i8mm") {
            for nv in [2usize, 3, 4, 5, 7, 9, 11, 16, 17] {
                let xq = quantized(&mut rng, nv, nb);
                let mut pk = vec![neon::PackedQ6::default(); neon::pack_q6_len(nv, nb)];
                neon::pack_q6(&xq.k, nv, &mut pk);
                let (mut want, mut y) = (vec![0f32; nv * rows], vec![0f32; nv * rows]);
                // SAFETY: I8MM checked; rows a multiple of 4; pk packs xq; both outputs hold nv x rows
                unsafe {
                    neon::gemm_iqg(18, &w, rb, rows, &pk, nv, nb, want.as_mut_ptr(), rows);
                    neon::gemm_iq3xxs_lay(&lay, rows, &pk, nv, nb, y.as_mut_ptr(), rows);
                }
                assert_eq!(bits(&y), bits(&want), "gemm_iq3xxs_lay nb {nb} rows {rows} nv {nv}");
            }
        }
    }
}

/// The other grid types laid out as nibbles (iq2_lay4) through iq2_lay_matmul give iqg_matmul's bits for 1-3 vectors,
/// and through gemm_iq2_lay gemm_iqg's.
#[cfg(target_arch = "aarch64")]
#[test]
fn iq2_lay_matches_iqg() {
    if !native() {
        return;
    }
    use kernels::neon;
    let mut rng = Rng(0x22_1d7a_40e6_93b5);
    let lb = neon::IQ2_LAY_BLOCK;
    for (nb, rows) in [(1usize, 4usize), (2, 20), (3, 8), (8, 36), (18, 8)] {
        for ty in [16u32, 17, 22, 29] {
            let (w, rb) = weights(&mut rng, ty, rows, nb);
            let mut lay = vec![0u8; rows * nb * lb];
            for (q, o) in lay.chunks_mut(4 * nb * lb).enumerate() {
                let src = &w[4 * q * rb..];
                match ty {
                    16 => neon::iq2_lay4::<16>(src, rb, nb, o),
                    17 => neon::iq2_lay4::<17>(src, rb, nb, o),
                    22 => neon::iq2_lay4::<22>(src, rb, nb, o),
                    _ => neon::iq2_lay4::<29>(src, rb, nb, o),
                }
            }
            for nv in [1usize, 2, 3, 4, 5, 7, 9, 11, 16, 17] {
                let xq = quantized(&mut rng, nv, nb);
                let (mut want, mut y) = (vec![0f32; nv * rows], vec![0f32; nv * rows]);
                // SAFETY: DotProd (native); the kernels assert the sizes; both outputs hold nv x rows
                unsafe { neon::iqg_matmul(ty, &w, rb, rows, &xq.k, nv, want.as_mut_ptr(), rows) };
                if nv <= 3 {
                    // SAFETY: as above
                    unsafe { neon::iq2_lay_matmul(ty, &lay, rows, &xq.k, nv, y.as_mut_ptr(), rows) };
                    assert_eq!(bits(&y), bits(&want), "iq2_lay type {ty} nb {nb} rows {rows} nv {nv}");
                }
                if std::arch::is_aarch64_feature_detected!("i8mm") {
                    let mut pk = vec![neon::PackedQ6::default(); neon::pack_q6_len(nv, nb)];
                    neon::pack_q6(&xq.k, nv, &mut pk);
                    // SAFETY: I8MM checked; rows a multiple of 4; pk packs xq
                    unsafe { neon::gemm_iq2_lay(ty, &lay, rows, &pk, nv, nb, y.as_mut_ptr(), rows) };
                    assert_eq!(bits(&y), bits(&want), "gemm_iq2_lay type {ty} nb {nb} rows {rows} nv {nv}");
                }
            }
        }
    }
}

/// The correctness check has teeth: Q4_0 products against the IQ4_NL reading of the same bytes (the same block
/// layout, other values) must fail it.
#[cfg(any(
    target_arch = "aarch64",
    all(target_arch = "x86_64", target_feature = "avx2", target_feature = "fma", target_feature = "f16c")
))]
#[test]
fn reference_rejects_a_wrong_decoding() {
    if !native() {
        return;
    }
    let mut rng = Rng(83);
    let (w, rb) = weights(&mut rng, 2, 16, 2);
    let xq = quantized(&mut rng, 2, 2);
    let got = matmul(2, &w, rb, 16, xq.view(), 2);
    let (want, mag) = reference(20, &w, rb, 16, xq.view(), 2);
    let r = std::panic::catch_unwind(|| assert_close(2, "wrong decoding", &got, &want, &mag));
    assert!(r.is_err(), "Q4_0 products passed against IQ4_NL's values");
}

/// ARM: the single-vector row kernels give the multi-vector kernel's bits over one vector.
#[cfg(target_arch = "aarch64")]
#[test]
fn neon_single_vector_kernels_match() {
    if !native() {
        return;
    }
    use kernels::neon;
    let mut rng = Rng(43);
    for nb in [2usize, 8] {
        let xq = quantized(&mut rng, 1, nb);
        for rows in [1usize, 4, 7, 64, 641] {
            for ty in [2u32, 3, 8, 14, 20] {
                let (w, rb) = weights(&mut rng, ty, rows, nb);
                let want = bits(&matmul(ty, &w, rb, rows, xq.view(), 1));
                let mut got: Vec<(String, Vec<f32>)> = Vec::new();
                let mut run = |name: String, f: &dyn Fn(&mut [f32])| {
                    let mut y = vec![0f32; rows];
                    f(&mut y);
                    got.push((name, y));
                };
                // SAFETY: FEAT_DotProd checked; the kernels assert the sizes
                unsafe {
                    match ty {
                        2 => {
                            run("q4_0_dot_rows".into(), &|y| neon::q4_0_dot_rows(&w, rb, rows, &xq.g, y));
                            run("q4_0_dot_rows1".into(), &|y| neon::q4_0_dot_rows1(&w, rb, rows, &xq.g, y));
                            for (r, pf) in [(1usize, 0usize), (2, 0), (2, 2), (4, 1), (4, 2)] {
                                run(format!("q4_0_dot_rows_var r {r} pf {pf}"), &|y| {
                                    neon::q4_0_dot_rows_var(&w, rb, rows, &xq.g, y, r, pf)
                                });
                            }
                        }
                        3 => run("q4_1_dot_rows".into(), &|y| neon::q4_1_dot_rows(&w, rb, rows, &xq.g, y)),
                        8 => run("q8_0_dot_rows".into(), &|y| neon::q8_0_dot_rows(&w, rb, rows, &xq.g, y)),
                        14 => run("q6k_dot_rows".into(), &|y| neon::q6k_dot_rows(&w, rb, rows, &xq.k, y)),
                        _ => run("iq4nl_dot_rows".into(), &|y| neon::iq4nl_dot_rows(&w, rb, rows, &xq.g, y)),
                    }
                }
                for (name, y) in got {
                    assert_eq!(bits(&y), want, "{name}: nb {nb} rows {rows}");
                }
            }
        }
    }
}

/// ARM with I8MM: the SMMLA Q4_0 rows over many vectors give each vector the multi-vector kernel's bits.
#[cfg(target_arch = "aarch64")]
#[test]
fn neon_mm_q4_0_matches() {
    if !native() || !std::arch::is_aarch64_feature_detected!("i8mm") {
        return;
    }
    let mut rng = Rng(59);
    for (nb, rows) in [(2usize, 64usize), (8, 130)] {
        if nb > kernels::neon_mm::MAX_NB {
            continue;
        }
        let (w, rb) = weights(&mut rng, 2, rows, nb);
        for nv in [4usize, 5, 8, 15, 16] {
            let xq = quantized(&mut rng, nv, nb);
            let want = bits(&matmul(2, &w, rb, rows, xq.view(), nv));
            let mut y = vec![0f32; nv * rows];
            // SAFETY: I8MM and DotProd checked; y holds nv x rows
            unsafe { kernels::neon_mm::q4_0_rows_multi(&w, rb, rows, &xq.g, nv, y.as_mut_ptr(), rows) };
            assert_eq!(bits(&y), want, "nb {nb} rows {rows} nv {nv}");
        }
    }
}

/// ARM with I8MM: the SMMLA Q4_K / Q5_K rows (gemm_q45k) over many vectors give each vector the multi-vector
/// kernel's bits.
#[cfg(target_arch = "aarch64")]
#[test]
fn gemm_q45k_matches() {
    if !native() || !std::arch::is_aarch64_feature_detected!("i8mm") {
        return;
    }
    let mut rng = Rng(61);
    for ty in [12u32, 13] {
        for (nb, rows) in [(1usize, 4usize), (2, 20), (3, 64), (8, 36), (18, 8)] {
            let (w, rb) = weights(&mut rng, ty, rows, nb);
            for nv in [1usize, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 16, 17] {
                let xq = quantized(&mut rng, nv, nb);
                let want = bits(&matmul(ty, &w, rb, rows, xq.view(), nv));
                let mut pk = vec![kernels::neon::PackedK::default(); kernels::neon::pack_k_len(nv, nb)];
                kernels::neon::pack_k(&xq.k, nv, &mut pk);
                // with room left between the vectors' outputs that nothing may write to
                let ys = rows + 3;
                let mut y = vec![7f32; nv * ys];
                // SAFETY: I8MM checked; rows a multiple of 4; y holds nv x ys
                unsafe { kernels::neon::gemm_q45k(ty == 13, &w, rb, rows, &pk, nv, nb, y.as_mut_ptr(), ys) };
                for (v, y) in y.chunks_exact(ys).enumerate() {
                    let at = v * rows..(v + 1) * rows;
                    assert_eq!(bits(&y[..rows]), want[at], "type {ty} nb {nb} rows {rows} nv {nv} v {v}");
                    assert_eq!(y[rows..], [7.0; 3], "type {ty} nb {nb} rows {rows} nv {nv} v {v}");
                }
            }
        }
    }
}

/// q45k_lay4 + gemm_q45k_lay: the same bits as the reference (and so as gemm_q45k), every number of pairs a pass takes,
/// odd vector counts, sums at their limits.
#[cfg(target_arch = "aarch64")]
#[test]
fn gemm_q45k_lay_matches() {
    if !native() || !std::arch::is_aarch64_feature_detected!("i8mm") {
        return;
    }
    let mut rng = Rng(67);
    for ty in [12u32, 13] {
        let five = ty == 13;
        for (nb, rows) in [(1usize, 4usize), (2, 20), (3, 64), (8, 36), (18, 8)] {
            let (w, rb) = weights(&mut rng, ty, rows, nb);
            let quad = nb * kernels::neon::q45k_lay_bytes(five);
            let mut lay = vec![0u8; rows / 4 * quad];
            for r in (0..rows).step_by(4) {
                kernels::neon::q45k_lay4(five, &w[r * rb..], rb, nb, &mut lay[r / 4 * quad..(r / 4 + 1) * quad]);
            }
            for nv in [1usize, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 16, 17, 40] {
                let mut xq = quantized(&mut rng, nv, nb);
                if nv > 1 {
                    // the largest activation sums there are, of either sign: a block of one value
                    kernels::q8k_quantize(&vec![1.0; nb * QK], xq.sub_mut(0..nb));
                    kernels::q8k_quantize(&vec![-1.0; nb * QK], xq.sub_mut(nb..2 * nb));
                }
                let want = bits(&matmul(ty, &w, rb, rows, xq.view(), nv));
                let mut pk = vec![kernels::neon::PackedK::default(); kernels::neon::pack_k_len(nv, nb)];
                kernels::neon::pack_k(&xq.k, nv, &mut pk);
                let mut y = vec![0f32; nv * rows];
                // SAFETY: I8MM checked; rows a multiple of 4; lay holds rows / 4 quads; y holds nv x rows
                unsafe { kernels::neon::gemm_q45k_lay(five, &lay, rows, &pk, nv, nb, y.as_mut_ptr(), rows) };
                assert_eq!(bits(&y), want, "type {ty} nb {nb} rows {rows} nv {nv}");
                if nv <= 3 {
                    let mut y1 = vec![0f32; nv * rows];
                    // SAFETY: DotProd (native); as above
                    unsafe { kernels::neon::q45k_lay_matmul(five, &lay, rows, &xq.k, nv, y1.as_mut_ptr(), rows) };
                    assert_eq!(bits(&y1), want, "lay_matmul type {ty} nb {nb} rows {rows} nv {nv}");
                }
            }
        }
    }
}

/// q6_lay4 + gemm_q6_lay / q6_lay_matmul: the same bits as q6k_matmul (and so as gemm_q6k), 4-row and 8-row
/// passes, panels, odd vector counts.
#[cfg(target_arch = "aarch64")]
#[test]
fn gemm_q6_lay_matches() {
    if !native() || !std::arch::is_aarch64_feature_detected!("i8mm") {
        return;
    }
    use kernels::neon;
    let mut rng = Rng(71);
    for (nb, rows) in [(1usize, 4usize), (2, 20), (3, 64), (8, 36), (18, 8)] {
        let (w, rb) = weights(&mut rng, 14, rows, nb);
        let quad = nb * neon::Q6_LAY_BYTES;
        let mut lay = vec![0u8; rows / 4 * quad];
        for r in (0..rows).step_by(4) {
            neon::q6_lay4(&w[r * rb..], rb, nb, &mut lay[r / 4 * quad..(r / 4 + 1) * quad]);
        }
        for nv in [1usize, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 16, 17, 40] {
            let xq = quantized(&mut rng, nv, nb);
            let want = bits(&matmul(14, &w, rb, rows, xq.view(), nv));
            let mut pk = vec![neon::PackedQ6::default(); neon::pack_q6_len(nv, nb)];
            neon::pack_q6(&xq.k, nv, &mut pk);
            let mut y = vec![0f32; nv * rows];
            // SAFETY: I8MM checked; rows a multiple of 4; lay holds rows / 4 quads; y holds nv x rows
            unsafe { neon::gemm_q6_lay(&lay, rows, &pk, nv, nb, y.as_mut_ptr(), rows) };
            assert_eq!(bits(&y), want, "q6 lay nb {nb} rows {rows} nv {nv}");
            let mut y6 = vec![0f32; nv * rows];
            // SAFETY: as above, the source rows
            unsafe { neon::gemm_q6k(&w, rb, rows, &pk, nv, nb, y6.as_mut_ptr(), rows) };
            assert_eq!(bits(&y6), want, "gemm_q6k nb {nb} rows {rows} nv {nv}");
            if nv <= 3 {
                let mut y1 = vec![0f32; nv * rows];
                // SAFETY: DotProd (native); as above
                unsafe { neon::q6_lay_matmul(&lay, rows, &xq.k, nv, y1.as_mut_ptr(), rows) };
                assert_eq!(bits(&y1), want, "q6 lay_matmul nb {nb} rows {rows} nv {nv}");
            }
        }
    }
}

/// q3k_lay4 + gemm_q3_lay / q3k_lay_matmul: the same bits as q3k_matmul, 4-row and 8-row passes, panels, odd vector
/// counts.
#[cfg(target_arch = "aarch64")]
#[test]
fn gemm_q3_lay_matches() {
    if !native() || !std::arch::is_aarch64_feature_detected!("i8mm") {
        return;
    }
    use kernels::neon;
    let mut rng = Rng(73);
    for (nb, rows) in [(1usize, 4usize), (2, 20), (3, 64), (8, 36), (18, 8)] {
        let (w, rb) = weights(&mut rng, 11, rows, nb);
        let quad = nb * neon::Q3_LAY_BYTES;
        let mut lay = vec![0u8; rows / 4 * quad];
        for r in (0..rows).step_by(4) {
            neon::q3k_lay4(&w[r * rb..], rb, nb, &mut lay[r / 4 * quad..(r / 4 + 1) * quad]);
        }
        for nv in [1usize, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 16, 17, 40] {
            let xq = quantized(&mut rng, nv, nb);
            let want = bits(&matmul(11, &w, rb, rows, xq.view(), nv));
            let mut pk = vec![neon::PackedQ6::default(); neon::pack_q6_len(nv, nb)];
            neon::pack_q6(&xq.k, nv, &mut pk);
            let mut y = vec![0f32; nv * rows];
            // SAFETY: I8MM checked; rows a multiple of 4; lay holds rows / 4 quads; y holds nv x rows
            unsafe { neon::gemm_q3_lay(&lay, rows, &pk, nv, nb, y.as_mut_ptr(), rows) };
            assert_eq!(bits(&y), want, "q3 lay nb {nb} rows {rows} nv {nv}");
            if nv <= 3 {
                let mut y1 = vec![0f32; nv * rows];
                // SAFETY: DotProd (native); as above
                unsafe { neon::q3k_lay_matmul(&lay, rows, &xq.k, nv, y1.as_mut_ptr(), rows) };
                assert_eq!(bits(&y1), want, "q3 lay_matmul nb {nb} rows {rows} nv {nv}");
            }
        }
    }
}

/// ARM: Q8_0 rows laid out by q8_0_lay4 under gemm_x4::<Q8x4> (from the packed vectors) and x4_matmul::<Q8x4> (1-3
/// vectors) give q8_0_matmul' bits over the source, as do the generic passes over Q4_0's repack (Q4x4) and IQ4_NL's
/// (IQ4NLx4), the last also those of gemm_mmla_packed::<IQ4NL>.
#[cfg(target_arch = "aarch64")]
#[test]
fn gemm_x4_matches() {
    if !native() || !std::arch::is_aarch64_feature_detected!("i8mm") {
        return;
    }
    use kernels::neon;
    let mut rng = Rng(73);
    for (nb, rows) in [(1usize, 4usize), (2, 20), (3, 64), (8, 36), (18, 8)] {
        for ty in [8u32, 2, 20] {
            let (w, rb) = weights(&mut rng, ty, rows, nb);
            let g = if ty == 8 { neon::Q8_LAY_GROUP } else { neon::Q4X4_GROUP };
            let quad = nb * 8 * g;
            let mut lay = vec![0u8; rows / 4 * quad];
            for r in (0..rows).step_by(4) {
                let o = &mut lay[r / 4 * quad..(r / 4 + 1) * quad];
                if ty == 8 {
                    neon::q8_0_lay4(&w[r * rb..], rb, nb, o)
                } else {
                    neon::q4_0_repack4(&w[r * rb..], rb, nb, o)
                }
            }
            for nv in [1usize, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 16, 17, 40, 64] {
                let xq = quantized(&mut rng, nv, nb);
                let want = bits(&matmul(ty, &w, rb, rows, xq.view(), nv));
                let mut pk = vec![neon::Packed::default(); neon::pack_len(nv, nb)];
                neon::mmla_pack(&xq.g, nv, &mut pk);
                let mut y = vec![0f32; nv * rows];
                // the type's own rows, with room left between the vectors' outputs that nothing may write to
                let ys = rows + 3;
                let mut own = vec![7f32; nv * ys];
                let o = own.as_mut_ptr();
                // SAFETY: I8MM checked; rows a multiple of 4; w holds the rows, pk the vectors; own holds nv x ys
                unsafe {
                    match ty {
                        20 => neon::gemm_mmla_packed::<neon::IQ4NL>(&w, rb, rows, &pk, nv, nb, o, ys),
                        8 => neon::gemm_mmla_packed::<neon::Q80>(&w, rb, rows, &pk, nv, nb, o, ys),
                        _ => neon::gemm_mmla_packed::<neon::Q40>(&w, rb, rows, &pk, nv, nb, o, ys),
                    }
                };
                for (v, own) in own.chunks_exact(ys).enumerate() {
                    let at = v * rows..(v + 1) * rows;
                    assert_eq!(bits(&own[..rows]), want[at], "gemm_mmla ty {ty} nb {nb} rows {rows} nv {nv} v {v}");
                    assert_eq!(own[rows..], [7.0; 3], "gemm_mmla ty {ty} nb {nb} rows {rows} nv {nv} v {v}");
                }
                // SAFETY: I8MM checked; rows a multiple of 4; lay holds rows / 4 quads; y holds nv x rows
                unsafe {
                    if ty == 20 {
                        neon::gemm_x4::<neon::IQ4NLx4>(&lay, rows, &pk, nv, nb, y.as_mut_ptr(), rows)
                    } else if ty == 8 {
                        neon::gemm_x4::<neon::Q8x4>(&lay, rows, &pk, nv, nb, y.as_mut_ptr(), rows)
                    } else {
                        neon::gemm_x4::<neon::Q4x4>(&lay, rows, &pk, nv, nb, y.as_mut_ptr(), rows)
                    }
                };
                assert_eq!(bits(&y), want, "gemm_x4 ty {ty} nb {nb} rows {rows} nv {nv}");
                if nv <= 3 {
                    let mut y1 = vec![0f32; nv * rows];
                    // SAFETY: DotProd (native); as above
                    unsafe {
                        if ty == 20 {
                            neon::x4_matmul::<neon::IQ4NLx4>(&lay, rows, &xq.g, nv, y1.as_mut_ptr(), rows)
                        } else if ty == 8 {
                            neon::x4_matmul::<neon::Q8x4>(&lay, rows, &xq.g, nv, y1.as_mut_ptr(), rows)
                        } else {
                            neon::x4_matmul::<neon::Q4x4>(&lay, rows, &xq.g, nv, y1.as_mut_ptr(), rows)
                        }
                    };
                    assert_eq!(bits(&y1), want, "x4_matmul ty {ty} nb {nb} rows {rows} nv {nv}");
                }
            }
        }
    }
}

/// Q4_1 by SMMLA (gemm_mmla_packed::<Q41>) gives q4_1_matmul's bits, odd vector counts and row counts (multiples of 4)
/// included.
#[cfg(target_arch = "aarch64")]
#[test]
fn gemm_mmla_q41_matches_q4_1() {
    if !native() || !std::arch::is_aarch64_feature_detected!("i8mm") {
        return;
    }
    use kernels::neon;
    let mut rng = Rng(0x41_9b3e_77c2_0d15);
    for (nb, rows) in [(1usize, 4usize), (3, 12), (8, 36)] {
        let (w, rb) = weights(&mut rng, 3, rows, nb);
        for nv in [2usize, 3, 4, 5, 16, 17, 40] {
            let xq = quantized(&mut rng, nv, nb);
            let mut pk = vec![neon::Packed::default(); neon::pack_len(nv, nb)];
            neon::mmla_pack(&xq.g, nv, &mut pk);
            let (mut want, mut y) = (vec![0f32; nv * rows], vec![0f32; nv * rows]);
            // SAFETY: I8MM checked (DotProd with it); rows a multiple of 4; pk packs xq; both outputs hold nv x rows
            unsafe {
                neon::q4_1_matmul(&w, rb, rows, &xq.g, nv, want.as_mut_ptr(), rows);
                neon::gemm_mmla_packed::<neon::Q41>(&w, rb, rows, &pk, nv, nb, y.as_mut_ptr(), rows);
            }
            assert_eq!(bits(&y), bits(&want), "Q4_1 SMMLA nb {nb} rows {rows} nv {nv}");
        }
    }
}

/// Q5_0, Q5_1 and MXFP4 by SMMLA (gemm_mmla_packed::<Q50> / <Q51> / <MXFP4>) give q5_0_matmul's / dm_matmul's /
/// mxfp4_matmul's bits, odd vector counts and row counts (multiples of 4) included.
#[cfg(target_arch = "aarch64")]
#[test]
fn gemm_mmla_q5_matches() {
    if !native() || !std::arch::is_aarch64_feature_detected!("i8mm") {
        return;
    }
    use kernels::neon;
    let mut rng = Rng(0x55_1d2c_3b4a_5968);
    for ty in [6u32, 7, 39] {
        for (nb, rows) in [(1usize, 4usize), (2, 20), (3, 12), (8, 36), (18, 8)] {
            let (w, rb) = weights(&mut rng, ty, rows, nb);
            for nv in [2usize, 3, 4, 5, 6, 7, 9, 11, 16, 17, 40] {
                let xq = quantized(&mut rng, nv, nb);
                let mut pk = vec![neon::Packed::default(); neon::pack_len(nv, nb)];
                neon::mmla_pack(&xq.g, nv, &mut pk);
                let (mut want, mut y) = (vec![0f32; nv * rows], vec![0f32; nv * rows]);
                // SAFETY: I8MM checked (DotProd with it); rows a multiple of 4; pk packs xq; both outputs hold
                // nv x rows
                unsafe {
                    if ty == 6 {
                        neon::q5_0_matmul(&w, rb, rows, &xq.g, nv, want.as_mut_ptr(), rows);
                        neon::gemm_mmla_packed::<neon::Q50>(&w, rb, rows, &pk, nv, nb, y.as_mut_ptr(), rows);
                    } else if ty == 39 {
                        neon::mxfp4_matmul(&w, rb, rows, &xq.g, nv, want.as_mut_ptr(), rows);
                        neon::gemm_mmla_packed::<neon::MXFP4>(&w, rb, rows, &pk, nv, nb, y.as_mut_ptr(), rows);
                    } else {
                        neon::dm_matmul(true, &w, rb, rows, &xq.g, nv, want.as_mut_ptr(), rows);
                        neon::gemm_mmla_packed::<neon::Q51>(&w, rb, rows, &pk, nv, nb, y.as_mut_ptr(), rows);
                    }
                }
                assert_eq!(bits(&y), bits(&want), "type {ty} SMMLA nb {nb} rows {rows} nv {nv}");
            }
        }
    }
}

/// An ignored benchmark: Q4_1, Q5_0 and Q5_1 rows (512 x 2048) one thread, GMAC/s: their dot kernels and
/// gemm_mmla_packed::<Q41 / Q50 / Q51> (packing included).
/// cargo test --release -p torc-kernels --test parity bench_q41 -- --ignored --nocapture
#[cfg(target_arch = "aarch64")]
#[test]
#[ignore]
fn bench_q41() {
    if !native() || !std::arch::is_aarch64_feature_detected!("i8mm") {
        return;
    }
    use kernels::neon;
    let mut rng = Rng(41);
    let (rows, nb) = (512usize, 8usize);
    let time = |f: &mut dyn FnMut()| {
        f();
        let t = std::time::Instant::now();
        let mut n = 0u32;
        while t.elapsed().as_secs_f64() < 0.4 {
            f();
            n += 1;
        }
        t.elapsed().as_secs_f64() / n as f64
    };
    for ty in [3u32, 6, 7, 39] {
        let (w, rb) = weights(&mut rng, ty, rows, nb);
        for nv in [2usize, 4, 8, 16, 32, 64] {
            let xq = quantized(&mut rng, nv, nb);
            let mut y = vec![0f32; nv * rows];
            let macs = (rows * nb * QK * nv) as f64;
            let mut pk = vec![neon::Packed::default(); neon::pack_len(nv, nb)];
            // SAFETY: I8MM checked; rows a multiple of 4; y holds nv x rows
            let d = time(&mut || unsafe {
                match ty {
                    3 => neon::q4_1_matmul(&w, rb, rows, &xq.g, nv, y.as_mut_ptr(), rows),
                    6 => neon::q5_0_matmul(&w, rb, rows, &xq.g, nv, y.as_mut_ptr(), rows),
                    39 => neon::mxfp4_matmul(&w, rb, rows, &xq.g, nv, y.as_mut_ptr(), rows),
                    _ => neon::dm_matmul(true, &w, rb, rows, &xq.g, nv, y.as_mut_ptr(), rows),
                }
            });
            let g = time(&mut || {
                neon::mmla_pack(&xq.g, nv, &mut pk);
                // SAFETY: as above; pk packs xq
                unsafe {
                    match ty {
                        3 => neon::gemm_mmla_packed::<neon::Q41>(&w, rb, rows, &pk, nv, nb, y.as_mut_ptr(), rows),
                        6 => neon::gemm_mmla_packed::<neon::Q50>(&w, rb, rows, &pk, nv, nb, y.as_mut_ptr(), rows),
                        39 => neon::gemm_mmla_packed::<neon::MXFP4>(&w, rb, rows, &pk, nv, nb, y.as_mut_ptr(), rows),
                        _ => neon::gemm_mmla_packed::<neon::Q51>(&w, rb, rows, &pk, nv, nb, y.as_mut_ptr(), rows),
                    }
                }
            });
            println!("type {ty} nv {nv:3}: matmul {:6.1} smmla {:6.1}  (GMAC/s)", macs / d / 1e9, macs / g / 1e9);
        }
    }
}

/// An ignored benchmark, x86 with VNNI: Q4_1, Q5_0 and Q5_1 rows (512 x 2048) one thread, GMAC/s: x86mm::matmul and
/// the packed GEMM (x86_gemm).
/// cargo test --release -p torc-kernels --test parity bench_q45_x86 -- --ignored --nocapture
#[cfg(all(target_arch = "x86_64", target_feature = "avx2", target_feature = "fma", target_feature = "f16c"))]
#[test]
#[ignore]
fn bench_q45_x86() {
    if kernels::x86mm::vnni() == 0 {
        return;
    }
    let mut rng = Rng(45);
    let (rows, nb) = (512usize, 8usize);
    let time = |f: &mut dyn FnMut()| {
        f();
        let t = std::time::Instant::now();
        let mut n = 0u32;
        while t.elapsed().as_secs_f64() < 0.4 {
            f();
            n += 1;
        }
        t.elapsed().as_secs_f64() / n as f64
    };
    for ty in [3u32, 6, 7] {
        let (w, rb) = weights(&mut rng, ty, rows, nb);
        for nv in [2usize, 4, 8, 16, 32, 64] {
            let xq = quantized(&mut rng, nv, nb);
            let mut y = vec![0f32; nv * rows];
            let macs = (rows * nb * QK * nv) as f64;
            // SAFETY: AVX2/FMA/F16C are the build's target, VNNI checked; rows a multiple of 8; y holds nv x rows
            let d =
                time(&mut || unsafe { kernels::x86mm::matmul(ty, &w, rb, rows, xq.view(), nv, y.as_mut_ptr(), rows) });
            let g = time(&mut || unsafe {
                match ty {
                    3 => kernels::x86_gemm::gemm_q4_1(&w, rb, rows, &xq.g, nv, y.as_mut_ptr(), rows),
                    6 => kernels::x86_gemm::gemm_q5_0(&w, rb, rows, &xq.g, nv, y.as_mut_ptr(), rows),
                    _ => kernels::x86_gemm::gemm_q5_1(&w, rb, rows, &xq.g, nv, y.as_mut_ptr(), rows),
                }
            });
            println!("type {ty} nv {nv:3}: rows {:6.1} packed {:6.1}  (GMAC/s)", macs / d / 1e9, macs / g / 1e9);
        }
    }
}

/// An ignored benchmark: Q8_0 rows (512 x 2048) one thread, GMAC/s: gemm_mmla_packed::<Q80> and q8_0_matmul over the
/// source, gemm_x4::<Q8x4> and x4_matmul over q8_0_lay4's layout (the same size). cargo test --release -p torc-kernels
/// --test parity bench_q8 -- --ignored --nocapture
#[cfg(target_arch = "aarch64")]
#[test]
#[ignore]
fn bench_q8() {
    if !native() || !std::arch::is_aarch64_feature_detected!("i8mm") {
        return;
    }
    use kernels::neon;
    let mut rng = Rng(11);
    let (rows, nb) = (512usize, 8usize);
    let time = |f: &mut dyn FnMut()| {
        f();
        let t = std::time::Instant::now();
        let mut n = 0u32;
        while t.elapsed().as_secs_f64() < 0.4 {
            f();
            n += 1;
        }
        t.elapsed().as_secs_f64() / n as f64
    };
    let (w, rb) = weights(&mut rng, 8, rows, nb);
    let quad = nb * 8 * neon::Q8_LAY_GROUP;
    let mut lay = vec![0u8; rows / 4 * quad];
    let lt = time(&mut || {
        for r in (0..rows).step_by(4) {
            neon::q8_0_lay4(&w[r * rb..], rb, nb, &mut lay[r / 4 * quad..(r / 4 + 1) * quad]);
        }
    });
    println!("Q8_0 layout {:.0} us per matrix", lt * 1e6);
    for nv in [1usize, 2, 3, 4, 8, 16, 32, 64, 128] {
        let xq = quantized(&mut rng, nv, nb);
        let mut y = vec![0f32; nv * rows];
        let macs = (rows * nb * QK * nv) as f64;
        let mut pk = vec![neon::Packed::default(); neon::pack_len(nv, nb)];
        neon::mmla_pack(&xq.g, nv, &mut pk);
        // SAFETY: I8MM checked; rows a multiple of 4; y holds nv x rows; lay holds rows / 4 quads
        let g = time(&mut || unsafe {
            neon::gemm_mmla_packed::<neon::Q80>(&w, rb, rows, &pk, nv, nb, y.as_mut_ptr(), rows)
        });
        let d = time(&mut || unsafe { neon::q8_0_matmul(&w, rb, rows, &xq.g, nv, y.as_mut_ptr(), rows) });
        let l = time(&mut || unsafe { neon::gemm_x4::<neon::Q8x4>(&lay, rows, &pk, nv, nb, y.as_mut_ptr(), rows) });
        let mut line = format!(
            "nv {nv:3}: Q8_0 gemm {:6.1} matmul {:6.1} lay {:6.1}",
            macs / g / 1e9,
            macs / d / 1e9,
            macs / l / 1e9
        );
        if nv <= 3 {
            // SAFETY: as above
            let s = time(&mut || unsafe { neon::x4_matmul::<neon::Q8x4>(&lay, rows, &xq.g, nv, y.as_mut_ptr(), rows) });
            line += &format!(" lay-matmul {:6.1}", macs / s / 1e9);
        }
        println!("{line}  (GMAC/s)");
    }
}

/// An ignored benchmark: a prompt block's dense product as the model runs it: one Q8_0 matrix of 8192 x 2048
/// (DeltaNet's qkv) against 512 packed vectors, tasks of R rows over T threads, the vectors whole or P pairs at a time
/// outside the rows (as TORC_VPANEL). Aggregate GMAC/s: whether the per-core rate holds with every core busy.
/// cargo test --release -p torc-kernels --test parity bench_q8_mt -- --ignored --nocapture
#[cfg(target_arch = "aarch64")]
#[test]
#[ignore]
fn bench_q8_mt() {
    if !native() || !std::arch::is_aarch64_feature_detected!("i8mm") {
        return;
    }
    use kernels::neon;
    use std::sync::atomic::{AtomicUsize, Ordering};
    let mut rng = Rng(13);
    let (rows, nb, nv) = (8192usize, 8usize, 512usize);
    let (w, rb) = weights(&mut rng, 8, rows, nb);
    let xq = quantized(&mut rng, nv, nb);
    let mut pk = vec![neon::Packed::default(); neon::pack_len(nv, nb)];
    neon::mmla_pack(&xq.g, nv, &mut pk);
    let mut y = vec![0f32; nv * rows];
    let yp = y.as_mut_ptr() as usize;
    let macs = (rows * nb * QK * nv) as f64;
    #[cfg(windows)]
    unsafe extern "system" {
        fn SetThreadAffinityMask(h: *mut core::ffi::c_void, mask: usize) -> usize;
        fn GetCurrentThread() -> *mut core::ffi::c_void;
    }
    // (threads, first core): pinned one a core from that core on (Windows)
    for (threads, c0) in [(1usize, 0usize), (1, 4), (4, 0), (4, 4), (2, 3), (8, 0)] {
        for (r, p) in [(16usize, 0usize), (128, 16)] {
            let run = || {
                let next = AtomicUsize::new(0);
                std::thread::scope(|s| {
                    let (w, pk) = (&w[..], &pk[..]);
                    for th in 0..threads {
                        #[cfg(not(windows))]
                        let _ = th;
                        let next = &next;
                        s.spawn(move || {
                            loop {
                                #[cfg(windows)]
                                // SAFETY: the calling thread's own affinity
                                unsafe {
                                    SetThreadAffinityMask(GetCurrentThread(), 1usize << (c0 + th))
                                };
                                let r0 = next.fetch_add(r, Ordering::Relaxed);
                                if r0 >= rows {
                                    break;
                                }
                                let n = r.min(rows - r0);
                                let np = nv / 2;
                                let pp = if p == 0 { np } else { p };
                                for p0 in (0..np).step_by(pp) {
                                    let nv1 = (2 * (p0 + pp)).min(nv) - 2 * p0;
                                    // SAFETY: I8MM checked; task rows r0..r0 + n, vectors 2p0.. disjoint per task
                                    unsafe {
                                        neon::gemm_mmla_packed::<neon::Q80>(
                                            &w[r0 * rb..(r0 + n) * rb],
                                            rb,
                                            n,
                                            &pk[p0 * nb * 8..],
                                            nv1,
                                            nb,
                                            (yp as *mut f32).add(2 * p0 * rows + r0),
                                            rows,
                                        )
                                    };
                                }
                            }
                        });
                    }
                });
            };
            run();
            let t = std::time::Instant::now();
            let mut k = 0;
            while t.elapsed().as_secs_f64() < 1.0 {
                run();
                k += 1;
            }
            let s = t.elapsed().as_secs_f64() / k as f64;
            println!(
                "threads {threads} from core {c0} rows/task {r:3} panel {p:2}: {:6.1} GMAC/s ({:5.1} a thread)",
                macs / s / 1e9,
                macs / s / 1e9 / threads as f64
            );
        }
    }
}

/// An ignored benchmark: the experts as a prompt block runs them: 256 laid-out Q4_K matrices of 512 x 2048 (~150 MB,
/// from RAM) or 4 of them over and over (in cache), nv vectors each, tasks of 16 rows over 8 pinned threads.
/// Aggregate GMAC/s: how much the experts lose to reading their weights from RAM, and to few vectors.
/// cargo test --release -p torc-kernels --test parity bench_q45k_mt -- --ignored --nocapture
#[cfg(target_arch = "aarch64")]
#[test]
#[ignore]
fn bench_q45k_mt() {
    if !native() || !std::arch::is_aarch64_feature_detected!("i8mm") {
        return;
    }
    use kernels::neon;
    use std::sync::atomic::{AtomicUsize, Ordering};
    #[cfg(windows)]
    unsafe extern "system" {
        fn SetThreadAffinityMask(h: *mut core::ffi::c_void, mask: usize) -> usize;
        fn GetCurrentThread() -> *mut core::ffi::c_void;
    }
    let mut rng = Rng(17);
    let (rows, nb, nm) = (512usize, 8usize, 256usize);
    let (w, rb) = weights(&mut rng, 12, rows, nb);
    let quad = nb * neon::q45k_lay_bytes(false);
    let mut one = vec![0u8; rows / 4 * quad];
    for r in (0..rows).step_by(4) {
        neon::q45k_lay4(false, &w[r * rb..], rb, nb, &mut one[r / 4 * quad..(r / 4 + 1) * quad]);
    }
    // 256 copies (distinct memory, the same numbers)
    let lay: Vec<u8> = (0..nm).flat_map(|_| one.iter().copied()).collect();
    let mb = one.len();
    for nv in [4usize, 8, 16, 32] {
        let xq = quantized(&mut rng, nv, nb);
        let mut pk = vec![neon::PackedK::default(); neon::pack_k_len(nv, nb)];
        neon::pack_k(&xq.k, nv, &mut pk);
        let mut y = vec![0f32; nv * rows * 4];
        let yp = y.as_mut_ptr() as usize;
        for (label, mats) in [("RAM 256", nm), ("cache 4", 4usize)] {
            let tasks = nm * rows / 16;
            let run = || {
                let next = AtomicUsize::new(0);
                let (lay, pk) = (&lay[..], &pk[..]);
                std::thread::scope(|s| {
                    for th in 0..8usize {
                        #[cfg(not(windows))]
                        let _ = th;
                        let next = &next;
                        s.spawn(move || {
                            #[cfg(windows)]
                            // SAFETY: the calling thread's own affinity
                            unsafe {
                                SetThreadAffinityMask(GetCurrentThread(), 1usize << th)
                            };
                            loop {
                                let t = next.fetch_add(1, Ordering::Relaxed);
                                if t >= tasks {
                                    break;
                                }
                                let (m, r0) = ((t / (rows / 16)) % mats, t % (rows / 16) * 16);
                                let at = m * mb + r0 / 4 * quad;
                                // SAFETY: I8MM checked; 16 rows = 4 quads of matrix m; y rows (m % 4) x rows + r0..
                                unsafe {
                                    neon::gemm_q45k_lay(
                                        false,
                                        &lay[at..at + 4 * quad],
                                        16,
                                        pk,
                                        nv,
                                        nb,
                                        (yp as *mut f32).add((m % 4) * rows + r0),
                                        rows * 4,
                                    )
                                };
                            }
                        });
                    }
                });
            };
            run();
            let t = std::time::Instant::now();
            let mut k = 0;
            while t.elapsed().as_secs_f64() < 1.0 {
                run();
                k += 1;
            }
            let s = t.elapsed().as_secs_f64() / k as f64;
            let macs = (nm * rows * nb * QK * nv) as f64;
            println!(
                "nv {nv:2} {label}: {:6.1} GMAC/s, {:5.1} GB/s of weights",
                macs / s / 1e9,
                (nm * mb) as f64 / s / 1e9
            );
        }
    }
}

/// x86-64: the Q4_0 single-vector rows, and the 8-row VNNI passes where the CPU has them, give the multi-vector
/// kernels' bits.
#[cfg(all(target_arch = "x86_64", target_feature = "avx2", target_feature = "fma", target_feature = "f16c"))]
#[test]
fn x86_kernels_match() {
    let mut rng = Rng(61);
    // the K-quants' passes take VNNI in either form, the Q4_0 and Q8_0 ones AVX-VNNI alone
    let (vnni, avx) = (kernels::x86mm::vnni() > 0, std::arch::is_x86_feature_detected!("avxvnni"));
    for (nb, rows) in [(2usize, 64usize), (8, 40)] {
        let (w, rb) = weights(&mut rng, 2, rows, nb);
        let xq = quantized(&mut rng, 1, nb);
        let mut y = vec![0f32; rows];
        // SAFETY: the build's target features; y holds rows
        unsafe { kernels::x86dot::q4_0_rows(&w, rb, rows, &xq.g, &mut y) };
        assert_eq!(bits(&y), bits(&matmul(2, &w, rb, rows, xq.view(), 1)), "q4_0_rows nb {nb}");
        if !vnni {
            continue;
        }
        for (ty, name) in [
            (2u32, "q4_0_gemm8"),
            (8, "q8_0_gemm8"),
            (14, "q6k_gemm8"),
            (12, "q45k_gemm8 Q4_K"),
            (13, "q45k_gemm8 Q5_K"),
        ] {
            if matches!(ty, 2 | 8) && !avx {
                continue;
            }
            let (w, rb) = weights(&mut rng, ty, rows, nb);
            for nv in [1usize, 3, 4, 5, 8, 9, 17] {
                let xq = quantized(&mut rng, nv, nb);
                let mut y = vec![0f32; nv * rows];
                let r8 = rows / 8 * 8;
                // SAFETY: VNNI checked, in the form each takes; y holds nv x rows; the kernels take whole groups of 8
                // rows
                unsafe {
                    match ty {
                        2 => kernels::x86::q4_0_gemm8(&w[..r8 * rb], rb, r8, &xq.g, nv, y.as_mut_ptr(), rows),
                        8 => kernels::x86::q8_0_gemm8(&w[..r8 * rb], rb, r8, &xq.g, nv, y.as_mut_ptr(), rows),
                        12 | 13 => {
                            kernels::x86::q45k_gemm8(ty == 13, &w[..r8 * rb], rb, r8, &xq.k, nv, y.as_mut_ptr(), rows)
                        }
                        _ => kernels::x86::q6k_gemm8(&w[..r8 * rb], rb, r8, &xq.k, nv, y.as_mut_ptr(), rows),
                    }
                }
                let want = matmul(ty, &w, rb, rows, xq.view(), nv);
                for v in 0..nv {
                    assert_eq!(
                        bits(&y[v * rows..v * rows + r8]),
                        bits(&want[v * rows..v * rows + r8]),
                        "{name} nb {nb} nv {nv} vector {v}"
                    );
                }
            }
        }
    }
}

/// x86-64: the packed GEMM (x86_gemm, VNNI in the form the CPU has: AVX-VNNI or AVX512-VNNI) gives the
/// multi-vector kernels' bits for Q4_0, Q8_0, MXFP4, IQ4_NL, Q4_1, Q5_0 and Q5_1.
#[cfg(all(target_arch = "x86_64", target_feature = "avx2", target_feature = "fma", target_feature = "f16c"))]
#[test]
fn x86_packed_gemm_matches() {
    if kernels::x86mm::vnni() == 0 {
        return;
    }
    let mut rng = Rng(67);
    let types = [
        (2u32, "gemm_q4_0"),
        (8, "gemm_q8_0"),
        (39, "gemm_mxfp4"),
        (20, "gemm_iq4_nl"),
        (3, "gemm_q4_1"),
        (6, "gemm_q5_0"),
        (7, "gemm_q5_1"),
    ];
    for (nb, rows) in [(2usize, 64usize), (8, 40)] {
        for (ty, name) in types {
            let (w, rb) = weights(&mut rng, ty, rows, nb);
            for nv in [1usize, 3, 4, 5, 8, 9, 17] {
                let xq = quantized(&mut rng, nv, nb);
                let mut y = vec![0f32; nv * rows];
                let r8 = rows / 8 * 8;
                // SAFETY: VNNI checked; y holds nv x rows; the kernel takes whole groups of 8 rows
                unsafe {
                    match ty {
                        2 => kernels::x86_gemm::gemm_q4_0(&w[..r8 * rb], rb, r8, &xq.g, nv, y.as_mut_ptr(), rows),
                        8 => kernels::x86_gemm::gemm_q8_0(&w[..r8 * rb], rb, r8, &xq.g, nv, y.as_mut_ptr(), rows),
                        20 => kernels::x86_gemm::gemm_iq4_nl(&w[..r8 * rb], rb, r8, &xq.g, nv, y.as_mut_ptr(), rows),
                        3 => kernels::x86_gemm::gemm_q4_1(&w[..r8 * rb], rb, r8, &xq.g, nv, y.as_mut_ptr(), rows),
                        6 => kernels::x86_gemm::gemm_q5_0(&w[..r8 * rb], rb, r8, &xq.g, nv, y.as_mut_ptr(), rows),
                        7 => kernels::x86_gemm::gemm_q5_1(&w[..r8 * rb], rb, r8, &xq.g, nv, y.as_mut_ptr(), rows),
                        _ => kernels::x86_gemm::gemm_mxfp4(&w[..r8 * rb], rb, r8, &xq.g, nv, y.as_mut_ptr(), rows),
                    }
                }
                let want = matmul(ty, &w, rb, rows, xq.view(), nv);
                for v in 0..nv {
                    assert_eq!(
                        bits(&y[v * rows..v * rows + r8]),
                        bits(&want[v * rows..v * rows + r8]),
                        "{name} nb {nb} nv {nv} vector {v}"
                    );
                }
            }
        }
    }
}

/// x86-64: the IQ types' and Q3_K's rows-in-lanes GEMM (x86mm::iq_gemm8, VNNI in either form) gives x86mm::matmul's
/// bits.
#[cfg(all(target_arch = "x86_64", target_feature = "avx2", target_feature = "fma", target_feature = "f16c"))]
#[test]
fn x86_iq_gemm8_matches() {
    if kernels::x86mm::vnni() == 0 {
        return;
    }
    let mut rng = Rng(71);
    for (nb, rows) in [(1usize, 16usize), (3, 24)] {
        for ty in [11u32, 16, 17, 18, 21, 22, 23, 29] {
            let (w, rb) = weights(&mut rng, ty, rows, nb);
            for nv in [1usize, 3, 4, 5, 8, 9, 17] {
                let xq = quantized(&mut rng, nv, nb);
                let mut y = vec![0f32; nv * rows];
                // SAFETY: VNNI checked; y holds nv x rows; rows is a multiple of 8
                unsafe { kernels::x86mm::iq_gemm8(ty, &w, rb, rows, &xq.k, nv, y.as_mut_ptr(), rows) };
                let want = matmul(ty, &w, rb, rows, xq.view(), nv);
                assert_eq!(bits(&y), bits(&want), "iq_gemm8 type {ty} nb {nb} nv {nv}");
            }
        }
    }
}

/// x86-64 with AVX512-VNNI: the kernels with 16 rows in the lanes (x86_512) give the row kernels' bits for every type
/// they take, for each number of vectors a pass can have, with activation sums at their limits, and write nothing
/// between the outputs.
#[cfg(all(target_arch = "x86_64", target_feature = "avx2", target_feature = "fma", target_feature = "f16c"))]
#[test]
fn x86_512_matches() {
    use kernels::x86_512::{k_block_bytes, k_gemm16, on, pos_block_bytes, pos_gemm16};
    if !on() {
        return;
    }
    let mut rng = Rng(73);
    for (nb, rows) in [(1usize, 16usize), (2, 64), (3, 32), (8, 16), (18, 16)] {
        for ty in [2u32, 3, 6, 7, 8, 11, 12, 13, 14, 16, 17, 18, 20, 21, 22, 23, 29, 39] {
            let (w, rb) = weights(&mut rng, ty, rows, nb);
            for nv in (1..=17usize).chain([31, 64, 65]) {
                let mut xq = quantized(&mut rng, nv, nb);
                if nv == 3 {
                    // every activation at its limit, all of one sign in a vector
                    for (i, (k, g)) in xq.k.iter_mut().zip(xq.g.iter_mut()).enumerate() {
                        let q = if i / nb % 2 == 0 { 127i8 } else { -127 };
                        (k.qs, k.bsums) = ([q; QK], [q as i16 * 16; QK / 16]);
                        (g.qs, g.sums) = ([q; QK], [q as i16 * 32; 8]);
                    }
                }
                let ys = rows + 3;
                let mut y = vec![7.5f32; nv * ys];
                // SAFETY: the CPU has the instructions (on); y holds nv x ys, and rows is a multiple of 16
                unsafe {
                    if pos_block_bytes(ty) > 0 {
                        pos_gemm16(ty, &w, rb, rows, &xq.g, nv, y.as_mut_ptr(), ys);
                    } else {
                        assert!(k_block_bytes(ty) > 0);
                        k_gemm16(ty, &w, rb, rows, &xq.k, nv, y.as_mut_ptr(), ys);
                    }
                }
                let want = matmul(ty, &w, rb, rows, xq.view(), nv);
                for v in 0..nv {
                    let (got, gap) = y[v * ys..(v + 1) * ys].split_at(rows);
                    let want = &want[v * rows..(v + 1) * rows];
                    assert_eq!(bits(got), bits(want), "type {ty} nb {nb} nv {nv} vector {v}");
                    assert!(gap.iter().all(|&g| g == 7.5), "type {ty} nb {nb} nv {nv}: written past the rows");
                }
            }
        }
    }
}

/// The Q8_K activation quantiser: the native path gives the scalar definition's bits.
#[test]
fn q8k_quantize_matches_scalar() {
    let mut rng = Rng(0x2545f4914f6cdd1d);
    for nb in [1, 4, 16, 40] {
        let x = activations(&mut rng, nb);
        let mut a = Q8::new(nb);
        let mut b = Q8::new(nb);
        kernels::q8k_quantize(&x, a.view_mut());
        kernels::q8k_quantize_scalar(&x, b.view_mut());
        for i in 0..nb {
            let (p, q, pg, qg) = (&a.k[i], &b.k[i], &a.g[i], &b.g[i]);
            assert_eq!(p.d.to_bits(), q.d.to_bits(), "nb {nb} block {i} d");
            assert_eq!(pg.d.map(f32::to_bits), qg.d.map(f32::to_bits), "nb {nb} block {i} d32");
            assert_eq!((p.qs, p.bsums, pg.qs, pg.sums), (q.qs, q.bsums, qg.qs, qg.sums), "nb {nb} block {i} ints");
        }
    }
}

/// The scalar Q4_0 dot (kernels::q4_0_dot_scalar) and the dispatching one agree, and both are within rounding of
/// the reference.
#[test]
fn q4_0_dot_scalar_matches() {
    let mut rng = Rng(71);
    for nb in [1usize, 2, 8, 20] {
        let xq = quantized(&mut rng, 1, nb);
        for _ in 0..32 {
            let (w, rb) = weights(&mut rng, 2, 1, nb);
            let a = kernels::q4_0_dot_scalar(&w, &xq.g);
            let b = kernels::q4_0_dot(&w, &xq.g);
            assert_eq!(a.to_bits(), b.to_bits(), "nb {nb}");
            let (want, mag) = reference(2, &w, rb, 1, xq.view(), 1);
            assert_close(2, "scalar", &[a], &want, &mag);
        }
    }
}

/// An ignored benchmark: one thread, the same shape (512 rows of 2048, nv vectors), GMAC/s of gemm_q45k (Q4_K /
/// Q5_K, each 4-row block unpacked once per call) against gemm_q4x4 (Q4_0 repacked once ahead of time, the layout
/// with nothing left to unpack but a mask and a shift): how much a repacked K-quant layout could gain at most.
/// cargo test --release -p torc-kernels --test parity bench_q45k -- --ignored --nocapture
#[cfg(target_arch = "aarch64")]
#[test]
#[ignore]
fn bench_q45k() {
    if !native() || !std::arch::is_aarch64_feature_detected!("i8mm") {
        return;
    }
    let mut rng = Rng(7);
    let (rows, nb) = (512usize, 8usize);
    let time = |f: &mut dyn FnMut()| {
        f();
        let t = std::time::Instant::now();
        let mut n = 0u32;
        while t.elapsed().as_secs_f64() < 0.4 {
            f();
            n += 1;
        }
        t.elapsed().as_secs_f64() / n as f64
    };
    for nv in [1usize, 2, 3, 4, 8, 16, 32, 64] {
        let xq = quantized(&mut rng, nv, nb);
        let mut y = vec![0f32; nv * rows];
        let macs = (rows * nb * QK * nv) as f64;
        let mut line = format!("nv {nv:3}:");
        for ty in [12u32, 13] {
            let (w, rb) = weights(&mut rng, ty, rows, nb);
            let mut pk = vec![kernels::neon::PackedK::default(); kernels::neon::pack_k_len(nv, nb)];
            kernels::neon::pack_k(&xq.k, nv, &mut pk);
            // SAFETY: I8MM checked; rows a multiple of 4; y holds nv x rows
            let s = time(&mut || unsafe {
                kernels::neon::gemm_q45k(ty == 13, &w, rb, rows, &pk, nv, nb, y.as_mut_ptr(), rows)
            });
            line += &format!("  {} {:6.1}", if ty == 12 { "Q4_K" } else { "Q5_K" }, macs / s / 1e9);
            // SAFETY: DotProd (native); y holds nv x rows
            let s = time(&mut || unsafe {
                kernels::neon::q45k_matmul(ty == 13, &w, rb, rows, &xq.k, nv, y.as_mut_ptr(), rows)
            });
            line += &format!(" matmul {:6.1}", macs / s / 1e9);
            // the laid-out copy (q45k_lay4 once, its time apart) under gemm_q45k_lay
            let five = ty == 13;
            let quad = nb * kernels::neon::q45k_lay_bytes(five);
            let mut lay = vec![0u8; rows / 4 * quad];
            let lt = time(&mut || {
                for r in (0..rows).step_by(4) {
                    kernels::neon::q45k_lay4(five, &w[r * rb..], rb, nb, &mut lay[r / 4 * quad..(r / 4 + 1) * quad]);
                }
            });
            // SAFETY: as above; lay holds rows / 4 laid-out quads
            let s = time(&mut || unsafe {
                kernels::neon::gemm_q45k_lay(five, &lay, rows, &pk, nv, nb, y.as_mut_ptr(), rows)
            });
            line += &format!(" lay {:6.1} (layout {:5.0} us)", macs / s / 1e9, lt * 1e6);
            if nv <= 3 {
                // SAFETY: DotProd (native); as above
                let s = time(&mut || unsafe {
                    kernels::neon::q45k_lay_matmul(five, &lay, rows, &xq.k, nv, y.as_mut_ptr(), rows)
                });
                line += &format!(" lay-matmul {:6.1}", macs / s / 1e9);
            }
        }
        let (w, rb) = weights(&mut rng, 2, rows, nb);
        let quad = nb * 8 * kernels::neon::Q4X4_GROUP;
        let mut rp = vec![0u8; rows / 4 * quad];
        for r in (0..rows).step_by(4) {
            kernels::neon::q4_0_repack4(&w[r * rb..], rb, nb, &mut rp[r / 4 * quad..(r / 4 + 1) * quad]);
        }
        let mut pk = vec![kernels::neon::Packed::default(); kernels::neon::pack_len(nv, nb)];
        kernels::neon::mmla_pack(&xq.g, nv, &mut pk);
        // SAFETY: I8MM checked; rp holds rows / 4 repacked quads; y holds nv x rows
        let s = time(&mut || unsafe { kernels::neon::gemm_q4x4(&rp, rows, &pk, nv, nb, y.as_mut_ptr(), rows) });
        line += &format!("  Q4_0x4 {:6.1}  (GMAC/s)", macs / s / 1e9);
        println!("{line}");
    }
}

/// An ignored benchmark: Q6_K rows (512 x 2048) one thread, GMAC/s: gemm_q6k and q6k_matmul over the source,
/// gemm_q6_lay and q6_lay_matmul over q6_lay4's layout (the same size as the source). cargo test --release -p
/// torc-kernels --test parity bench_q6 -- --ignored --nocapture
#[cfg(target_arch = "aarch64")]
#[test]
#[ignore]
fn bench_q6() {
    if !native() || !std::arch::is_aarch64_feature_detected!("i8mm") {
        return;
    }
    use kernels::neon;
    let mut rng = Rng(9);
    let (rows, nb) = (512usize, 8usize);
    let time = |f: &mut dyn FnMut()| {
        f();
        let t = std::time::Instant::now();
        let mut n = 0u32;
        while t.elapsed().as_secs_f64() < 0.4 {
            f();
            n += 1;
        }
        t.elapsed().as_secs_f64() / n as f64
    };
    let (w, rb) = weights(&mut rng, 14, rows, nb);
    let quad = nb * neon::Q6_LAY_BYTES;
    let mut lay = vec![0u8; rows / 4 * quad];
    let lt = time(&mut || {
        for r in (0..rows).step_by(4) {
            neon::q6_lay4(&w[r * rb..], rb, nb, &mut lay[r / 4 * quad..(r / 4 + 1) * quad]);
        }
    });
    println!("Q6_K layout {:.0} us per matrix", lt * 1e6);
    for nv in [1usize, 2, 3, 4, 8, 16, 32, 64] {
        let xq = quantized(&mut rng, nv, nb);
        let mut y = vec![0f32; nv * rows];
        let macs = (rows * nb * QK * nv) as f64;
        let mut pk = vec![neon::PackedQ6::default(); neon::pack_q6_len(nv, nb)];
        neon::pack_q6(&xq.k, nv, &mut pk);
        // SAFETY: I8MM checked; rows a multiple of 4; y holds nv x rows; lay holds rows / 4 quads
        let g = time(&mut || unsafe { neon::gemm_q6k(&w, rb, rows, &pk, nv, nb, y.as_mut_ptr(), rows) });
        let d = time(&mut || unsafe { neon::q6k_matmul(&w, rb, rows, &xq.k, nv, y.as_mut_ptr(), rows) });
        let l = time(&mut || unsafe { neon::gemm_q6_lay(&lay, rows, &pk, nv, nb, y.as_mut_ptr(), rows) });
        let mut line = format!(
            "nv {nv:3}: Q6_K gemm {:6.1} matmul {:6.1} lay {:6.1}",
            macs / g / 1e9,
            macs / d / 1e9,
            macs / l / 1e9
        );
        if nv <= 3 {
            // SAFETY: as above
            let s = time(&mut || unsafe { neon::q6_lay_matmul(&lay, rows, &xq.k, nv, y.as_mut_ptr(), rows) });
            line += &format!(" lay-matmul {:6.1}", macs / s / 1e9);
        }
        println!("{line}  (GMAC/s)");
    }
}

/// An ignored benchmark: Q3_K rows (512 x 2048) one thread, GMAC/s: q3k_matmul over the source, gemm_q3_lay and
/// q3k_lay_matmul over q3k_lay4's layout, with Q6_K's gemm_q6k for scale. cargo test --release -p torc-kernels --test
/// parity bench_q3 -- --ignored --nocapture
#[cfg(target_arch = "aarch64")]
#[test]
#[ignore]
fn bench_q3() {
    if !native() || !std::arch::is_aarch64_feature_detected!("i8mm") {
        return;
    }
    use kernels::neon;
    let mut rng = Rng(11);
    let (rows, nb) = (512usize, 8usize);
    let time = |f: &mut dyn FnMut()| {
        f();
        let t = std::time::Instant::now();
        let mut n = 0u32;
        while t.elapsed().as_secs_f64() < 0.4 {
            f();
            n += 1;
        }
        t.elapsed().as_secs_f64() / n as f64
    };
    let (w, rb) = weights(&mut rng, 11, rows, nb);
    let (w6, rb6) = weights(&mut rng, 14, rows, nb);
    let quad = nb * neon::Q3_LAY_BYTES;
    let mut lay = vec![0u8; rows / 4 * quad];
    for r in (0..rows).step_by(4) {
        neon::q3k_lay4(&w[r * rb..], rb, nb, &mut lay[r / 4 * quad..(r / 4 + 1) * quad]);
    }
    for nv in [1usize, 2, 3, 4, 8, 16, 32, 64] {
        let xq = quantized(&mut rng, nv, nb);
        let mut y = vec![0f32; nv * rows];
        let macs = (rows * nb * QK * nv) as f64;
        let mut pk = vec![neon::PackedQ6::default(); neon::pack_q6_len(nv, nb)];
        neon::pack_q6(&xq.k, nv, &mut pk);
        // SAFETY: I8MM checked; rows a multiple of 4; y holds nv x rows; lay holds rows / 4 quads
        let d = time(&mut || unsafe { neon::q3k_matmul(&w, rb, rows, &xq.k, nv, y.as_mut_ptr(), rows) });
        let l = time(&mut || unsafe { neon::gemm_q3_lay(&lay, rows, &pk, nv, nb, y.as_mut_ptr(), rows) });
        let g6 = time(&mut || unsafe { neon::gemm_q6k(&w6, rb6, rows, &pk, nv, nb, y.as_mut_ptr(), rows) });
        let mut line = format!(
            "nv {nv:3}: Q3_K matmul {:6.1} lay {:6.1}  (Q6_K gemm {:6.1})",
            macs / d / 1e9,
            macs / l / 1e9,
            macs / g6 / 1e9
        );
        if nv <= 3 {
            // SAFETY: as above
            let s = time(&mut || unsafe { neon::q3k_lay_matmul(&lay, rows, &xq.k, nv, y.as_mut_ptr(), rows) });
            line += &format!(" lay-matmul {:6.1}", macs / s / 1e9);
        }
        println!("{line}  (GMAC/s)");
    }
}

/// An ignored benchmark: one vector against many matrices that cannot stay in cache (256 Q4_K / Q5_K matrices of
/// 512 x 2048, ~150 / 180 MB, split over 8 threads): the decode case, where the weights stream from RAM.
/// q45k_matmul over the source against q45k_lay_matmul over the layout, GB/s of weights read and GMAC/s.
/// cargo test --release -p torc-kernels --test parity bench_q45k_ram -- --ignored --nocapture
#[cfg(target_arch = "aarch64")]
#[test]
#[ignore]
fn bench_q45k_ram() {
    bench_q45k_ram_body();
}

/// An ignored benchmark: q45k_lay_matmul, 1 vector, Q4_K and Q5_K, T pinned threads (1, 2, 4, 6, 8) over the same work
/// from RAM (256 matrices) and from cache (4 matrices, reread): whether Q5_K's flat 4-to-8-thread rate is the memory
/// side (cache scales, RAM does not) or the cores (both flat). cargo test --release -p torc-kernels --test parity
/// bench_q45k_q5_scale -- --ignored --nocapture
#[cfg(target_arch = "aarch64")]
#[test]
#[ignore]
fn bench_q45k_q5_scale() {
    if !native() || !std::arch::is_aarch64_feature_detected!("i8mm") {
        return;
    }
    use std::sync::atomic::{AtomicUsize, Ordering};
    #[cfg(windows)]
    unsafe extern "system" {
        fn SetThreadAffinityMask(h: *mut core::ffi::c_void, mask: usize) -> usize;
        fn GetCurrentThread() -> *mut core::ffi::c_void;
    }
    let (rows, nb, nm) = (512usize, 8usize, 256usize);
    // TORC_BENCH_OFF=o: thread th pinned to CPU (th + o) % 8 (which cores do the work)
    let off: usize = kernels::switches::num("TORC_BENCH_OFF").unwrap_or(0);
    #[cfg(not(windows))]
    let _ = off;
    let mut rng = Rng(23);
    let xq = quantized(&mut rng, 1, nb);
    for ty in [12u32, 13] {
        let five = ty == 13;
        let quad = nb * kernels::neon::q45k_lay_bytes(five);
        let (w, rb) = weights(&mut rng, ty, rows, nb);
        let mut one = vec![0u8; rows / 4 * quad];
        for r in (0..rows).step_by(4) {
            kernels::neon::q45k_lay4(five, &w[r * rb..], rb, nb, &mut one[r / 4 * quad..(r / 4 + 1) * quad]);
        }
        let lay: Vec<u8> = (0..nm).flat_map(|_| one.iter().copied()).collect();
        let mb = one.len();
        let mut line = format!("{}:", if five { "Q5_K" } else { "Q4_K" });
        for (label, mats) in [("RAM", nm), ("cache", 4usize)] {
            line += &format!("  {label}");
            for nt in [1usize, 2, 4, 6, 8] {
                // 16 passes over the work a spawn, so the threads' start-up is a small part of a run
                let (reps, per) = (16usize, nm * rows / 16);
                let tasks = reps * per;
                let run = || {
                    let next = AtomicUsize::new(0);
                    let lay = &lay[..];
                    std::thread::scope(|s| {
                        for th in 0..nt {
                            #[cfg(not(windows))]
                            let _ = th;
                            let (next, xq) = (&next, &xq);
                            s.spawn(move || {
                                #[cfg(windows)]
                                // SAFETY: the calling thread's own affinity
                                unsafe {
                                    SetThreadAffinityMask(GetCurrentThread(), 1usize << ((th + off) % 8))
                                };
                                let mut y = [0f32; 16];
                                loop {
                                    let t = next.fetch_add(1, Ordering::Relaxed);
                                    if t >= tasks {
                                        break;
                                    }
                                    let t = t % per;
                                    let (m, r0) = ((t / (rows / 16)) % mats, t % (rows / 16) * 16);
                                    let at = m * mb + r0 / 4 * quad;
                                    // SAFETY: DotProd (native); 16 rows = 4 quads of matrix m; y holds 16
                                    unsafe {
                                        kernels::neon::q45k_lay_matmul(
                                            five,
                                            &lay[at..at + 4 * quad],
                                            16,
                                            &xq.k,
                                            1,
                                            y.as_mut_ptr(),
                                            16,
                                        )
                                    };
                                }
                                std::hint::black_box(&y);
                            });
                        }
                    });
                };
                run();
                let t = std::time::Instant::now();
                let mut k = 0;
                while t.elapsed().as_secs_f64() < 0.8 {
                    run();
                    k += 1;
                }
                let s = t.elapsed().as_secs_f64() / k as f64;
                line += &format!(" {nt}:{:5.1}", (reps * nm * rows * nb * QK) as f64 / s / 1e9);
            }
        }
        println!("{line}  (GMAC/s by pinned threads)");
    }
}

#[cfg(target_arch = "aarch64")]
fn bench_q45k_ram_body() {
    if !native() || !std::arch::is_aarch64_feature_detected!("i8mm") {
        return;
    }
    let (rows, nb, nm) = (512usize, 8usize, 256usize);
    // TORC_BENCH_NT=t: threads (default 8; nm must divide by it)
    let nt: usize = kernels::switches::num("TORC_BENCH_NT").unwrap_or(8);
    assert!(nt > 0 && nm % nt == 0, "TORC_BENCH_NT={nt}: the {nm} matrices must split evenly over the threads");
    let mut rng = Rng(11);
    let xq = quantized(&mut rng, 1, nb);
    for ty in [12u32, 13] {
        let five = ty == 13;
        let quad = nb * kernels::neon::q45k_lay_bytes(five);
        let mats: Vec<(Vec<u8>, usize, Vec<u8>)> = (0..nm)
            .map(|_| {
                let (w, rb) = weights(&mut rng, ty, rows, nb);
                let mut lay = vec![0u8; rows / 4 * quad];
                for r in (0..rows).step_by(4) {
                    kernels::neon::q45k_lay4(five, &w[r * rb..], rb, nb, &mut lay[r / 4 * quad..(r / 4 + 1) * quad]);
                }
                (w, rb, lay)
            })
            .collect();
        let run = |lay: bool| {
            let t = std::time::Instant::now();
            let mut passes = 0;
            while t.elapsed().as_secs_f64() < 1.0 {
                std::thread::scope(|s| {
                    for c in mats.chunks(nm / nt) {
                        let xq = &xq;
                        s.spawn(move || {
                            let mut y = vec![0f32; rows];
                            for (w, rb, l) in c {
                                // SAFETY: DotProd (native); y holds rows
                                unsafe {
                                    if lay {
                                        kernels::neon::q45k_lay_matmul(five, l, rows, &xq.k, 1, y.as_mut_ptr(), rows)
                                    } else {
                                        kernels::neon::q45k_matmul(five, w, *rb, rows, &xq.k, 1, y.as_mut_ptr(), rows)
                                    }
                                }
                            }
                            std::hint::black_box(&y);
                        });
                    }
                });
                passes += 1;
            }
            t.elapsed().as_secs_f64() / passes as f64
        };
        let (src_b, lay_b) = (
            mats.iter().map(|m| m.0.len()).sum::<usize>() as f64,
            mats.iter().map(|m| m.2.len()).sum::<usize>() as f64,
        );
        let macs = (nm * rows * nb * QK) as f64;
        let (s0, s1) = (run(false), run(true));
        println!(
            "{} RAM, 1 vector, {} threads: source {:5.1} GB/s {:5.1} GMAC/s | layout {:5.1} GB/s {:5.1} GMAC/s ({:.0} vs {:.0} MB)",
            if five { "Q5_K" } else { "Q4_K" },
            nt,
            src_b / s0 / 1e9,
            macs / s0 / 1e9,
            lay_b / s1 / 1e9,
            macs / s1 / 1e9,
            src_b / 1e6,
            lay_b / 1e6
        );
    }
}

/// An ignored benchmark: x86-64 Q4_K / Q5_K rows (512 x 2048) one thread, GMAC/s: x86mm (a row's block for up to 4
/// vectors at a time) against q45k_gemm8 (8 rows in the lanes, VNNI). cargo test --release -p torc-kernels --test
/// parity bench_q45k_x86 -- --ignored --nocapture
#[cfg(all(target_arch = "x86_64", target_feature = "avx2", target_feature = "fma", target_feature = "f16c"))]
#[test]
#[ignore]
fn bench_q45k_x86() {
    if kernels::x86mm::vnni() == 0 {
        return;
    }
    let mut rng = Rng(5);
    let (rows, nb) = (512usize, 8usize);
    let time = |f: &mut dyn FnMut()| {
        f();
        let t = std::time::Instant::now();
        let mut n = 0u32;
        while t.elapsed().as_secs_f64() < 0.4 {
            f();
            n += 1;
        }
        t.elapsed().as_secs_f64() / n as f64
    };
    for nv in [1usize, 2, 4, 8, 16, 32, 64] {
        let xq = quantized(&mut rng, nv, nb);
        let mut y = vec![0f32; nv * rows];
        let macs = (rows * nb * QK * nv) as f64;
        let mut line = format!("nv {nv:3}:");
        for ty in [12u32, 13] {
            let (w, rb) = weights(&mut rng, ty, rows, nb);
            let d = time(&mut || {
                // SAFETY: the build's target features; y holds nv x rows
                unsafe { kernels::x86mm::matmul(ty, &w, rb, rows, xq.view(), nv, y.as_mut_ptr(), rows) }
            });
            // SAFETY: AVX-VNNI checked; rows a multiple of 8; y holds nv x rows
            let g = time(&mut || unsafe {
                kernels::x86::q45k_gemm8(ty == 13, &w, rb, rows, &xq.k, nv, y.as_mut_ptr(), rows)
            });
            line += &format!(
                "  {} matmul {:6.1} gemm8 {:6.1}",
                if ty == 12 { "Q4_K" } else { "Q5_K" },
                macs / d / 1e9,
                macs / g / 1e9
            );
        }
        println!("{line}  (GMAC/s)");
    }
}

/// An ignored benchmark: the portable tier over the types that have no vector kernel (512 x 2048 rows, one thread),
/// GMAC/s per type. The row is the shape of a real projection and the nv values are a decoded token, a small batch
/// and a prefill block. cargo test --release -p torc-kernels --test parity bench_portable -- --ignored --nocapture
#[cfg(any(
    target_arch = "aarch64",
    all(target_arch = "x86_64", target_feature = "avx2", target_feature = "fma", target_feature = "f16c")
))]
#[test]
#[ignore]
fn bench_portable_quants() {
    let mut rng = Rng(11);
    let (rows, nb) = (512usize, 8usize);
    let time = |f: &mut dyn FnMut()| {
        f();
        let t = std::time::Instant::now();
        let mut n = 0u32;
        while t.elapsed().as_secs_f64() < 0.4 {
            f();
            n += 1;
        }
        t.elapsed().as_secs_f64() / n as f64
    };
    let names: [(u32, &str); 7] = [
        (10, "Q2_K  "),
        (16, "IQ2XXS"),
        (17, "IQ2_XS"),
        (18, "IQ3XXS"),
        (22, "IQ2_S "),
        (29, "IQ1_M "),
        (42, "Q2_0  "),
    ];
    for (ty, name) in names {
        let (w, rb) = weights(&mut rng, ty, rows, nb);
        let mut line = format!("{name}:");
        for nv in [1usize, 2, 4, 8, 16, 32, 64] {
            let xq = quantized(&mut rng, nv, nb);
            let mut y = vec![0f32; nv * rows];
            let macs = (rows * nb * QK * nv) as f64;
            let d = time(&mut || portable(ty, &w, rb, rows, xq.view(), nv, &mut y));
            line += &format!(" nv {nv:3} {:6.2}", macs / d / 1e9);
        }
        println!("{line}  (GMAC/s)");
    }
}

/// The formats asked of ggml itself, not of this crate's reading of them. With TORC_GGML_REF set to the program
/// scripts/ggml_ref.sh builds from a ggml checkout, the blocks above go through both: every weight must decode to the
/// same float bits, and every product must match ggml's scalar definition within float rounding. The test says out loud
/// that it did nothing when the variable is unset, so a machine without a ggml checkout still passes.
#[cfg(any(
    target_arch = "aarch64",
    all(target_arch = "x86_64", target_feature = "avx2", target_feature = "fma", target_feature = "f16c")
))]
#[test]
fn ggml_decodes_the_same_blocks() {
    use std::collections::BTreeMap;
    use std::io::Write;
    let harness = match std::env::var("TORC_GGML_REF") {
        Ok(h) if !h.is_empty() => h,
        _ => {
            eprintln!("TORC_GGML_REF is not set: not asking ggml (scripts/ggml_ref.sh builds that harness)");
            return;
        }
    };
    let dir = std::env::temp_dir().join(format!("torc-ggml-ref-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let (ip, op) = (dir.join("in.bin"), dir.join("out.bin"));

    // Every index table, walked in full: a row of `grid_len(ty)` blocks whose block j asks entry
    // j in every slot of that block. Random blocks of the size above cover a handful of entries
    // out of iq1s_grid's 2048 and iq2s_grid's 1024, and an entry copied wrong out of
    // ggml-common.h then goes unmeasured. Q2_K has no table: its values come from the scale
    // fields, which the random rows already vary.
    // Where an index lives, exactly as the kernels read it (all verified bit-exact against ggml):
    // iq2_xxs and iq3_xxs: one byte at 2 + slot. iq2_xs: a u16 at 2 + 2*slot, low 9 bits.
    // iq2_s: 8 low bits at 2 + slot, 2 high bits in qh[slot/4] at bit 2*(slot%4).
    // iq1_m: 8 low bits at slot, 3 high bits in qh[2*(slot/4) + (slot%4)/2] at bit 4*(slot%2).
    fn grid_len(ty: u32) -> usize {
        match ty {
            16 | 18 => 256, // iq2xxs_grid, iq3xxs_grid
            17 => 512,      // iq2xs_grid
            22 => 1024,     // iq2s_grid
            29 => 2048,     // iq1s_grid
            _ => 0,
        }
    }
    fn slots_of(ty: u32) -> usize {
        match ty {
            16 | 18 => 64,
            17 | 22 | 29 => 32,
            _ => 0,
        }
    }
    fn force_index(ty: u32, blk: &mut [u8], slot: usize, v: usize) {
        match ty {
            16 | 18 => blk[2 + slot] = v as u8,
            17 => {
                let at = 2 + 2 * slot;
                blk[at] = (v & 0xff) as u8;
                blk[at + 1] = (v >> 8) as u8;
            }
            22 => {
                let (ib, l) = (slot / 4, slot % 4);
                blk[2 + slot] = (v & 0xff) as u8;
                let b = &mut blk[66 + ib];
                let sh = 2 * l;
                *b = (*b & !(3 << sh)) | ((((v >> 8) & 3) as u8) << sh);
            }
            29 => {
                let (ib, l) = (slot / 4, slot % 4);
                blk[slot] = (v & 0xff) as u8;
                let b = &mut blk[32 + 2 * ib + l / 2];
                let sh = 4 * (l % 2);
                *b = (*b & !(7 << sh)) | ((((v >> 8) & 7) as u8) << sh);
            }
            _ => {}
        }
    }

    // every type the portable kernels carry: one, three and eight blocks, four rows each
    let mut plan: Vec<(u32, usize, bool)> = Vec::new();
    for ty in [10u32, 16, 17, 18, 22, 29, 42] {
        for nb in [1usize, 3, 8] {
            for _ in 0..4 {
                plan.push((ty, nb, false));
            }
        }
        if grid_len(ty) > 0 {
            plan.push((ty, grid_len(ty), true));
        }
    }
    let mut rng = Rng(0x2d496b1e5f3c0a77);
    let (mut inputs, mut req) = (Vec::new(), std::fs::File::create(&ip).unwrap());
    req.write_all(b"TORCREF1").unwrap();
    req.write_all(&(plan.len() as u32).to_le_bytes()).unwrap();
    let mut written: BTreeMap<u32, std::collections::BTreeSet<usize>> = BTreeMap::new();
    for &(ty, nb, cover) in &plan {
        let (bs, ..) = geometry(ty);
        let (mut w, rb) = weights(&mut rng, ty, 1, nb);
        if cover {
            // block b of the row asks table entry b, in every slot the type has
            for b in 0..nb {
                let blk = &mut w[b * bs..(b + 1) * bs]; // rb is the whole row; bs is one block
                for s in 0..slots_of(ty) {
                    force_index(ty, blk, s, b);
                }
                written.entry(ty).or_default().insert(b);
            }
        }
        let xq = quantized(&mut rng, 1, nb);
        // the bytes of the whole row, not of one block: Q2_0's blocks are 64 wide, so a row of nb units holds
        // 4*nb of them and a per-block count would hand the harness a third of the row
        for n in [ty, rb as u32, nb as u32] {
            req.write_all(&n.to_le_bytes()).unwrap();
        }
        req.write_all(&w).unwrap();
        for b in &xq.k {
            req.write_all(&b.d.to_le_bytes()).unwrap();
            for &v in &b.qs {
                req.write_all(&[v as u8]).unwrap();
            }
            for &s in &b.bsums {
                req.write_all(&s.to_le_bytes()).unwrap();
            }
        }
        inputs.push((w, rb, xq));
    }
    req.flush().unwrap();
    drop(req);
    let ran = std::process::Command::new(&harness).arg(&ip).arg(&op).status();
    assert!(ran.map(|s| s.success()).unwrap_or(false), "the ggml reference harness {harness} did not run");

    let data = std::fs::read(&op).unwrap();
    assert_eq!(&data[..8], b"TORCOUT1", "the reference answer is not in the form expected");
    let mut c = 12; // past the magic and the record count
    assert_eq!(u32::from_le_bytes(data[8..12].try_into().unwrap()) as usize, plan.len(), "wrong number of answers");
    let mut report: BTreeMap<u32, (usize, f64, usize)> = BTreeMap::new();
    for (i, &(ty, nb, _)) in plan.iter().enumerate() {
        let n = nb * QK;
        let deq: Vec<f32> =
            data[c..c + 4 * n].chunks_exact(4).map(|b| f32::from_le_bytes(b.try_into().unwrap())).collect();
        c += 4 * n;
        let dot = f32::from_le_bytes(data[c..c + 4].try_into().unwrap());
        c += 4;
        let (w, rb, xq) = &inputs[i];

        // the same bytes through this crate's decoder: ggml's values bit for bit, or the tables and the reading of them
        // differ somewhere a model would feel.
        let mut mine = vec![0f32; n];
        assert!(kernels::dequant::dequantize(ty, w, &mut mine), "type {ty}");
        for (j, (&g, &x)) in mine.iter().zip(&deq).enumerate() {
            assert_eq!(g.to_bits(), x.to_bits(), "type {ty} row {i} value {j}: this crate reads {g}, ggml reads {x}");
        }

        // and the product, which the two accumulate in different orders
        let mut y = [0f32; 1];
        if ty == 42 {
            // ggml's q8_0 scale is fp16 where this crate keeps it in f32, so this type is fed the same integers at
            // a scale of one on both sides: the weights, the unpacking and the integer dots are then exact on both.
            // The activation scale itself is covered by the f64 reference test, which uses the real groups.
            let g: Vec<kernels::Groups32> =
                xq.k.iter()
                    .map(|b| {
                        let mut g = kernels::Groups32::default();
                        g.qs.copy_from_slice(&b.qs);
                        // the sums of a q8_K block are per 16 and of a q8_0 group per 32; not used by this kernel
                        g.d = [1.0; 8];
                        g
                    })
                    .collect();
            kernels::q2_0_matmul_scalar(w, *rb, 1, &g, 1, &mut y, 1);
        } else {
            portable(ty, w, *rb, 1, xq.view(), 1, &mut y);
        }
        let mut mag = 0f64;
        for (j, &wi) in deq.iter().enumerate() {
            let b = &xq.k[j / QK];
            let d = if ty == 42 { 1.0 } else { b.d as f64 }; // the q2_0 groups go across at unit scale
            mag += (wi as f64 * (d * b.qs[j % QK] as f64)).abs();
        }
        let rel = (y[0] as f64 - dot as f64).abs() / (mag + 1e-30);
        let e = report.entry(ty).or_insert((0, 0.0, 0));
        e.0 += 1;
        e.1 = e.1.max(rel);
        e.2 += (y[0].to_bits() == dot.to_bits()) as usize;
        assert!(
            rel <= 1e-4,
            "type {ty} row {i} of {nb} blocks: {} where ggml has {dot} ({rel:.2} of the term sum)",
            y[0]
        );
    }
    for (ty, (rows, worst, bits)) in &report {
        println!(
            "type {ty:3}: {rows} rows: every weight identical to ggml's, {bits}/{rows} products identical to ggml's bits, worst difference {worst:.2e} of the term sum"
        );
    }
    // the tables themselves: every entry of every index table asked of ggml at least once
    for ty in [16u32, 17, 18, 22, 29] {
        let got = written.get(&ty).map(|s| s.len()).unwrap_or(0);
        assert_eq!(got, grid_len(ty), "type {ty}: only {got} of the {} table entries were asked", grid_len(ty));
        println!("type {ty:3}: all {got} index-table entries asked of ggml, each in every slot of its block");
    }
}

/// An ignored benchmark: the IQ grid vector kernels against the scalar ones they replace (IQ3_S's existing vector
/// kernel alongside for scale), 512 rows x 2048 wide, one thread, GMAC/s.
/// cargo test --release -p torc-kernels --test parity bench_iq_grid -- --ignored --nocapture
#[cfg(any(
    target_arch = "aarch64",
    all(target_arch = "x86_64", target_feature = "avx2", target_feature = "fma", target_feature = "f16c")
))]
#[test]
#[ignore]
fn bench_iq_grid() {
    if !native() {
        return;
    }
    let mut rng = Rng(0x1a2b_3c4d);
    let (rows, nb) = (512usize, 8usize);
    let time = |f: &mut dyn FnMut()| {
        f();
        let t = std::time::Instant::now();
        let mut n = 0u32;
        while t.elapsed().as_secs_f64() < 0.4 {
            f();
            n += 1;
        }
        t.elapsed().as_secs_f64() / n as f64
    };
    for ty in [16u32, 17, 18, 22, 29, 21, 23, 11] {
        let (w, rb) = weights(&mut rng, ty, rows, nb);
        for nv in [1usize, 2, 4, 8, 16, 64] {
            let xq = quantized(&mut rng, nv, nb);
            let macs = (rows * nb * QK * nv) as f64;
            let f = time(&mut || {
                std::hint::black_box(matmul(ty, &w, rb, rows, xq.view(), nv));
            });
            let mut line = format!("type {ty:2} nv {nv:2}: vector {:6.2}", macs / f / 1e9);
            if !matches!(ty, 11 | 21 | 23) {
                let mut y = vec![0f32; nv * rows];
                let s = time(&mut || portable(ty, &w, rb, rows, xq.view(), nv, &mut y));
                line += &format!("  scalar {:6.2}  x{:.1}", macs / s / 1e9, s / f);
            }
            // ARM with I8MM: the SMMLA rows (gemm_iqg) over the same vectors, packing included
            #[cfg(target_arch = "aarch64")]
            if ty != 11 && nv >= 2 && std::arch::is_aarch64_feature_detected!("i8mm") {
                use kernels::neon;
                let mut y = vec![0f32; nv * rows];
                let mut pk = vec![neon::PackedQ6::default(); neon::pack_q6_len(nv, nb)];
                let g = time(&mut || {
                    neon::pack_q6(&xq.k, nv, &mut pk);
                    // SAFETY: I8MM checked; rows a multiple of 4; pk packs xq; y holds nv x rows
                    unsafe { neon::gemm_iqg(ty, &w, rb, rows, &pk, nv, nb, y.as_mut_ptr(), rows) };
                });
                line += &format!("  smmla {:6.2}", macs / g / 1e9);
            }
            // ARM: IQ3_S and IQ3_XXS laid out as nibbles (iq3s_lay4, iq3xxs_lay4), 1-3 vectors through
            // iq3s_lay_matmul / iq3xxs_lay_matmul, 2 and up through SMMLA (gemm_iq3s_lay / gemm_iq3xxs_lay, packing
            // included)
            #[cfg(target_arch = "aarch64")]
            if ty == 21 || ty == 18 {
                use kernels::neon;
                let lb = neon::IQ3S_LAY_BLOCK;
                let mut lay = vec![0u8; rows * nb * lb];
                for (q, o) in lay.chunks_mut(4 * nb * lb).enumerate() {
                    if ty == 21 {
                        neon::iq3s_lay4(&w[4 * q * rb..], rb, nb, o);
                    } else {
                        neon::iq3xxs_lay4(&w[4 * q * rb..], rb, nb, o);
                    }
                }
                let mut y = vec![0f32; nv * rows];
                if nv <= 3 {
                    // SAFETY: DotProd (native); rows a multiple of 4; y holds nv x rows
                    let g = time(&mut || unsafe {
                        if ty == 21 {
                            neon::iq3s_lay_matmul(&lay, rows, &xq.k, nv, y.as_mut_ptr(), rows)
                        } else {
                            neon::iq3xxs_lay_matmul(&lay, rows, &xq.k, nv, y.as_mut_ptr(), rows)
                        }
                    });
                    line += &format!("  lay {:6.2}", macs / g / 1e9);
                }
                if nv >= 2 && std::arch::is_aarch64_feature_detected!("i8mm") {
                    let mut pk = vec![neon::PackedQ6::default(); neon::pack_q6_len(nv, nb)];
                    let g = time(&mut || {
                        neon::pack_q6(&xq.k, nv, &mut pk);
                        // SAFETY: I8MM checked; rows a multiple of 4; pk packs xq; y holds nv x rows
                        unsafe {
                            if ty == 21 {
                                neon::gemm_iq3s_lay(&lay, rows, &pk, nv, nb, y.as_mut_ptr(), rows)
                            } else {
                                neon::gemm_iq3xxs_lay(&lay, rows, &pk, nv, nb, y.as_mut_ptr(), rows)
                            }
                        };
                    });
                    line += &format!("  smmla-lay {:6.2}", macs / g / 1e9);
                }
            }
            // x86 with VNNI: 8 rows in the lanes (iq_gemm8)
            #[cfg(target_arch = "x86_64")]
            if nv >= 2 && kernels::x86mm::vnni() > 0 {
                let mut y = vec![0f32; nv * rows];
                // SAFETY: VNNI checked; rows a multiple of 8; y holds nv x rows
                let g = time(&mut || unsafe {
                    kernels::x86mm::iq_gemm8(ty, &w, rb, rows, &xq.k, nv, y.as_mut_ptr(), rows)
                });
                line += &format!("  gemm8 {:6.2}", macs / g / 1e9);
            }
            println!("{line}  (GMAC/s)");
        }
    }
}
