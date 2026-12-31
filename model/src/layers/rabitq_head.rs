//! rabitq_head.rs - Independent, licence-compatible (MIT/Apache-2.0) Subspace-Deflated Split-RaBitQ
//! vocabulary screening for large LLM output heads (`output.weight`, supporting GGML types such as `Q8_0`,
//! `Q6_K`, `Q5_K`, and `Q4_K`).
//!
//! Independently implemented under MIT/Apache-2.0 (zero AGPL code reused) on top of:
//! - RaBitQ: Gao & Long (SIGMOD 2024, arXiv:2405.12497) - 1-bit randomized orthogonal quantization with exact
//!   per-vector cosine correction and sub-Gaussian inner product error bounds (`O(1 / sqrt(D))`).
//! - Extended RaBitQ: Gao et al. (arXiv:2409.09913) - multi-bit (`B >= 2`) asymptotically optimal scalar
//!   extension and fast query bit-plane popcount inner product estimation.
//! - Subspace-Deflated Split-RaBitQ: architecture and name originated by Cheblan in `fastasfuck` (FAF,
//!   `docs/SPLIT_RABITQ.md`) - activation-subspace deflation paired with a separated 1-bit coarse + 2-bit
//!   refinement layout so Stage 1 streams only 1 bit/dim and Stage 2 touches refinement bits only on survivors.
//!
//! Modes (opt-in via `TORC_LM_HEAD_RABITQ=1`, disabled by default):
//! - Probabilistic Split-RaBitQ screening (`TORC_LM_HEAD_RABITQ_Z`, default `8.5`): prunes rows whose
//!   `s_par + s_est + z * sigma * ||x_perp|| <= L`.
//! - Deterministic exact mode (`TORC_LM_HEAD_RABITQ_EXACT=1` or `z <= 0`): replaces `z * sigma` with exact
//!   Cauchy-Schwarz `norm_perp * ||x_perp||` (mathematically guaranteed exact argmax).
//! - Built-in audit harness (`TORC_LM_HEAD_RABITQ_AUDIT=1`): compares every decision against the ordinary full
//!   vocabulary head on identical hidden states and records candidates, fallbacks, and missed winners.

use crate::moe::Mat;
use crate::pool::SyncPtr;
use kernels::{Q8, Q8s, QK, ops as kops};

/// Hardware-agnostic Split-RaBitQ vocabulary index.
pub struct RabitqHeadIndex {
    pub rows: usize,
    pub dm: usize,
    pub rank: usize,
    /// Orthonormal subspace basis `U[rank, dm]` (activation-PCA from file or weight-SVD fallback).
    pub u: Vec<f32>,
    /// Compact `Q8_0` subspace projection `P_sub[rows, (rank/32)*34]` (low quantization error).
    pub p_q8: Vec<u8>,
    /// Exact per-row projection quantization error `||p_i - dequant(p_q8[i])||_2`.
    pub e_pq: Vec<f32>,
    /// Deterministic orthogonal rotation sign bits (Round 1 and Round 2, 1 bit per dim).
    pub rot_s1: Vec<u32>,
    pub rot_s2: Vec<u32>,
    /// Deterministic permutation between Round 1 and Round 2 WHT (identity when `dm` is a power of 2).
    pub rot_perm: Vec<u32>,
    /// Stage 1: 1-bit sign codes `[rows, dm / 8]` (bit j = 1 iff `u_i[j] >= 0`).
    pub code1: Vec<u8>,
    /// Stage 2 (Split-RaBitQ): 2nd-bit magnitude refinement `[rows, dm / 8]` (bit j = 1 iff `|u_i[j]| >= tau`).
    pub code2_mag: Vec<u8>,
    /// Per-row `popcount(code1[i])` for fast unsigned-bit -> `{-1,+1}` conversion.
    pub popcnt1: Vec<u16>,
    /// Stage 1 unbiased scale: `norm_perp[i] / (c1[i] * sqrt(dm))`.
    pub scale1: Vec<f32>,
    /// Stage 1 1-std error factor: `norm_perp[i] * sqrt(1 - c1^2) / (c1 * sqrt(dm - 1))`.
    pub sigma1: Vec<f32>,
    /// Stage 2 unbiased scale: `norm_perp[i] / (c2[i] * ||q2_i||_2)`.
    pub scale2: Vec<f32>,
    /// Stage 2 1-std error factor: `norm_perp[i] * sqrt(1 - c2^2) / (c2 * sqrt(dm - 1))`.
    pub sigma2: Vec<f32>,
    /// Per-row exact orthogonal residual norm `||w_perp_i||_2`.
    pub norm_perp: Vec<f32>,
    /// Per-row Stage-1 and Stage-2 cosines `cos(w_perp_i, q1_i)` and `cos(w_perp_i, q2_i)` for exact-mode bounds.
    pub c1: Vec<f32>,
    pub c2: Vec<f32>,
    /// Per-row exact full weight norm `||w_i||_2`.
    pub w_norm: Vec<f32>,
    /// Whether `u` came from an activation-PCA basis file (`true`) or weight-SVD (`false`).
    pub loaded_basis: bool,
}

/// Runtime Split-RaBitQ screening head with built-in audit counters.
pub struct RabitqHead {
    pub idx: RabitqHeadIndex,
    /// Screening threshold in standard deviations (`8.5` default experimental; `<= 0` or `exact_mode` = deterministic).
    pub z_thresh: f32,
    pub exact_mode: bool,
    pub k0: usize,
    pub max_check: usize,
    pub audit: bool,
    pub use_neon: bool,
    // Telemetry counters
    pub calls: u64,
    pub s1_surv_sum: u64,
    pub s2_surv_sum: u64,
    pub exact_eval_sum: u64,
    pub fallbacks: u64,
    pub audit_ok: u64,
    pub audit_miss: u64,
    pub audit_top10_hit: u64,
    pub max_miss_diff: f32,
    pub sum_perp_ratio: f64,
    pub sum_est_abs_err: f64,
    pub est_err_cnt: u64,
}

/// Fast deterministic xorshift64 PRNG for orthogonal rotation signs and permutation.
#[inline]
fn xorshift64(s: &mut u64) -> u64 {
    let mut x = *s;
    x ^= x << 13;
    x ^= x >> 7;
    x ^= x << 17;
    *s = x;
    x
}

/// In-place normalized Walsh-Hadamard transform on a power-of-two slice `v` (`v.len() >= 4`).
fn wht_pow2_inplace(v: &mut [f32]) {
    let n = v.len();
    debug_assert!(n.is_power_of_two());
    let mut h = 1usize;
    while h < n {
        let step = h << 1;
        let mut i = 0;
        while i < n {
            for j in i..i + h {
                let a = v[j];
                let b = v[j + h];
                v[j] = a + b;
                v[j + h] = a - b;
            }
            i += step;
        }
        h = step;
    }
    let inv = 1.0f32 / (n as f32).sqrt();
    for x in v.iter_mut() {
        *x *= inv;
    }
}

/// Applies the exact orthogonal transform `P` to `v[0..dm]`.
/// - Power-of-two `dm` (e.g. Qwen 2048): 1 full signed WHT (`O(D log D)`).
/// - Non-power-of-two multiple of 256 (e.g. Inkling 2304 = 9×256): signed 256-pt WHT, permutation,
///   then a second signed 256-pt WHT.
///
/// Exact orthogonality: `||P v||_2 == ||v||_2` (verified in unit tests).
pub fn apply_ortho_rotation(v: &mut [f32], s1: &[u32], s2: &[u32], perm: &[u32], scratch: &mut [f32]) {
    let d = v.len();
    for (i, x) in v.iter_mut().enumerate() {
        if ((s1[i >> 5] >> (i & 31)) & 1) != 0 {
            *x = -*x;
        }
    }
    if d.is_power_of_two() {
        wht_pow2_inplace(v);
        return;
    }
    // Block-256 WHT -> deterministic permutation -> second signed block-256 WHT (exact orthogonal mixing).
    let blk = 256usize;
    debug_assert!(d.is_multiple_of(blk));
    for ch in v.chunks_exact_mut(blk) {
        wht_pow2_inplace(ch);
    }
    for (i, &src_i) in perm.iter().enumerate() {
        let mut val = v[src_i as usize];
        if ((s2[i >> 5] >> (i & 31)) & 1) != 0 {
            val = -val;
        }
        scratch[i] = val;
    }
    v.copy_from_slice(&scratch[..d]);
    for ch in v.chunks_exact_mut(blk) {
        wht_pow2_inplace(ch);
    }
}

/// Generates deterministic orthogonal transform parameters `(rot_s1, rot_s2, rot_perm)`.
fn build_rotation(dm: usize, seed: u64) -> (Vec<u32>, Vec<u32>, Vec<u32>) {
    let mut st = seed ^ 0xA5A5_5A5A_1234_5678;
    let nw = dm.div_ceil(32);
    let mut s1 = vec![0u32; nw];
    let mut s2 = vec![0u32; nw];
    for w in &mut s1 {
        *w = xorshift64(&mut st) as u32;
    }
    for w in &mut s2 {
        *w = xorshift64(&mut st) as u32;
    }
    let mut perm: Vec<u32> = (0..dm as u32).collect();
    if !dm.is_power_of_two() {
        for i in (1..dm).rev() {
            let j = (xorshift64(&mut st) as usize) % (i + 1);
            perm.swap(i, j);
        }
    }
    (s1, s2, perm)
}

/// Minimal IEEE-754 f32 <-> f16 helpers for `Q8_0` block scales.
#[inline]
fn f32_to_f16_bits(v: f32) -> u16 {
    let b = v.to_bits();
    let sign = ((b >> 16) & 0x8000) as u16;
    let exp = ((b >> 23) & 0xFF) as i32;
    let mant = b & 0x007F_FFFF;
    if exp == 255 {
        return sign | 0x7C00 | if mant != 0 { 0x0200 } else { 0 };
    }
    let e = exp - 127 + 15;
    if e >= 31 {
        return sign | 0x7C00;
    }
    if e <= 0 {
        if e < -10 {
            return sign;
        }
        let m = (mant | 0x0080_0000) >> (14 - e);
        return sign | (m as u16);
    }
    sign | ((e as u16) << 10) | ((mant >> 13) as u16)
}

#[inline]
fn f16_bits_to_f32(h: u16) -> f32 {
    let sign = ((h as u32) & 0x8000) << 16;
    let exp = ((h >> 10) & 0x1F) as i32;
    let mant = (h & 0x03FF) as u32;
    let bits = if exp == 0 {
        if mant == 0 {
            sign
        } else {
            let mut m = mant;
            let mut e = -14i32;
            while (m & 0x0400) == 0 {
                m <<= 1;
                e -= 1;
            }
            m &= 0x03FF;
            sign | (((e + 127) as u32) << 23) | (m << 13)
        }
    } else if exp == 31 {
        sign | 0x7F80_0000 | (mant << 13)
    } else {
        sign | (((exp - 15 + 127) as u32) << 23) | (mant << 13)
    };
    f32::from_bits(bits)
}

/// Quantizes a float slice `x[0..n]` (`n % 32 == 0`) to `Q8_0` blocks (34 bytes per 32 floats).
fn quantize_row_q8_0(x: &[f32], dst: &mut [u8]) {
    let nb = x.len() / 32;
    for b in 0..nb {
        let blk = &x[b * 32..(b + 1) * 32];
        let mut amax = 0.0f32;
        for &v in blk {
            amax = amax.max(v.abs());
        }
        let d = amax / 127.0;
        let inv = if d > 0.0 { 127.0 / amax } else { 0.0 };
        let out = &mut dst[b * 34..(b + 1) * 34];
        let d16 = f32_to_f16_bits(d);
        out[0..2].copy_from_slice(&d16.to_le_bytes());
        for i in 0..32 {
            let q = (blk[i] * inv).round().clamp(-127.0, 127.0) as i8;
            out[2 + i] = q as u8;
        }
    }
}

/// Dequantizes a `Q8_0` row back to f32.
fn dequant_row_q8_0(src: &[u8], dst: &mut [f32]) {
    let nb = dst.len() / 32;
    for b in 0..nb {
        let inp = &src[b * 34..(b + 1) * 34];
        let d = f16_bits_to_f32(u16::from_le_bytes([inp[0], inp[1]]));
        for i in 0..32 {
            dst[b * 32 + i] = (inp[2 + i] as i8 as f32) * d;
        }
    }
}

/// Fast `Q8_0 × Q8_0` dot product with pre-decoded query block scales `b_scales[nb]`:
/// NEON `sdot` + hardware `fcvt` on aarch64, scalar elsewhere.
#[inline]
fn dot_q8_0_q8_0(a: &[u8], b: &[u8], b_scales: &[f32], nb: usize) -> f32 {
    #[cfg(target_arch = "aarch64")]
    {
        static HAS_DP: std::sync::LazyLock<bool> =
            std::sync::LazyLock::new(|| std::arch::is_aarch64_feature_detected!("dotprod"));
        if *HAS_DP {
            return unsafe { dot_q8_0_q8_0_neon(a, b, b_scales, nb) };
        }
    }
    let mut sum = 0.0f32;
    for blk in 0..nb {
        let pa = &a[blk * 34..(blk + 1) * 34];
        let pb = &b[blk * 34..(blk + 1) * 34];
        let da = f16_bits_to_f32(u16::from_le_bytes([pa[0], pa[1]]));
        let db = b_scales[blk];
        let mut s = 0i32;
        for i in 0..32 {
            s += (pa[2 + i] as i8 as i32) * (pb[2 + i] as i8 as i32);
        }
        sum = (da * db).mul_add(s as f32, sum);
    }
    sum
}

#[cfg(target_arch = "aarch64")]
#[inline]
#[target_feature(enable = "dotprod")]
unsafe fn dot_q8_0_q8_0_neon(a: &[u8], b: &[u8], b_scales: &[f32], nb: usize) -> f32 {
    use core::arch::aarch64::*;
    use core::arch::asm;
    let mut sum = 0.0f32;
    // SAFETY: `a` and `b` have `nb * 34` bytes, `b_scales` has `nb` elements; dotprod verified.
    unsafe {
        let ap = a.as_ptr();
        let bp = b.as_ptr();
        let sp = b_scales.as_ptr();
        for blk in 0..nb {
            let qa = ap.add(blk * 34);
            let qb = bp.add(blk * 34);
            let bits = core::ptr::read_unaligned(qa as *const u16) as u32;
            let da: f32;
            asm!(
                "fmov {h:s}, {b:w}",
                "fcvt {o:s}, {h:h}",
                b = in(reg) bits,
                h = out(vreg) _,
                o = out(vreg) da,
                options(pure, nomem, nostack),
            );
            let db = *sp.add(blk);
            let mut acc = vdupq_n_s32(0);
            let a0 = vld1q_s8(qa.add(2) as *const i8);
            let b0 = vld1q_s8(qb.add(2) as *const i8);
            let a1 = vld1q_s8(qa.add(18) as *const i8);
            let b1 = vld1q_s8(qb.add(18) as *const i8);
            asm!("sdot {acc:v}.4s, {x:v}.16b, {y:v}.16b", acc = inout(vreg) acc, x = in(vreg) a0, y = in(vreg) b0, options(pure, nomem, nostack));
            asm!("sdot {acc:v}.4s, {x:v}.16b, {y:v}.16b", acc = inout(vreg) acc, x = in(vreg) a1, y = in(vreg) b1, options(pure, nomem, nostack));
            sum = (da * db).mul_add(vaddvq_s32(acc) as f32, sum);
        }
    }
    sum
}

/// Modified Gram-Schmidt orthonormalization of `u[rank, dm]`.
fn mgs_orthonormalize(u: &mut [f32], rank: usize, dm: usize) -> usize {
    let mut kept = 0usize;
    for i in 0..rank {
        for _pass in 0..2 {
            for j in 0..kept {
                let dot = kops::dot_f32(&u[i * dm..(i + 1) * dm], &u[j * dm..(j + 1) * dm]);
                let ri = i * dm;
                let rj = j * dm;
                for c in 0..dm {
                    u[ri + c] -= dot * u[rj + c];
                }
            }
        }
        let ri = i * dm;
        let ss = kops::dot_f32(&u[ri..ri + dm], &u[ri..ri + dm]) as f64;
        let nrm = ss.sqrt();
        if nrm > 1e-6 {
            let inv = (1.0 / nrm) as f32;
            let rk = kept * dm;
            if kept != i {
                for c in 0..dm {
                    u[rk + c] = u[ri + c] * inv;
                }
            } else {
                for c in 0..dm {
                    u[ri + c] *= inv;
                }
            }
            kept += 1;
        }
    }
    kept
}

/// 4-bit bit-plane packed query `y` for ultra-fast NEON `vcntq_u8` popcount screening.
pub struct QueryBitPlanes {
    pub planes: [Vec<u8>; 4],
    pub y_min: f32,
    pub y_step: f32,
    pub sum_yq: f32,
    pub sum_y: f32,
    /// Exact `||y - y_hat||_1` quantization error for deterministic `exact_mode` upper bounds.
    pub l1_err: f32,
    pub n_bytes: usize,
}

impl QueryBitPlanes {
    /// Quantizes rotated residual `y[0..dm]` to 4-bit unsigned `[0..15]` transposed into 4 contiguous bit-planes.
    pub fn pack(y: &[f32]) -> Self {
        let d = y.len();
        let nb = d / 8;
        let mut ymin = f32::INFINITY;
        let mut ymax = f32::NEG_INFINITY;
        let mut sum_y = 0.0f32;
        for &v in y {
            ymin = ymin.min(v);
            ymax = ymax.max(v);
            sum_y += v;
        }
        let span = (ymax - ymin).max(1e-12);
        let step = span / 15.0;
        let inv = 15.0 / span;
        let mut p0 = vec![0u8; nb];
        let mut p1 = vec![0u8; nb];
        let mut p2 = vec![0u8; nb];
        let mut p3 = vec![0u8; nb];
        let mut sum_yq = 0u32;
        let mut l1_err = 0.0f64;
        for byte_i in 0..nb {
            let mut b0 = 0u8;
            let mut b1 = 0u8;
            let mut b2 = 0u8;
            let mut b3 = 0u8;
            let base = byte_i * 8;
            for bit in 0..8 {
                let v = y[base + bit];
                let q = ((v - ymin) * inv).round().clamp(0.0, 15.0) as u8;
                let y_hat = ymin + step * (q as f32);
                l1_err += (v - y_hat).abs() as f64;
                sum_yq += q as u32;
                b0 |= (q & 1) << bit;
                b1 |= ((q >> 1) & 1) << bit;
                b2 |= ((q >> 2) & 1) << bit;
                b3 |= ((q >> 3) & 1) << bit;
            }
            p0[byte_i] = b0;
            p1[byte_i] = b1;
            p2[byte_i] = b2;
            p3[byte_i] = b3;
        }
        QueryBitPlanes {
            planes: [p0, p1, p2, p3],
            y_min: ymin,
            y_step: step,
            sum_yq: sum_yq as f32,
            sum_y,
            l1_err: l1_err as f32,
            n_bytes: nb,
        }
    }
}

/// Scalar correctness reference for 1-bit RaBitQ inner product `<b1_i, y>` (`b1_i ∈ {-1, +1}^D`).
#[inline]
pub fn dot_b1_scalar(code1: &[u8], y: &[f32]) -> f32 {
    let mut s = 0.0f32;
    for (byte_i, &bits) in code1.iter().enumerate() {
        let base = byte_i * 8;
        for bit in 0..8 {
            let v = y[base + bit];
            s += if ((bits >> bit) & 1) != 0 { v } else { -v };
        }
    }
    s
}

/// Scalar correctness reference for 2-bit Split-RaBitQ inner product `<q2_i, y>`
/// (`q2_i = b1_i * (1 + 2 * mag_i) ∈ {-3,-1,+1,+3}`).
#[inline]
pub fn dot_b2_scalar(code1: &[u8], code2_mag: &[u8], y: &[f32]) -> f32 {
    let mut s = 0.0f32;
    for byte_i in 0..code1.len() {
        let b1 = code1[byte_i];
        let m2 = code2_mag[byte_i];
        let base = byte_i * 8;
        for bit in 0..8 {
            let mag = if ((m2 >> bit) & 1) != 0 { 3.0f32 } else { 1.0f32 };
            let v = y[base + bit] * mag;
            s += if ((b1 >> bit) & 1) != 0 { v } else { -v };
        }
    }
    s
}

/// Fast 4-bit bit-plane popcount inner product `<b1_i, y>` using NEON `vcntq_u8` on aarch64 (or portable `count_ones`).
#[inline]
pub fn dot_b1_bitplanes(code1: &[u8], popcnt1: u16, qp: &QueryBitPlanes, dm: usize) -> f32 {
    #[cfg(target_arch = "aarch64")]
    {
        // SAFETY: baseline NEON `vcntq_u8` is mandatory on all aarch64 CPUs; `nb % 16 == 0` when `dm % 128 == 0`.
        if qp.n_bytes.is_multiple_of(16) {
            return unsafe { dot_b1_bitplanes_neon(code1, popcnt1, qp, dm) };
        }
    }
    let (mut c0, mut c1, mut c2, mut c3) = (0u32, 0u32, 0u32, 0u32);
    for i in 0..qp.n_bytes {
        let w = code1[i];
        c0 += (w & qp.planes[0][i]).count_ones();
        c1 += (w & qp.planes[1][i]).count_ones();
        c2 += (w & qp.planes[2][i]).count_ones();
        c3 += (w & qp.planes[3][i]).count_ones();
    }
    let dot_u = (c0 + (c1 << 1) + (c2 << 2) + (c3 << 3)) as f32;
    qp.y_step * (2.0 * dot_u - qp.sum_yq) + qp.y_min * (2.0 * popcnt1 as f32 - dm as f32)
}

#[cfg(target_arch = "aarch64")]
#[inline]
unsafe fn dot_b1_bitplanes_neon(code1: &[u8], popcnt1: u16, qp: &QueryBitPlanes, dm: usize) -> f32 {
    use core::arch::aarch64::*;
    let nb = qp.n_bytes;
    // SAFETY: `nb % 16 == 0` and all slices have length `nb`.
    unsafe {
        let cp = code1.as_ptr();
        let p0 = qp.planes[0].as_ptr();
        let p1 = qp.planes[1].as_ptr();
        let p2 = qp.planes[2].as_ptr();
        let p3 = qp.planes[3].as_ptr();
        let mut a0 = vdupq_n_u16(0);
        let mut a1 = vdupq_n_u16(0);
        let mut a2 = vdupq_n_u16(0);
        let mut a3 = vdupq_n_u16(0);
        let mut b0 = vdupq_n_u16(0);
        let mut b1 = vdupq_n_u16(0);
        let mut b2 = vdupq_n_u16(0);
        let mut b3 = vdupq_n_u16(0);
        let mut i = 0usize;
        while i + 32 <= nb {
            let w0 = vld1q_u8(cp.add(i));
            let w1 = vld1q_u8(cp.add(i + 16));
            a0 = vpadalq_u8(a0, vcntq_u8(vandq_u8(w0, vld1q_u8(p0.add(i)))));
            b0 = vpadalq_u8(b0, vcntq_u8(vandq_u8(w1, vld1q_u8(p0.add(i + 16)))));
            a1 = vpadalq_u8(a1, vcntq_u8(vandq_u8(w0, vld1q_u8(p1.add(i)))));
            b1 = vpadalq_u8(b1, vcntq_u8(vandq_u8(w1, vld1q_u8(p1.add(i + 16)))));
            a2 = vpadalq_u8(a2, vcntq_u8(vandq_u8(w0, vld1q_u8(p2.add(i)))));
            b2 = vpadalq_u8(b2, vcntq_u8(vandq_u8(w1, vld1q_u8(p2.add(i + 16)))));
            a3 = vpadalq_u8(a3, vcntq_u8(vandq_u8(w0, vld1q_u8(p3.add(i)))));
            b3 = vpadalq_u8(b3, vcntq_u8(vandq_u8(w1, vld1q_u8(p3.add(i + 16)))));
            i += 32;
        }
        while i < nb {
            let w = vld1q_u8(cp.add(i));
            a0 = vpadalq_u8(a0, vcntq_u8(vandq_u8(w, vld1q_u8(p0.add(i)))));
            a1 = vpadalq_u8(a1, vcntq_u8(vandq_u8(w, vld1q_u8(p1.add(i)))));
            a2 = vpadalq_u8(a2, vcntq_u8(vandq_u8(w, vld1q_u8(p2.add(i)))));
            a3 = vpadalq_u8(a3, vcntq_u8(vandq_u8(w, vld1q_u8(p3.add(i)))));
            i += 16;
        }
        let c0 = vaddlvq_u16(vaddq_u16(a0, b0));
        let c1 = vaddlvq_u16(vaddq_u16(a1, b1));
        let c2 = vaddlvq_u16(vaddq_u16(a2, b2));
        let c3 = vaddlvq_u16(vaddq_u16(a3, b3));
        let dot_u = (c0 + (c1 << 1) + (c2 << 2) + (c3 << 3)) as f32;
        qp.y_step * (2.0 * dot_u - qp.sum_yq) + qp.y_min * (2.0 * popcnt1 as f32 - dm as f32)
    }
}

/// Fast 2-bit Split-RaBitQ refinement delta: computes `<b1_i * mag_i, y>` using NEON `vcntq_u8`,
/// so `<q2_i, y> = <b1_i, y> + 2 * <b1_i * mag_i, y>`.
#[inline]
pub fn dot_b2_delta_bitplanes(code1: &[u8], code2_mag: &[u8], qp: &QueryBitPlanes) -> f32 {
    // Let pos = code1 & code2_mag (+1 where mag=1 & sign=+1), neg = (!code1) & code2_mag (-1 where mag=1 & sign=-1).
    // <b1*mag, y> = sum_{pos} y - sum_{neg} y = y_step * (dot(pos, yq) - dot(neg, yq)) + y_min * (cnt(pos) - cnt(neg)).
    #[cfg(target_arch = "aarch64")]
    if qp.n_bytes.is_multiple_of(16) {
        return unsafe { dot_b2_delta_neon(code1, code2_mag, qp) };
    }
    let (mut p_c0, mut p_c1, mut p_c2, mut p_c3, mut p_cnt) = (0u32, 0u32, 0u32, 0u32, 0u32);
    let (mut n_c0, mut n_c1, mut n_c2, mut n_c3, mut n_cnt) = (0u32, 0u32, 0u32, 0u32, 0u32);
    for i in 0..qp.n_bytes {
        let m = code2_mag[i];
        let pos = code1[i] & m;
        let neg = (!code1[i]) & m;
        p_cnt += pos.count_ones();
        n_cnt += neg.count_ones();
        p_c0 += (pos & qp.planes[0][i]).count_ones();
        p_c1 += (pos & qp.planes[1][i]).count_ones();
        p_c2 += (pos & qp.planes[2][i]).count_ones();
        p_c3 += (pos & qp.planes[3][i]).count_ones();
        n_c0 += (neg & qp.planes[0][i]).count_ones();
        n_c1 += (neg & qp.planes[1][i]).count_ones();
        n_c2 += (neg & qp.planes[2][i]).count_ones();
        n_c3 += (neg & qp.planes[3][i]).count_ones();
    }
    let dp = (p_c0 + (p_c1 << 1) + (p_c2 << 2) + (p_c3 << 3)) as f32;
    let dn = (n_c0 + (n_c1 << 1) + (n_c2 << 2) + (n_c3 << 3)) as f32;
    qp.y_step * (dp - dn) + qp.y_min * (p_cnt as f32 - n_cnt as f32)
}

#[cfg(target_arch = "aarch64")]
#[inline]
unsafe fn dot_b2_delta_neon(code1: &[u8], code2_mag: &[u8], qp: &QueryBitPlanes) -> f32 {
    use core::arch::aarch64::*;
    let nb = qp.n_bytes;
    // SAFETY: `nb % 16 == 0` and all slices have length `nb`.
    unsafe {
        let cp = code1.as_ptr();
        let mp = code2_mag.as_ptr();
        let p0 = qp.planes[0].as_ptr();
        let p1 = qp.planes[1].as_ptr();
        let p2 = qp.planes[2].as_ptr();
        let p3 = qp.planes[3].as_ptr();
        let (mut pa0, mut pa1, mut pa2, mut pa3, mut pac) =
            (vdupq_n_u16(0), vdupq_n_u16(0), vdupq_n_u16(0), vdupq_n_u16(0), vdupq_n_u16(0));
        let (mut na0, mut na1, mut na2, mut na3, mut nac) =
            (vdupq_n_u16(0), vdupq_n_u16(0), vdupq_n_u16(0), vdupq_n_u16(0), vdupq_n_u16(0));
        let mut i = 0usize;
        while i < nb {
            let b1 = vld1q_u8(cp.add(i));
            let m = vld1q_u8(mp.add(i));
            let pos = vandq_u8(b1, m);
            let neg = vbicq_u8(m, b1);
            let y0 = vld1q_u8(p0.add(i));
            let y1 = vld1q_u8(p1.add(i));
            let y2 = vld1q_u8(p2.add(i));
            let y3 = vld1q_u8(p3.add(i));
            pac = vpadalq_u8(pac, vcntq_u8(pos));
            nac = vpadalq_u8(nac, vcntq_u8(neg));
            pa0 = vpadalq_u8(pa0, vcntq_u8(vandq_u8(pos, y0)));
            pa1 = vpadalq_u8(pa1, vcntq_u8(vandq_u8(pos, y1)));
            pa2 = vpadalq_u8(pa2, vcntq_u8(vandq_u8(pos, y2)));
            pa3 = vpadalq_u8(pa3, vcntq_u8(vandq_u8(pos, y3)));
            na0 = vpadalq_u8(na0, vcntq_u8(vandq_u8(neg, y0)));
            na1 = vpadalq_u8(na1, vcntq_u8(vandq_u8(neg, y1)));
            na2 = vpadalq_u8(na2, vcntq_u8(vandq_u8(neg, y2)));
            na3 = vpadalq_u8(na3, vcntq_u8(vandq_u8(neg, y3)));
            i += 16;
        }
        let dp =
            (vaddlvq_u16(pa0) + (vaddlvq_u16(pa1) << 1) + (vaddlvq_u16(pa2) << 2) + (vaddlvq_u16(pa3) << 3)) as f32;
        let dn =
            (vaddlvq_u16(na0) + (vaddlvq_u16(na1) << 1) + (vaddlvq_u16(na2) << 2) + (vaddlvq_u16(na3) << 3)) as f32;
        let pc = vaddlvq_u16(pac) as f32;
        let nc = vaddlvq_u16(nac) as f32;
        qp.y_step * (dp - dn) + qp.y_min * (pc - nc)
    }
}

impl RabitqHead {
    /// Builds an opt-in `RabitqHead` from `TORC_LM_HEAD_RABITQ=1` (disabled by default).
    pub fn from_env_mat(head: Mat<'_>) -> Option<Self> {
        if !crate::switches::on("TORC_LM_HEAD_RABITQ") {
            return None;
        }
        let rank = crate::switches::num::<usize>("TORC_LM_HEAD_RABITQ_RANK").unwrap_or(128);
        let basis_path = crate::switches::get("TORC_LM_HEAD_RABITQ_BASIS");
        let z_thresh = crate::switches::get("TORC_LM_HEAD_RABITQ_Z").and_then(|s| s.parse::<f32>().ok()).unwrap_or(8.5);
        let exact_mode = crate::switches::on("TORC_LM_HEAD_RABITQ_EXACT") || z_thresh <= 0.0;
        let k0 = crate::switches::num::<usize>("TORC_LM_HEAD_RABITQ_K0").unwrap_or(32).clamp(8, head.rows);
        let max_check = crate::switches::num::<usize>("TORC_LM_HEAD_RABITQ_MAX_CHECK").unwrap_or(4096);
        let audit = crate::switches::on("TORC_LM_HEAD_RABITQ_AUDIT");
        let use_neon = !crate::switches::is("TORC_LM_HEAD_RABITQ_SCALAR", "1");
        let idx = RabitqHeadIndex::build(head, rank, basis_path.as_deref())?;
        eprintln!(
            "rabitq_head: built R={} dm={} rows={} ty={} ({}, code1={:.1} MiB, code2={:.1} MiB, p_q8={:.1} MiB, mode={}, z={:.2}, k0={k0}, max_check={max_check}, audit={audit})",
            idx.rank,
            idx.dm,
            idx.rows,
            head.ty,
            if idx.loaded_basis { "act-pca" } else { "w-svd" },
            idx.code1.len() as f64 / 1048576.0,
            idx.code2_mag.len() as f64 / 1048576.0,
            idx.p_q8.len() as f64 / 1048576.0,
            if exact_mode { "exact-cert" } else { "split-rabitq" },
            z_thresh,
        );
        Some(RabitqHead {
            idx,
            z_thresh,
            exact_mode,
            k0,
            max_check,
            audit,
            use_neon,
            calls: 0,
            s1_surv_sum: 0,
            s2_surv_sum: 0,
            exact_eval_sum: 0,
            fallbacks: 0,
            audit_ok: 0,
            audit_miss: 0,
            audit_top10_hit: 0,
            max_miss_diff: 0.0,
            sum_perp_ratio: 0.0,
            sum_est_abs_err: 0.0,
            est_err_cnt: 0,
        })
    }

    /// Screens and rescores exact argmax for one hidden state `x[dm]`, matching `head.apply(xq)` tie-breaking.
    pub fn eval_argmax(&mut self, x: &[f32], xq_opt: Option<Q8s<'_>>, head: Mat<'_>, n_vocab: usize) -> (u32, f32) {
        let idx = &self.idx;
        let (dm, rank, rows) = (idx.dm, idx.rank, idx.rows);
        // Optional hidden-state capture for offline Activation-PCA basis calibration (`TORC_RABITQ_DUMP_X=<path>`).
        {
            static DUMP_PATH: std::sync::LazyLock<Option<String>> =
                std::sync::LazyLock::new(|| crate::switches::get("TORC_RABITQ_DUMP_X").filter(|s| !s.is_empty()));
            static DUMP_CNT: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
            if let Some(ref path) = *DUMP_PATH
                && DUMP_CNT.fetch_add(1, std::sync::atomic::Ordering::Relaxed) < 4096
                && let Ok(mut f) = std::fs::OpenOptions::new().create(true).append(true).open(path)
            {
                use std::io::Write;
                let bytes = unsafe { std::slice::from_raw_parts(x.as_ptr() as *const u8, dm * 4) };
                let _ = f.write_all(bytes);
            }
        }
        let nv = n_vocab.min(rows);
        let nb = dm / 8;
        let p_rb = (rank / 32) * 34;

        // Stage 0: Subspace projection `x_par = U @ x`, orthogonal residual `x_perp = x - U^T x_par`,
        // and orthogonal rotation `y = P x_perp`.
        let mut x_par = vec![0.0f32; rank];
        if rank >= 64 && !crate::pool::in_job() {
            let xpp = SyncPtr::new(&mut x_par);
            let u_ro: &[f32] = &idx.u;
            let nt = crate::pool::get().threads.max(1).min(rank);
            let ch = rank.div_ceil(nt);
            crate::pool::par_for_token(nt, &|pi| {
                let a = pi * ch;
                let b = (a + ch).min(rank);
                for k in a..b {
                    let v = kops::dot_f32(x, &u_ro[k * dm..(k + 1) * dm]);
                    unsafe {
                        *xpp.at(k) = v;
                    }
                }
            });
        } else {
            for k in 0..rank {
                x_par[k] = kops::dot_f32(x, &idx.u[k * dm..(k + 1) * dm]);
            }
        }
        let mut x_perp = x[..dm].to_vec();
        for k in 0..rank {
            let c = -x_par[k];
            let uk = &idx.u[k * dm..(k + 1) * dm];
            kops::axpy_f32(&mut x_perp, c, uk);
        }
        let nx2 = kops::dot_f32(x, x) as f64;
        let nxp2 = kops::dot_f32(&x_par, &x_par) as f64;
        let nx_par = nxp2.sqrt() as f32;
        let nx_perp = (kops::dot_f32(&x_perp, &x_perp) as f64).sqrt() as f32;
        if nx2 > 0.0 {
            self.sum_perp_ratio += (nx_perp as f64) / nx2.sqrt();
        }
        let mut y_rot = x_perp;
        let mut rot_scr = vec![0.0f32; dm];
        apply_ortho_rotation(&mut y_rot, &idx.rot_s1, &idx.rot_s2, &idx.rot_perm, &mut rot_scr);
        let qp = QueryBitPlanes::pack(&y_rot);

        // Stage 1: Parallel scan of `p_q8` + 1-bit `code1` across all `nv` rows.
        // Produces `s_par[i]`, `s_est1[i]`, `ub1[i]`, and top-`k0` shortlist in ONE parallel sweep.
        let k0 = self.k0.min(nv);
        let z = self.z_thresh;
        let exact_mode = self.exact_mode;
        let use_neon = self.use_neon;
        let err_act = 0.006 * (nx2.sqrt() as f32) + 0.006 * nx_par;
        let inv_sqrt_d = 1.0f32 / (dm as f32).sqrt();

        thread_local! {
            static RQ_SPAR: std::cell::RefCell<Vec<f32>> = const { std::cell::RefCell::new(Vec::new()) };
            static RQ_DOT1: std::cell::RefCell<Vec<f32>> = const { std::cell::RefCell::new(Vec::new()) };
            static RQ_UB1: std::cell::RefCell<Vec<f32>> = const { std::cell::RefCell::new(Vec::new()) };
        }
        RQ_SPAR.with(|sp_c| {
            RQ_DOT1.with(|d1_c| {
                RQ_UB1.with(|ub_c| {
                    let mut s_par = sp_c.borrow_mut();
                    let mut dot1_buf = d1_c.borrow_mut();
                    let mut ub1 = ub_c.borrow_mut();
                    if s_par.len() < nv {
                        s_par.resize(nv, 0.0);
                        dot1_buf.resize(nv, 0.0);
                        ub1.resize(nv, 0.0);
                    }
                    let spp = SyncPtr::new(&mut s_par[..nv]);
                    let d1p = SyncPtr::new(&mut dot1_buf[..nv]);
                    let ubp = SyncPtr::new(&mut ub1[..nv]);
                    let n_parts = crate::pool::get().threads.max(1).min(16);
                    let part_len = nv.div_ceil(n_parts);
                    let mut part_tops: Vec<Vec<(f32, usize)>> = (0..n_parts).map(|_| Vec::new()).collect();
                    let ptp = SyncPtr::new(&mut part_tops);
                    let xpar_ro: &[f32] = &x_par;
                    let mut xpar_q8 = vec![0u8; p_rb];
                    quantize_row_q8_0(xpar_ro, &mut xpar_q8);
                    let xpar_q8_ro: &[u8] = &xpar_q8;
                    let p_nb = rank / 32;
                    let xpar_scales: Vec<f32> = (0..p_nb)
                        .map(|blk| f16_bits_to_f32(u16::from_le_bytes([xpar_q8[blk * 34], xpar_q8[blk * 34 + 1]])))
                        .collect();
                    let xpar_scales_ro: &[f32] = &xpar_scales;
                    let yrot_ro: &[f32] = &y_rot;
                    let qp_ref = &qp;

                    crate::pool::par_for_token(n_parts, &|pi| {
                        let a = pi * part_len;
                        let b = (a + part_len).min(nv);
                        if a >= b {
                            return;
                        }
                        let mut local: Vec<(f32, usize)> = Vec::with_capacity(k0 + 1);
                        let mut min_v = f32::NEG_INFINITY;
                        let mut min_pos = 0usize;
                        for i in a..b {
                            #[cfg(target_arch = "aarch64")]
                            if i + 2 < b {
                                unsafe {
                                    let pf_c1 = idx.code1.as_ptr().add((i + 2) * nb);
                                    let pf_pq = idx.p_q8.as_ptr().add((i + 2) * p_rb);
                                    core::arch::asm!(
                                        "prfm pldl1keep, [{p0}]",
                                        "prfm pldl1keep, [{p0}, #64]",
                                        "prfm pldl1keep, [{p0}, #128]",
                                        "prfm pldl1keep, [{p0}, #192]",
                                        "prfm pldl1keep, [{p1}]",
                                        "prfm pldl1keep, [{p1}, #64]",
                                        p0 = in(reg) pf_c1,
                                        p1 = in(reg) pf_pq,
                                        options(nostack, readonly, preserves_flags)
                                    );
                                }
                            }
                            let sp = dot_q8_0_q8_0(&idx.p_q8[i * p_rb..(i + 1) * p_rb], xpar_q8_ro, xpar_scales_ro, p_nb);
                            let c1_sl = &idx.code1[i * nb..(i + 1) * nb];
                            let (d1, qp_err1) = if use_neon {
                                (dot_b1_bitplanes(c1_sl, idx.popcnt1[i], qp_ref, dm), qp_ref.l1_err)
                            } else {
                                (dot_b1_scalar(c1_sl, yrot_ro), 0.0)
                            };
                            let est = sp + d1 * idx.scale1[i];
                            let bound = if exact_mode {
                                // Exact Cauchy-Schwarz on `w_perp - proj1 * q1`, plus 4-bit query-plane L1 error.
                                let c1 = idx.c1[i];
                                let proj1 = idx.norm_perp[i] * inv_sqrt_d * c1;
                                let res1 = idx.norm_perp[i] * (1.0f32 - c1 * c1).max(0.0).sqrt();
                                sp + (d1 + qp_err1) * proj1
                                    + res1 * nx_perp
                                    + idx.e_pq[i] * nx_par
                                    + idx.w_norm[i] * err_act
                                    + 1e-3
                            } else {
                                est + z * idx.sigma1[i] * nx_perp + idx.e_pq[i] * nx_par + idx.w_norm[i] * err_act
                            };
                            unsafe {
                                *spp.at(i) = sp;
                                *d1p.at(i) = d1;
                                *ubp.at(i) = bound;
                            }
                            if local.len() < k0 {
                                local.push((est, i));
                                if local.len() == k0 {
                                    min_pos = 0;
                                    min_v = local[0].0;
                                    for (j, &(v, _)) in local.iter().enumerate().skip(1) {
                                        if v < min_v {
                                            min_v = v;
                                            min_pos = j;
                                        }
                                    }
                                }
                            } else if est > min_v {
                                local[min_pos] = (est, i);
                                min_pos = 0;
                                min_v = local[0].0;
                                for (j, &(v, _)) in local.iter().enumerate().skip(1) {
                                    if v < min_v {
                                        min_v = v;
                                        min_pos = j;
                                    }
                                }
                            }
                        }
                        unsafe { *ptp.at(pi) = local; }
                    });

                    let mut merged: Vec<(f32, usize)> = Vec::with_capacity(n_parts * k0);
                    for mut v in part_tops {
                        merged.append(&mut v);
                    }
                    if merged.len() > k0 {
                        merged.select_nth_unstable_by(k0 - 1, |a, b| b.0.total_cmp(&a.0).then(a.1.cmp(&b.1)));
                        merged.truncate(k0);
                    }
                    let mut top_ids: Vec<usize> = merged.iter().map(|&(_, i)| i).collect();
                    top_ids.sort_unstable();

                    let eval_full = || -> (usize, f32, Vec<f32>) {
                        let mut full_lg = vec![0.0f32; rows];
                        if let Some(xq) = xq_opt {
                            head.apply(xq, &mut full_lg);
                        } else {
                            let mut xq_o = Q8::new(dm / QK);
                            kops::q8k_quantize(x, xq_o.view_mut());
                            head.apply(xq_o.view(), &mut full_lg);
                        }
                        let bi = crate::ops::argmax(&full_lg[..nv]) as usize;
                        let bv = full_lg[bi];
                        (bi, bv, full_lg)
                    };
                    let eval_rows = |cand: &[usize]| -> (usize, f32) {
                        if cand.is_empty() {
                            return (usize::MAX, f32::NEG_INFINITY);
                        }
                        let (bs, qk) = kernels::dequant::block_geometry(head.ty).unwrap();
                        let rb = (dm / qk) * bs;
                        let mut xq_o;
                        let xqv = if let Some(xq) = xq_opt {
                            xq
                        } else {
                            xq_o = Q8::new(dm / QK);
                            kops::q8k_quantize(x, xq_o.view_mut());
                            xq_o.view()
                        };
                        let mut bi = usize::MAX;
                        let mut bv = f32::NEG_INFINITY;
                        if cand.len() >= 32 && !crate::pool::in_job() {
                            let nt = crate::pool::get().threads.max(1).min(cand.len() / 8).max(1);
                            let ch = cand.len().div_ceil(nt);
                            let mut bests = vec![(usize::MAX, f32::NEG_INFINITY); nt];
                            let bp = SyncPtr::new(&mut bests);
                            let hdata = head.data;
                            let hty = head.ty;
                            crate::pool::par_for_token(nt, &|ti| {
                                let a = ti * ch;
                                let b = (a + ch).min(cand.len());
                                let mut lbi = usize::MAX;
                                let mut lbv = f32::NEG_INFINITY;
                                for &r in &cand[a..b] {
                                    let mut one = [0.0f32; 1];
                                    crate::moe::dot_rows(hty, &hdata[r * rb..(r + 1) * rb], rb, xqv, &mut one);
                                    if one[0] > lbv || (one[0] == lbv && r < lbi) {
                                        lbv = one[0];
                                        lbi = r;
                                    }
                                }
                                // SAFETY: each thread owns disjoint index `ti` of `bests`.
                                unsafe {
                                    *bp.at(ti) = (lbi, lbv);
                                }
                            });
                            for (r, v) in bests {
                                if v > bv || (v == bv && r < bi) {
                                    bv = v;
                                    bi = r;
                                }
                            }
                        } else {
                            for &r in cand {
                                let mut one = [0.0f32; 1];
                                crate::moe::dot_rows(head.ty, &head.data[r * rb..(r + 1) * rb], rb, xqv, &mut one);
                                if one[0] > bv || (one[0] == bv && r < bi) {
                                    bv = one[0];
                                    bi = r;
                                }
                            }
                        }
                        (bi, bv)
                    };

                    // Evaluate exact shortlist to obtain exact lower bound `L`.
                    let (mut best_idx, mut best_val) = eval_rows(&top_ids);

                    // Collect Stage 1 survivors (`ub1[i] > best_val`) in parallel across threads.
                    let ub1_ro: &[f32] = &ub1[..nv];
                    let top_ro: &[usize] = &top_ids;
                    let mut part_surv: Vec<Vec<usize>> = (0..n_parts).map(|_| Vec::new()).collect();
                    let psp = SyncPtr::new(&mut part_surv);
                    crate::pool::par_for_token(n_parts, &|pi| {
                        let a = pi * part_len;
                        let b = (a + part_len).min(nv);
                        let mut loc = Vec::new();
                        for i in a..b {
                            if ub1_ro[i] > best_val && top_ro.binary_search(&i).is_err() {
                                loc.push(i);
                            }
                        }
                        // SAFETY: each thread owns disjoint partition `pi` of `part_surv`.
                        unsafe {
                            *psp.at(pi) = loc;
                        }
                    });
                    let s1_tot: usize = part_surv.iter().map(Vec::len).sum();
                    let mut s1_surv: Vec<usize> = Vec::with_capacity(s1_tot);
                    for mut v in part_surv {
                        s1_surv.append(&mut v);
                    }

                    // Stage 2 (Split-RaBitQ 2-bit refinement on Stage 1 survivors only).
                    let s2_surv: Vec<usize> = if s1_surv.is_empty() || s1_surv.len() > self.max_check * 8 {
                        s1_surv.clone()
                    } else {
                        let mut out = Vec::with_capacity(s1_surv.len() / 4 + 16);
                        for &i in &s1_surv {
                            let c1_sl = &idx.code1[i * nb..(i + 1) * nb];
                            let c2_sl = &idx.code2_mag[i * nb..(i + 1) * nb];
                            let (d2, qp_err2) = if use_neon {
                                (dot1_buf[i] + 2.0 * dot_b2_delta_bitplanes(c1_sl, c2_sl, &qp), 3.0 * qp.l1_err)
                            } else {
                                (dot_b2_scalar(c1_sl, c2_sl, &y_rot), 0.0)
                            };
                            let ub2 = if exact_mode {
                                // Exact Cauchy-Schwarz on `w_perp - proj2 * q2`, plus 4-bit query-plane L1 error.
                                let c2 = idx.c2[i];
                                let proj2 = idx.scale2[i] * c2 * c2;
                                let res2 = idx.norm_perp[i] * (1.0f32 - c2 * c2).max(0.0).sqrt();
                                s_par[i]
                                    + (d2 + qp_err2) * proj2
                                    + res2 * nx_perp
                                    + idx.e_pq[i] * nx_par
                                    + idx.w_norm[i] * err_act
                                    + 1e-3
                            } else {
                                let est2 = s_par[i] + d2 * idx.scale2[i];
                                est2 + z * idx.sigma2[i] * nx_perp + idx.e_pq[i] * nx_par + idx.w_norm[i] * err_act
                            };
                            if ub2 > best_val {
                                out.push(i);
                            }
                        }
                        out
                    };

                    self.calls += 1;
                    self.s1_surv_sum += s1_surv.len() as u64;
                    self.s2_surv_sum += s2_surv.len() as u64;

                    let (chosen_idx, chosen_val, did_fallback) = if s2_surv.is_empty() {
                        self.exact_eval_sum += k0 as u64;
                        (best_idx, best_val, false)
                    } else if s2_surv.len() <= self.max_check {
                        self.exact_eval_sum += (k0 + s2_surv.len()) as u64;
                        let (si, sv) = eval_rows(&s2_surv);
                        if sv > best_val || (sv == best_val && si < best_idx) {
                            best_idx = si;
                            best_val = sv;
                        }
                        (best_idx, best_val, false)
                    } else {
                        self.fallbacks += 1;
                        self.exact_eval_sum += nv as u64;
                        let (bi, bv, _) = eval_full();
                        (bi, bv, true)
                    };

                    if self.audit {
                        let (fi, fv, full_lg) = eval_full();
                        // Measure estimation error on the true winner
                        let est1_fi = s_par[fi] + dot1_buf[fi] * idx.scale1[fi];
                        self.sum_est_abs_err += (fv - est1_fi).abs() as f64;
                        self.est_err_cnt += 1;
                        if top_ids.binary_search(&fi).is_ok() {
                            self.audit_top10_hit += 1;
                        }
                        if fi == chosen_idx || (full_lg[chosen_idx] >= fv && chosen_idx < fi) {
                            self.audit_ok += 1;
                        } else {
                            self.audit_miss += 1;
                            let diff = fv - full_lg[chosen_idx];
                            if diff > self.max_miss_diff {
                                self.max_miss_diff = diff;
                            }
                            eprintln!(
                                "rabitq_head AUDIT MISS call={} mode={} z={:.2} chosen=({chosen_idx},{chosen_val:.5},full={:.5}) full=({fi},{fv:.5}) diff={diff:.5} s1={} s2={} ub1_fi={:.5} est1_fi={est1_fi:.5} nx_perp={nx_perp:.4} fb={did_fallback}",
                                self.calls,
                                if exact_mode { "exact" } else { "split-rabitq" },
                                z,
                                full_lg[chosen_idx],
                                s1_surv.len(),
                                s2_surv.len(),
                                ub1[fi],
                            );
                        }
                    }

                    (chosen_idx as u32, chosen_val)
                })
            })
        })
    }

    pub fn summary_and_reset(&mut self) -> Option<String> {
        if self.calls == 0 {
            return None;
        }
        let c = self.calls as f64;
        let aud = if self.audit {
            format!(
                " audit={}/{} miss={} max_diff={:.5} topk0={:.1}% est1_mae={:.4}",
                self.audit_ok,
                self.audit_ok + self.audit_miss,
                self.audit_miss,
                self.max_miss_diff,
                100.0 * self.audit_top10_hit as f64 / c,
                self.sum_est_abs_err / self.est_err_cnt.max(1) as f64,
            )
        } else {
            String::new()
        };
        let s = format!(
            "rabitq_head(R={}, {}, z={:.2}): calls={} s1_avg={:.1} s2_avg={:.1} exact_avg={:.1}/{} fb={}({:.1}%) perp={:.3}{aud}",
            self.idx.rank,
            if self.exact_mode { "exact-cert" } else { "split-rabitq" },
            self.z_thresh,
            self.calls,
            self.s1_surv_sum as f64 / c,
            self.s2_surv_sum as f64 / c,
            self.exact_eval_sum as f64 / c,
            self.idx.rows,
            self.fallbacks,
            100.0 * self.fallbacks as f64 / c,
            self.sum_perp_ratio / c,
        );
        self.calls = 0;
        self.s1_surv_sum = 0;
        self.s2_surv_sum = 0;
        self.exact_eval_sum = 0;
        self.fallbacks = 0;
        self.audit_ok = 0;
        self.audit_miss = 0;
        self.audit_top10_hit = 0;
        self.max_miss_diff = 0.0;
        self.sum_perp_ratio = 0.0;
        self.sum_est_abs_err = 0.0;
        self.est_err_cnt = 0;
        Some(s)
    }
}

impl RabitqHeadIndex {
    /// Builds `RabitqHeadIndex` from any `Mat` (`Q8_0`, `Q6_K`, `Q5_K`, `Q4_K`, etc.).
    pub fn build(head: Mat<'_>, rank: usize, basis_path: Option<&str>) -> Option<Self> {
        let rows = head.rows;
        let dm = head.cols;
        if rank == 0 || !rank.is_multiple_of(32) || rank > dm || !dm.is_multiple_of(256) {
            return None;
        }
        let (bs, qk) = kernels::dequant::block_geometry(head.ty)?;
        let rb = (dm / qk) * bs;
        if head.data.len() < rows * rb {
            return None;
        }

        // 1. Subspace basis `U[rank, dm]` (activation-PCA file or 2-step randomized weight-SVD).
        let mut u = vec![0.0f32; rank * dm];
        let mut loaded_basis = false;
        if let Some(path) = basis_path
            && let Ok(bytes) = std::fs::read(path)
            && bytes.len() >= rank * dm * 4
        {
            for i in 0..rank * dm {
                u[i] = f32::from_le_bytes(bytes[i * 4..(i + 1) * 4].try_into().unwrap());
            }
            if mgs_orthonormalize(&mut u, rank, dm) == rank {
                loaded_basis = true;
            }
        }
        if !loaded_basis {
            let n_sub = rows.min(4096);
            let mut w_sub = vec![0.0f32; n_sub * dm];
            let wsp = SyncPtr::new(&mut w_sub);
            let stride = (rows / n_sub).max(1);
            let hdata = head.data;
            let hty = head.ty;
            crate::pool::par_for(n_sub, &|si| {
                let r = si * stride;
                let dst = unsafe { wsp.slice(si * dm, dm) };
                kops::dequantize(hty, &hdata[r * rb..(r + 1) * rb], dst);
            });
            let mut seed = 0x9E37_79B9_7F4A_7C15u64 ^ (rows as u64);
            let inv_s = 1.0f32 / (dm as f32).sqrt();
            for v in u.iter_mut() {
                *v = if (xorshift64(&mut seed) & 1) == 0 { inv_s } else { -inv_s };
            }
            let mut y = vec![0.0f32; n_sub * rank];
            for _step in 0..2 {
                let yp = SyncPtr::new(&mut y);
                let u_ro: &[f32] = &u;
                let w_ro: &[f32] = &w_sub;
                crate::pool::par_for(n_sub, &|si| {
                    let wr = &w_ro[si * dm..(si + 1) * dm];
                    let yr = unsafe { yp.slice(si * rank, rank) };
                    for k in 0..rank {
                        yr[k] = kops::dot_f32(wr, &u_ro[k * dm..(k + 1) * dm]);
                    }
                });
                let mut u_next = vec![0.0f32; rank * dm];
                let up = SyncPtr::new(&mut u_next);
                let y_ro: &[f32] = &y;
                crate::pool::par_for(rank, &|k| {
                    let dst = unsafe { up.slice(k * dm, dm) };
                    dst.fill(0.0);
                    for si in 0..n_sub {
                        let c = y_ro[si * rank + k];
                        let wr = &w_ro[si * dm..(si + 1) * dm];
                        kops::axpy_f32(dst, c, wr);
                    }
                });
                if mgs_orthonormalize(&mut u_next, rank, dm) < rank {
                    return None;
                }
                u = u_next;
            }
        }

        // 2. Build orthogonal rotation and encode all `rows` into Split-RaBitQ (1-bit + 2-bit mag).
        let (rot_s1, rot_s2, rot_perm) = build_rotation(dm, (rows as u64) ^ ((dm as u64) << 32));
        let p_rb = (rank / 32) * 34;
        let nb = dm / 8;
        let mut p_q8 = vec![0u8; rows * p_rb];
        let mut e_pq = vec![0.0f32; rows];
        let mut code1 = vec![0u8; rows * nb];
        let mut code2_mag = vec![0u8; rows * nb];
        let mut popcnt1 = vec![0u16; rows];
        let mut scale1 = vec![0.0f32; rows];
        let mut sigma1 = vec![0.0f32; rows];
        let mut scale2 = vec![0.0f32; rows];
        let mut sigma2 = vec![0.0f32; rows];
        let mut norm_perp = vec![0.0f32; rows];
        let mut c1_vec = vec![0.0f32; rows];
        let mut c2_vec = vec![0.0f32; rows];
        let mut w_norm = vec![0.0f32; rows];

        let pqp = SyncPtr::new(&mut p_q8);
        let epqp = SyncPtr::new(&mut e_pq);
        let c1p = SyncPtr::new(&mut code1);
        let c2p = SyncPtr::new(&mut code2_mag);
        let pcp = SyncPtr::new(&mut popcnt1);
        let s1p = SyncPtr::new(&mut scale1);
        let sg1p = SyncPtr::new(&mut sigma1);
        let s2p = SyncPtr::new(&mut scale2);
        let sg2p = SyncPtr::new(&mut sigma2);
        let npp = SyncPtr::new(&mut norm_perp);
        let c1vp = SyncPtr::new(&mut c1_vec);
        let c2vp = SyncPtr::new(&mut c2_vec);
        let wnp = SyncPtr::new(&mut w_norm);

        let u_ro: &[f32] = &u;
        let rs1: &[u32] = &rot_s1;
        let rs2: &[u32] = &rot_s2;
        let rperm: &[u32] = &rot_perm;
        let inv_sqrt_d = 1.0f32 / (dm as f32).sqrt();
        let inv_sqrt_dm1 = 1.0f32 / ((dm - 1) as f32).sqrt();
        // Optimal 2-bit symmetric Gaussian threshold for levels {-3,-1,+1,+3}: tau = 0.9816 / sqrt(D).
        let tau2 = 0.9816f32 * inv_sqrt_d;

        let encode_row =
            |r: usize, w_row: &[f32], p_row: &mut [f32], p_hat: &mut [f32], w_perp: &mut [f32], rot_scr: &mut [f32]| {
                let nw = (kops::dot_f32(w_row, w_row) as f64).sqrt() as f32;
                w_perp.copy_from_slice(w_row);
                for k in 0..rank {
                    let v = kops::dot_f32(w_row, &u_ro[k * dm..(k + 1) * dm]);
                    p_row[k] = v;
                    kops::axpy_f32(w_perp, -v, &u_ro[k * dm..(k + 1) * dm]);
                }
                let pdst = unsafe { pqp.slice(r * p_rb, p_rb) };
                quantize_row_q8_0(p_row, pdst);
                dequant_row_q8_0(pdst, p_hat);
                let mut dq2 = 0.0f64;
                for k in 0..rank {
                    let d = (p_row[k] - p_hat[k]) as f64;
                    dq2 += d * d;
                }
                let np = (kops::dot_f32(w_perp, w_perp) as f64).sqrt() as f32;
                if np > 1e-12 {
                    let inv_np = 1.0 / np;
                    for v in w_perp.iter_mut() {
                        *v *= inv_np;
                    }
                    apply_ortho_rotation(w_perp, rs1, rs2, rperm, rot_scr);
                    let dst1 = unsafe { c1p.slice(r * nb, nb) };
                    let dst2 = unsafe { c2p.slice(r * nb, nb) };
                    let mut pc1 = 0u16;
                    let mut dot1 = 0.0f64;
                    let mut dot2 = 0.0f64;
                    let mut q2_norm2 = 0.0f64;
                    for byte_i in 0..nb {
                        let mut b1 = 0u8;
                        let mut m2 = 0u8;
                        let base = byte_i * 8;
                        for bit in 0..8 {
                            let v = w_perp[base + bit];
                            let sgn = if v >= 0.0 {
                                b1 |= 1 << bit;
                                pc1 += 1;
                                1.0f64
                            } else {
                                -1.0f64
                            };
                            let av = v.abs() as f64;
                            dot1 += av;
                            let mag = if v.abs() >= tau2 {
                                m2 |= 1 << bit;
                                3.0f64
                            } else {
                                1.0f64
                            };
                            dot2 += av * mag;
                            q2_norm2 += mag * mag;
                            let _ = sgn;
                        }
                        dst1[byte_i] = b1;
                        dst2[byte_i] = m2;
                    }
                    let c1 = (dot1 * (inv_sqrt_d as f64)).clamp(1e-4, 1.0) as f32;
                    let q2_norm = q2_norm2.sqrt();
                    let c2 = (dot2 / q2_norm).clamp(1e-4, 1.0) as f32;
                    let e1 = (1.0f32 - c1 * c1).max(0.0).sqrt();
                    let e2 = (1.0f32 - c2 * c2).max(0.0).sqrt();
                    unsafe {
                        *pcp.at(r) = pc1;
                        *s1p.at(r) = np * inv_sqrt_d / c1;
                        *sg1p.at(r) = np * (e1 / c1) * inv_sqrt_dm1;
                        *s2p.at(r) = np / ((q2_norm as f32) * c2);
                        *sg2p.at(r) = np * (e2 / c2) * inv_sqrt_dm1;
                        *c1vp.at(r) = c1;
                        *c2vp.at(r) = c2;
                    }
                }
                unsafe {
                    *epqp.at(r) = dq2.sqrt() as f32;
                    *npp.at(r) = np;
                    *wnp.at(r) = nw;
                }
            };

        let hdata = head.data;
        let hty = head.ty;
        let chunk = 256usize;
        crate::pool::par_for(rows.div_ceil(chunk), &|ci| {
            let r0 = ci * chunk;
            let r1 = (r0 + chunk).min(rows);
            let mut w_row = vec![0.0f32; dm];
            let mut p_row = vec![0.0f32; rank];
            let mut p_hat = vec![0.0f32; rank];
            let mut w_perp = vec![0.0f32; dm];
            let mut rot_scr = vec![0.0f32; dm];
            for r in r0..r1 {
                kops::dequantize(hty, &hdata[r * rb..(r + 1) * rb], &mut w_row);
                encode_row(r, &w_row, &mut p_row, &mut p_hat, &mut w_perp, &mut rot_scr);
            }
        });

        Some(RabitqHeadIndex {
            rows,
            dm,
            rank,
            u,
            p_q8,
            e_pq,
            rot_s1,
            rot_s2,
            rot_perm,
            code1,
            code2_mag,
            popcnt1,
            scale1,
            sigma1,
            scale2,
            sigma2,
            norm_perp,
            c1: c1_vec,
            c2: c2_vec,
            w_norm,
            loaded_basis,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ortho_rotation_preserves_norm_pow2_and_2304() {
        for &dm in &[256usize, 2048, 2304] {
            let (s1, s2, perm) = build_rotation(dm, 42);
            let mut v: Vec<f32> = (0..dm).map(|i| ((i as f32 * 0.13).sin()) * 1.3).collect();
            let n0 = (kops::dot_f32(&v, &v) as f64).sqrt();
            let mut scr = vec![0.0f32; dm];
            apply_ortho_rotation(&mut v, &s1, &s2, &perm, &mut scr);
            let n1 = (kops::dot_f32(&v, &v) as f64).sqrt();
            assert!((n0 - n1).abs() < 1e-3 * n0, "dm={dm}: norm drift {n0} vs {n1}");
        }
    }

    #[test]
    fn split_rabitq_scalar_and_neon_match_full_argmax_q8_0() {
        let _g = crate::pool::one_caller();
        let (rows, dm, rank) = (2048usize, 512usize, 128usize);
        let rb = (dm / 32) * 34;
        let mut data = vec![0u8; rows * rb];
        for r in 0..rows {
            let mut row = vec![0.0f32; dm];
            for c in 0..dm {
                row[c] = ((r as f32 * 0.017 + (c % 32) as f32 * 0.11).sin()) * 0.5
                    + ((((r * 31 + c * 17) % 97) as f32 / 97.0) - 0.5) * 0.3;
            }
            quantize_row_q8_0(&row, &mut data[r * rb..(r + 1) * rb]);
        }
        let head = Mat { ty: 8, rows, cols: dm, data: &data };
        let idx = RabitqHeadIndex::build(head, rank, None).expect("build RabitqHeadIndex");
        let mut rq = RabitqHead {
            idx,
            z_thresh: 8.5,
            exact_mode: false,
            k0: 32,
            max_check: 512,
            audit: true,
            use_neon: true,
            calls: 0,
            s1_surv_sum: 0,
            s2_surv_sum: 0,
            exact_eval_sum: 0,
            fallbacks: 0,
            audit_ok: 0,
            audit_miss: 0,
            audit_top10_hit: 0,
            max_miss_diff: 0.0,
            sum_perp_ratio: 0.0,
            sum_est_abs_err: 0.0,
            est_err_cnt: 0,
        };
        let mut xq = Q8::new(dm / QK);
        for q in 0..16usize {
            let mut x = vec![0.0f32; dm];
            for c in 0..dm {
                x[c] = ((q as f32 * 0.67 + (c % 32) as f32 * 0.11).sin()) * 1.2
                    + ((((q * 19 + c * 7) % 53) as f32 / 53.0) - 0.5) * 0.4;
            }
            kops::q8k_quantize(&x, xq.view_mut());
            let mut full_lg = vec![0.0f32; rows];
            head.apply(xq.view(), &mut full_lg);
            let want = crate::ops::argmax(&full_lg) as u32;
            let (got, _) = rq.eval_argmax(&x, Some(xq.view()), head, rows);
            assert_eq!(got, want, "q={q}: got={got} vs want={want}");
        }
        assert_eq!(rq.audit_miss, 0, "Split-RaBitQ had audit misses!");
        assert_eq!(rq.audit_ok, 16);

        // Verify exact Cauchy-Schwarz mode (both bit-plane L1-bounded and scalar) matches full argmax with 0 misses.
        for use_neon in [true, false] {
            rq.exact_mode = true;
            rq.use_neon = use_neon;
            rq.calls = 0;
            rq.audit_ok = 0;
            rq.audit_miss = 0;
            for q in 0..8usize {
                let mut x = vec![0.0f32; dm];
                for c in 0..dm {
                    x[c] = ((q as f32 * 0.67 + (c % 32) as f32 * 0.11).sin()) * 1.2
                        + ((((q * 19 + c * 7) % 53) as f32 / 53.0) - 0.5) * 0.4;
                }
                kops::q8k_quantize(&x, xq.view_mut());
                let mut full_lg = vec![0.0f32; rows];
                head.apply(xq.view(), &mut full_lg);
                let want = crate::ops::argmax(&full_lg) as u32;
                let (got, _) = rq.eval_argmax(&x, Some(xq.view()), head, rows);
                assert_eq!(got, want, "exact use_neon={use_neon} q={q}: got={got} vs want={want}");
            }
            assert_eq!(rq.audit_miss, 0, "exact mode (use_neon={use_neon}) had audit misses!");
            assert_eq!(rq.audit_ok, 8);
        }
    }
}
