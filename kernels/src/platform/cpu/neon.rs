//! neon.rs - the ARM64 kernels: SDOT (FEAT_DotProd) and SMMLA (FEAT_I8MM).
//!
//! Every kernel fixes its accumulator lane layout and the order of its final sum, so its result has the same bits
//! whatever the row grouping or the number of vectors (parity tests).

use crate::{BlockQ8K, Groups32, Q4_0_BLOCK, f16_to_f32};
use core::arch::aarch64::*;
use core::arch::asm;

/// SDOT: acc.4s += a.16b . b.16b (vdotq_s32 is still unstable in core::arch).
///
/// # Safety
/// The CPU must have dotprod (the #[target_feature] below).
#[inline]
#[target_feature(enable = "dotprod")]
unsafe fn sdot(mut acc: int32x4_t, a: int8x16_t, b: int8x16_t) -> int32x4_t {
    // SAFETY: registers only, on the CPU features this function requires
    unsafe {
        asm!("sdot {acc:v}.4s, {a:v}.16b, {b:v}.16b", acc = inout(vreg) acc, a = in(vreg) a, b = in(vreg) b,
            options(pure, nomem, nostack));
    }
    acc
}

/// SDOT by element: acc.4s += a.16b . b.4b[I], i.e. each lane's 4 bytes of a against the 4 bytes in lane I of b.
///
/// # Safety
/// The CPU must have dotprod (the #[target_feature] below).
#[inline]
#[target_feature(enable = "dotprod")]
unsafe fn sdot_lane<const I: i32>(mut acc: int32x4_t, a: int8x16_t, b: int8x16_t) -> int32x4_t {
    // SAFETY: registers only, on the CPU features this function requires
    unsafe {
        asm!("sdot {acc:v}.4s, {a:v}.16b, {b:v}.4b[{i}]", acc = inout(vreg) acc, a = in(vreg) a, b = in(vreg) b,
            i = const I, options(pure, nomem, nostack));
    }
    acc
}

/// A 4 x 4 transpose of 32-bit lanes: out[j] holds lane j of r0..r3.
///
/// # Safety
/// None beyond its arguments: it works on registers only (unsafe for the intrinsics it calls).
#[inline]
unsafe fn tr4(r: [int8x16_t; 4]) -> [int8x16_t; 4] {
    // SAFETY: registers only, on the CPU features this function requires
    unsafe {
        let (a, b, c, d) = (
            vreinterpretq_u32_s8(r[0]),
            vreinterpretq_u32_s8(r[1]),
            vreinterpretq_u32_s8(r[2]),
            vreinterpretq_u32_s8(r[3]),
        );
        let t0 = vtrn1q_u32(a, b);
        let t1 = vtrn2q_u32(a, b);
        let t2 = vtrn1q_u32(c, d);
        let t3 = vtrn2q_u32(c, d);
        let o0 = vreinterpretq_u32_u64(vtrn1q_u64(vreinterpretq_u64_u32(t0), vreinterpretq_u64_u32(t2)));
        let o1 = vreinterpretq_u32_u64(vtrn1q_u64(vreinterpretq_u64_u32(t1), vreinterpretq_u64_u32(t3)));
        let o2 = vreinterpretq_u32_u64(vtrn2q_u64(vreinterpretq_u64_u32(t0), vreinterpretq_u64_u32(t2)));
        let o3 = vreinterpretq_u32_u64(vtrn2q_u64(vreinterpretq_u64_u32(t1), vreinterpretq_u64_u32(t3)));
        [vreinterpretq_s8_u32(o0), vreinterpretq_s8_u32(o1), vreinterpretq_s8_u32(o2), vreinterpretq_s8_u32(o3)]
    }
}

/// Rows of Q4_0 against many vectors, 4 rows a register with one row in each lane (the same scheme as the x86
/// q4_0_gemm8). Each 32-weight sub-block of the 4 rows is unpacked (nibbles 0..15) and transposed once; then, for every
/// vector, SDOT by element builds each row's sub-block sum in its own lane (the sum of nibble x a, less 8 x the sum of
/// a, exactly as q4_0_dot does). The float steps for each (row, sub-block) are q4_0_dot's: d_w * g.d, fused onto that
/// lane's accumulator block after block, with the eight summed as ((0+4) + (2+6)) + ((1+5) + (3+7)). The result has the
/// same bits as q4_0_dot. rows must be a multiple of 4; the outputs go to y[v * y_stride + r].
///
/// # Safety
/// FEAT_DotProd; w holds rows * row_bytes and x holds nv * nb blocks; y is valid for writes at v * y_stride + r, and
/// nothing else touches those elements during the call.
#[target_feature(enable = "dotprod")]
pub unsafe fn q4_0_gemm4(
    w: &[u8],
    row_bytes: usize,
    rows: usize,
    x: &[Groups32],
    nv: usize,
    y: *mut f32,
    y_stride: usize,
) {
    let nb = x.len() / nv;
    assert!(nv > 0 && x.len() == nv * nb && rows.is_multiple_of(4) && row_bytes >= nb * 8 * Q4_0_BLOCK);
    assert!(w.len() >= rows * row_bytes);
    // SAFETY: within this function's contract (its # Safety section above)
    unsafe {
        let m15 = vdupq_n_u8(15);
        let mut acc = vec![vdupq_n_f32(0.0); nv * 8];
        for r0 in (0..rows).step_by(4) {
            acc.fill(vdupq_n_f32(0.0));
            for b in 0..nb {
                for k in 0..8 {
                    let at = |i: usize| w.as_ptr().add((r0 + i) * row_bytes + (b * 8 + k) * Q4_0_BLOCK);
                    let d = |i: usize| f16_to_f32(u16::from_le_bytes([*at(i), *at(i).add(1)]));
                    let dv = [d(0), d(1), d(2), d(3)];
                    let dk = vld1q_f32(dv.as_ptr());
                    // row i: weights 0-15 (the low nibbles) and 16-31 (the high ones), as signed bytes 0..15
                    let lo = |i: usize| vreinterpretq_s8_u8(vandq_u8(vld1q_u8(at(i).add(2)), m15));
                    let hi = |i: usize| vreinterpretq_s8_u8(vshrq_n_u8::<4>(vld1q_u8(at(i).add(2))));
                    let tl = tr4([lo(0), lo(1), lo(2), lo(3)]);
                    let th = tr4([hi(0), hi(1), hi(2), hi(3)]);
                    for v in 0..nv {
                        let xb = &x[v * nb + b];
                        let a = xb.qs.as_ptr().add(32 * k);
                        let (a0, a1) = (vld1q_s8(a), vld1q_s8(a.add(16)));
                        let mut s = vdupq_n_s32(0);
                        s = sdot_lane::<0>(s, tl[0], a0);
                        s = sdot_lane::<1>(s, tl[1], a0);
                        s = sdot_lane::<2>(s, tl[2], a0);
                        s = sdot_lane::<3>(s, tl[3], a0);
                        s = sdot_lane::<0>(s, th[0], a1);
                        s = sdot_lane::<1>(s, th[1], a1);
                        s = sdot_lane::<2>(s, th[2], a1);
                        s = sdot_lane::<3>(s, th[3], a1);
                        // the nibbles less 8, as in q4_0_dot: the i16 pair sum, widened and multiplied by 8
                        let bias = (xb.sums[k] as i32) << 3;
                        s = vsubq_s32(s, vdupq_n_s32(bias));
                        let ac = acc.get_unchecked_mut(v * 8 + k);
                        *ac = vfmaq_f32(*ac, vmulq_f32(dk, vdupq_n_f32(xb.d[k])), vcvtq_f32_s32(s));
                    }
                }
            }
            for v in 0..nv {
                let a = &acc[v * 8..v * 8 + 8];
                let r = vaddq_f32(
                    vaddq_f32(vaddq_f32(a[0], a[4]), vaddq_f32(a[2], a[6])),
                    vaddq_f32(vaddq_f32(a[1], a[5]), vaddq_f32(a[3], a[7])),
                );
                let mut o = [0.0f32; 4];
                vst1q_f32(o.as_mut_ptr(), r);
                for (i, &val) in o.iter().enumerate() {
                    *y.add(v * y_stride + r0 + i) = val;
                }
            }
        }
    }
}

/// SMMLA (FEAT_I8MM): acc.4s += A . B^T, where A is the 2 x 8 bytes of a (its halves are rows 0 and 1) and B those of
/// b. The lanes are [a0.b0, a0.b1, a1.b0, a1.b1]: 32 products an instruction, against SDOT's 16.
///
/// # Safety
/// The CPU must have i8mm (the #[target_feature] below).
#[inline]
#[target_feature(enable = "i8mm")]
pub(crate) unsafe fn smmla(mut acc: int32x4_t, a: int8x16_t, b: int8x16_t) -> int32x4_t {
    // SAFETY: registers only, on the CPU features this function requires
    unsafe {
        asm!("smmla {acc:v}.4s, {a:v}.16b, {b:v}.16b", acc = inout(vreg) acc, a = in(vreg) a, b = in(vreg) b,
            options(pure, nomem, nostack));
    }
    acc
}

/// FCVTL: 4 fp16 values (as raw bits) widened exactly to f32 (float16x4_t is still unstable in core::arch).
///
/// # Safety
/// None beyond its arguments: it works on registers only (unsafe for the intrinsics it calls).
#[inline]
unsafe fn fcvtl(h: uint16x4_t) -> float32x4_t {
    let o: float32x4_t;
    // SAFETY: registers only, on the CPU features this function requires
    unsafe {
        asm!("fcvtl {o:v}.4s, {h:v}.4h", o = out(vreg) o, h = in(vreg) h, options(pure, nomem, nostack));
    }
    o
}

/// The halves of two registers paired up for SMMLA: [a.lo, b.lo] and [a.hi, b.hi].
///
/// # Safety
/// None beyond its arguments: it works on registers only (unsafe for the intrinsics it calls).
#[inline]
unsafe fn pair64(a: int8x16_t, b: int8x16_t) -> (int8x16_t, int8x16_t) {
    // SAFETY: registers only, on the CPU features this function requires
    unsafe {
        let (a, b) = (vreinterpretq_u64_s8(a), vreinterpretq_u64_s8(b));
        (vreinterpretq_s8_u64(vzip1q_u64(a, b)), vreinterpretq_s8_u64(vzip2q_u64(a, b)))
    }
}

/// A weight format for gemm_mmla: one 32-weight block as two registers of signed bytes (weights 0-15 and 16-31) plus
/// its fp16 scale. BIAS means the bytes are the nibbles taken as unsigned, so 8 x the activations' sum must be taken
/// off.
pub trait MmlaBlock {
    const SIZE: usize;
    const BIAS: bool;
    /// MIN means the block has an fp16 min m after its scale (Q4_1), so m x the activations' sum is added, on its own
    /// accumulators as q4_1_dotv keeps it.
    const MIN: bool = false;
    /// E8M0 means the scale is one E8M0 byte at the block's start (MXFP4), halved as crate::e8m0_half does, not an
    /// fp16.
    const E8M0: bool = false;
    /// # Safety
    /// p must be valid for SIZE bytes.
    unsafe fn load(p: *const u8) -> (int8x16_t, int8x16_t);
}

/// Q4_1 (20-byte blocks: fp16 d, fp16 m, 16 bytes of nibbles): the nibbles unsigned, no bias, and m x the activations'
/// sum on accumulators of its own (Qwen 3.6's Q4_0 experts' down matrices).
pub struct Q41;
impl MmlaBlock for Q41 {
    const SIZE: usize = Q4_1_BLOCK;
    const BIAS: bool = false;
    const MIN: bool = true;
    #[inline]
    unsafe fn load(p: *const u8) -> (int8x16_t, int8x16_t) {
        // SAFETY: the trait's contract: p is valid for SIZE (Q4_1's 20) bytes, and the loads read p + 4..p + 20
        unsafe {
            let q = vld1q_u8(p.add(4));
            (vreinterpretq_s8_u8(vandq_u8(q, vdupq_n_u8(15))), vreinterpretq_s8_u8(vshrq_n_u8::<4>(q)))
        }
    }
}

/// A Q5 block's 32 five-bit values, weights 0-15 and 16-31: the nibbles at p + nib with the fifth bits (bit l of the
/// u32 at p + qh for weight l) over them, as q5_0_dotv makes them.
#[inline]
///
/// # Safety
/// p must be valid for qh + 4 bytes and for nib + 16 bytes.
unsafe fn q5_values(p: *const u8, qh: usize, nib: usize) -> (uint8x16_t, uint8x16_t) {
    // SAFETY: within this function's contract (its # Safety section above)
    unsafe {
        const SPREAD: [u8; 16] = [0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1];
        const BIT: [u8; 16] = [1, 2, 4, 8, 16, 32, 64, 128, 1, 2, 4, 8, 16, 32, 64, 128];
        let (sp, bit, sixteen) = (vld1q_u8(SPREAD.as_ptr()), vld1q_u8(BIT.as_ptr()), vdupq_n_u8(16));
        let h = vreinterpretq_u8_u32(vdupq_n_u32(core::ptr::read_unaligned(p.add(qh) as *const u32)));
        let ns = vld1q_u8(p.add(nib));
        let lo = vorrq_u8(vandq_u8(ns, vdupq_n_u8(15)), vandq_u8(vtstq_u8(vqtbl1q_u8(h, sp), bit), sixteen));
        let hi =
            vorrq_u8(vshrq_n_u8::<4>(ns), vandq_u8(vtstq_u8(vqtbl1q_u8(h, vaddq_u8(sp, vdupq_n_u8(2))), bit), sixteen));
        (lo, hi)
    }
}

/// Q5_0 (22-byte blocks: fp16 d, 32 fifth bits, 16 bytes of nibbles): each weight as q - 16, exactly a Q8_0 weight
/// under the same scale, so the steps after are Q80's and the bits q5_0_matmul's.
pub struct Q50;
impl MmlaBlock for Q50 {
    const SIZE: usize = Q5_0_BLOCK;
    const BIAS: bool = false;
    #[inline]
    unsafe fn load(p: *const u8) -> (int8x16_t, int8x16_t) {
        // SAFETY: the trait's contract: p is valid for SIZE (Q5_0's 22) bytes, which q5_values reads (2..6, 6..22)
        unsafe {
            let (lo, hi) = q5_values(p, 2, 6);
            let sixteen = vdupq_n_u8(16);
            (vreinterpretq_s8_u8(vsubq_u8(lo, sixteen)), vreinterpretq_s8_u8(vsubq_u8(hi, sixteen)))
        }
    }
}

/// Q5_1 (24-byte blocks: fp16 d, fp16 m, 32 fifth bits, 16 bytes of nibbles): the five-bit values unsigned and m x
/// the activations' sum on accumulators of its own, as Q41 (Flash Next's Q4_K_XL keeps some matrices in Q5_1).
pub struct Q51;
impl MmlaBlock for Q51 {
    const SIZE: usize = Q5_1_BLOCK;
    const BIAS: bool = false;
    const MIN: bool = true;
    #[inline]
    unsafe fn load(p: *const u8) -> (int8x16_t, int8x16_t) {
        // SAFETY: the trait's contract: p is valid for SIZE (Q5_1's 24) bytes, which q5_values reads (4..8, 8..24)
        unsafe {
            let (lo, hi) = q5_values(p, 4, 8);
            (vreinterpretq_s8_u8(lo), vreinterpretq_s8_u8(hi))
        }
    }
}

pub struct Q40;
impl MmlaBlock for Q40 {
    const SIZE: usize = Q4_0_BLOCK;
    const BIAS: bool = true;
    #[inline]
    unsafe fn load(p: *const u8) -> (int8x16_t, int8x16_t) {
        // SAFETY: the trait's contract: p is valid for SIZE (Q4_0's 18) bytes, and the load reads p + 2..p + 18
        unsafe {
            let q = vld1q_u8(p.add(2));
            (vreinterpretq_s8_u8(vandq_u8(q, vdupq_n_u8(15))), vreinterpretq_s8_u8(vshrq_n_u8::<4>(q)))
        }
    }
}

pub struct Q80;
impl MmlaBlock for Q80 {
    const SIZE: usize = 34;
    const BIAS: bool = false;
    #[inline]
    unsafe fn load(p: *const u8) -> (int8x16_t, int8x16_t) {
        // SAFETY: the trait's contract: p is valid for SIZE (34) bytes, and the loads read p + 2..p + 34
        unsafe { (vld1q_s8(p.add(2) as *const i8), vld1q_s8(p.add(18) as *const i8)) }
    }
}

/// IQ4_NL: Q4_0's block layout, with the nibbles looked up in its 16 levels and no bias (ggml-org's Flash Next
/// experts).
pub struct IQ4NL;
impl MmlaBlock for IQ4NL {
    const SIZE: usize = Q4_0_BLOCK;
    const BIAS: bool = false;
    #[inline]
    unsafe fn load(p: *const u8) -> (int8x16_t, int8x16_t) {
        // SAFETY: the trait's contract: p is valid for SIZE (IQ4_NL's 18) bytes, and the load reads p + 2..p + 18
        unsafe {
            let lv = vld1q_s8(IQ4NL_LEVELS.as_ptr());
            let q = vld1q_u8(p.add(2));
            (vqtbl1q_s8(lv, vandq_u8(q, vdupq_n_u8(15))), vqtbl1q_s8(lv, vshrq_n_u8::<4>(q)))
        }
    }
}

/// MXFP4 (17-byte blocks: one E8M0 scale byte, 16 bytes of nibbles): the nibbles looked up in MXFP4_LEVELS (ggml's
/// doubled E2M1 values) and the scale halved, as mxfp4_dotv takes them, so the bits are mxfp4_matmul's (gpt-oss's
/// experts).
pub struct MXFP4;
impl MmlaBlock for MXFP4 {
    const SIZE: usize = crate::MXFP4_BLOCK;
    const BIAS: bool = false;
    const E8M0: bool = true;
    #[inline]
    unsafe fn load(p: *const u8) -> (int8x16_t, int8x16_t) {
        // SAFETY: the trait's contract: p is valid for SIZE (MXFP4's 17) bytes, and the load reads p + 1..p + 17
        unsafe {
            let lv = vld1q_s8(crate::MXFP4_LEVELS.as_ptr());
            let q = vld1q_u8(p.add(1));
            (vqtbl1q_s8(lv, vandq_u8(q, vdupq_n_u8(15))), vqtbl1q_s8(lv, vshrq_n_u8::<4>(q)))
        }
    }
}

/// One pair of vectors' sub-block, packed once for all the rows (and for all the calls over the same vectors): the
/// activations as SMMLA's B operand (bytes 0-7, 8-15, 16-23 and 24-31 of each), the activations' sum (the i16 pair sum,
/// widened) and g.d, with the lanes [v0, v1, v0, v1].
#[derive(Clone, Copy)]
pub struct Packed {
    b: [int8x16_t; 4],
    sum: int32x4_t,
    d: float32x4_t,
}

impl Default for Packed {
    fn default() -> Packed {
        // SAFETY: plain vectors, for which all-zero bits are valid
        unsafe { core::mem::zeroed() }
    }
}

/// The number of packed entries for nv vectors of nb blocks.
pub fn pack_len(nv: usize, nb: usize) -> usize {
    nv.div_ceil(2) * nb * 8
}

/// Packs x (nv x nb blocks) for gemm_mmla_packed: entry (p * nb + b) * 8 + k holds vectors 2p and 2p + 1 (an odd last
/// vector is paired with itself). out holds pack_len(nv, nb) entries.
pub fn mmla_pack(x: &[Groups32], nv: usize, out: &mut [Packed]) {
    let nb = x.len() / nv;
    assert!(nv > 0 && x.len() == nv * nb && out.len() >= pack_len(nv, nb));
    // SAFETY: NEON is baseline on aarch64; the loads read 32 * k..32 * k + 32 (k < 8) of a block's 256-byte qs, and
    // the local arrays sv and dv
    unsafe {
        for p in 0..nv.div_ceil(2) {
            let (v0, v1) = (2 * p, (2 * p + 1).min(nv - 1));
            for b in 0..nb {
                let (x0, x1) = (&x[v0 * nb + b], &x[v1 * nb + b]);
                for k in 0..8 {
                    let (a0, a1) = (x0.qs.as_ptr().add(32 * k), x1.qs.as_ptr().add(32 * k));
                    let (b0, b1) = pair64(vld1q_s8(a0), vld1q_s8(a1));
                    let (b2, b3) = pair64(vld1q_s8(a0.add(16)), vld1q_s8(a1.add(16)));
                    let sum = |xb: &Groups32| xb.sums[k] as i32;
                    let (s0, s1) = (sum(x0), sum(x1));
                    let sv = [s0, s1, s0, s1];
                    let dv = [x0.d[k], x1.d[k], x0.d[k], x1.d[k]];
                    out[(p * nb + b) * 8 + k] =
                        Packed { b: [b0, b1, b2, b3], sum: vld1q_s32(sv.as_ptr()), d: vld1q_f32(dv.as_ptr()) };
                }
            }
        }
    }
}

/// Rows against many vectors by SMMLA: a tile of 2 rows x 2 vectors per instruction, and 4 rows (two tiles) a pass.
/// Each (row, vector, sub-block) integer sum is exact, as with SDOT. The float steps for each (row, vector, sub-block)
/// are q4_0_dot's (and q8_0_dotr's): d_w * g.d, fused onto its own accumulator block after block, with the eight summed
/// as ((0+4) + (2+6)) + ((1+5) + (3+7)). The result has the same bits as the single-vector products; only the lanes
/// hold (row, vector) pairs. An odd last vector's copy is dropped. rows must be a multiple of 4; the outputs go to
/// y[v * y_stride + r].
///
/// # Safety
/// FEAT_I8MM; w holds rows * row_bytes; pk is mmla_pack of nv vectors of nb blocks; y is valid for writes at v *
/// y_stride + r, and nothing else touches those elements during the call.
#[target_feature(enable = "i8mm")]
pub unsafe fn gemm_mmla_packed<B: MmlaBlock>(
    w: &[u8],
    row_bytes: usize,
    rows: usize,
    pk: &[Packed],
    nv: usize,
    nb: usize,
    y: *mut f32,
    y_stride: usize,
) {
    if !B::MIN {
        assert!(nv > 0 && row_bytes >= nb * 8 * B::SIZE && w.len() >= rows * row_bytes);
        let src = OwnRows::<B> { w: w.as_ptr(), row_bytes, of: core::marker::PhantomData };
        // SAFETY: within this function's contract (its # Safety section above)
        return unsafe { gemm_pos(&src, rows, pk, nv, nb, y, y_stride) };
    }
    // the types with a min: its sums take as many accumulators again, so these go through memory (gemm_mmla_tiles)
    //
    // 8 rows a pass from TORC_MMLA8_MIN vectors (default 16), so each packed entry serves four tiles instead of two.
    // Below that, 8 rows cost more in register pressure than they save
    static MIN8: std::sync::LazyLock<usize> =
        std::sync::LazyLock::new(|| crate::switches::num("TORC_MMLA8_MIN").unwrap_or(16));
    let r8 = if nv >= *MIN8 { rows / 8 * 8 } else { 0 };
    // TORC_VPANEL=P (default 0 = off): take the vectors P pairs at a time OUTSIDE the rows, so a panel's
    // packed vectors are read for every row of the call while they are still in L1, instead of once per 8 rows from L2
    // (a prompt block's 512 vectors pack to 3 MB). Each (row, vector) goes through the same steps in the same order, so
    // the bits are the same
    static VPANEL: std::sync::LazyLock<usize> =
        std::sync::LazyLock::new(|| crate::switches::num("TORC_VPANEL").unwrap_or(0));
    let np = nv.div_ceil(2);
    if *VPANEL > 0 && np > *VPANEL {
        for p0 in (0..np).step_by(*VPANEL) {
            let p1 = (p0 + *VPANEL).min(np);
            let nv1 = (2 * p1).min(nv) - 2 * p0;
            let pk1 = &pk[p0 * nb * 8..];
            // SAFETY: within this function's contract (its # Safety section above)
            unsafe {
                let y1 = y.add(2 * p0 * y_stride);
                if r8 > 0 {
                    gemm_mmla_tiles::<B, 4>(w, row_bytes, r8, pk1, nv1, nb, y1, y_stride);
                }
                if r8 < rows {
                    gemm_mmla_tiles::<B, 2>(
                        &w[r8 * row_bytes..],
                        row_bytes,
                        rows - r8,
                        pk1,
                        nv1,
                        nb,
                        y1.add(r8),
                        y_stride,
                    );
                }
            }
        }
        return;
    }
    // SAFETY: within this function's contract (its # Safety section above)
    unsafe {
        if r8 > 0 {
            gemm_mmla_tiles::<B, 4>(w, row_bytes, r8, pk, nv, nb, y, y_stride);
        }
        if r8 < rows {
            gemm_mmla_tiles::<B, 2>(&w[r8 * row_bytes..], row_bytes, rows - r8, pk, nv, nb, y.add(r8), y_stride);
        }
    }
}

/// gemm_mmla_packed's body: T tiles of 2 rows a pass (rows must be a multiple of 2T).
#[target_feature(enable = "i8mm")]
///
/// # Safety
/// The CPU has FEAT_DotProd and FEAT_I8MM; y is valid for writes at v * y_stride + r for every v < nv and r < rows.
/// (The slices' sizes are asserted here.)
unsafe fn gemm_mmla_tiles<B: MmlaBlock, const T: usize>(
    w: &[u8],
    row_bytes: usize,
    rows: usize,
    pk: &[Packed],
    nv: usize,
    nb: usize,
    y: *mut f32,
    y_stride: usize,
) {
    assert!(nv > 0 && rows.is_multiple_of(2 * T) && row_bytes >= nb * 8 * B::SIZE && pk.len() >= pack_len(nv, nb));
    assert!(w.len() >= rows * row_bytes);
    let np = nv.div_ceil(2);
    // SAFETY: within this function's contract (its # Safety section above)
    unsafe {
        // acc[(p * 8 + k) * T + t] is tile t (rows r0 + 2t and r0 + 2t + 1) of pair p at block position k. It lives on
        // the stack for up to 1024 vectors (there is one call per 16-row task, so no allocation each time), and on the
        // heap beyond that
        let mut stack = core::mem::MaybeUninit::<[float32x4_t; 1024]>::uninit();
        let mut heap = Vec::new();
        let acc: &mut [float32x4_t] = if np * 8 * T <= 1024 {
            crate::zeroed_prefix(&mut stack, np * 8 * T)
        } else {
            heap.resize(np * 8 * T, vdupq_n_f32(0.0));
            &mut heap
        };
        // B::MIN (Q4_1): accm holds m x the activations' sum the same way, added to acc's total at the end
        let mut mstack = core::mem::MaybeUninit::<[float32x4_t; 1024]>::uninit();
        let mut mheap = Vec::new();
        let accm: &mut [float32x4_t] = if !B::MIN {
            &mut []
        } else if np * 8 * T <= 1024 {
            crate::zeroed_prefix(&mut mstack, np * 8 * T)
        } else {
            mheap.resize(np * 8 * T, vdupq_n_f32(0.0));
            &mut mheap
        };
        // the pairs go a panel at a time (TORC_MMLA_PANEL pairs, default 16; 0 takes them all at once), so a panel's
        // sums stay in L1 across all the blocks instead of streaming through it (with many vectors, as in a prompt's
        // dense products), at the cost of unpacking the rows' blocks again for each panel. The order of every sum is
        // unchanged, so the bits are the same
        static PANEL: std::sync::LazyLock<usize> =
            std::sync::LazyLock::new(|| crate::switches::num("TORC_MMLA_PANEL").unwrap_or(16));
        let panel = if *PANEL == 0 { np } else { (*PANEL).min(np) };
        for r0 in (0..rows).step_by(2 * T) {
            acc.fill(vdupq_n_f32(0.0));
            accm.fill(vdupq_n_f32(0.0));
            for p0 in (0..np).step_by(panel) {
                let p1 = (p0 + panel).min(np);
                for b in 0..nb {
                    for k in 0..8 {
                        let at = |i: usize| w.as_ptr().add((r0 + i) * row_bytes + (b * 8 + k) * B::SIZE);
                        // each tile's scales as [d_i d_i d_j d_j], widened 4 at a time (FCVTL, exact, as f16_to_f32);
                        // the mins the same way from byte 2
                        let h = |i: usize, o: usize| u16::from_le_bytes([*at(i).add(o), *at(i).add(o + 1)]);
                        let mut dk = [vdupq_n_f32(0.0); T];
                        let mut mk = [vdupq_n_f32(0.0); T];
                        let mut a = [[vdupq_n_s8(0); 4]; T];
                        for q in 0..T / 2 {
                            let d = if B::E8M0 {
                                let e: [f32; 4] = core::array::from_fn(|i| crate::e8m0_half(*at(4 * q + i)));
                                vld1q_f32(e.as_ptr())
                            } else {
                                let hv = [h(4 * q, 0), h(4 * q + 1, 0), h(4 * q + 2, 0), h(4 * q + 3, 0)];
                                fcvtl(vld1_u16(hv.as_ptr()))
                            };
                            dk[2 * q] = vzip1q_f32(d, d);
                            dk[2 * q + 1] = vzip2q_f32(d, d);
                            if B::MIN {
                                let mv = [h(4 * q, 2), h(4 * q + 1, 2), h(4 * q + 2, 2), h(4 * q + 3, 2)];
                                let m = fcvtl(vld1_u16(mv.as_ptr()));
                                mk[2 * q] = vzip1q_f32(m, m);
                                mk[2 * q + 1] = vzip2q_f32(m, m);
                            }
                        }
                        for t in 0..T {
                            let (li, hi) = B::load(at(2 * t));
                            let (lj, hj) = B::load(at(2 * t + 1));
                            let (x0, x1) = pair64(li, lj);
                            let (x2, x3) = pair64(hi, hj);
                            a[t] = [x0, x1, x2, x3];
                        }
                        for p in p0..p1 {
                            let q = pk.get_unchecked((p * nb + b) * 8 + k);
                            let bias = vshlq_n_s32::<3>(q.sum);
                            let ac = acc.as_mut_ptr().add((p * 8 + k) * T);
                            for t in 0..T {
                                let mut s = smmla(vdupq_n_s32(0), a[t][0], q.b[0]);
                                s = smmla(s, a[t][1], q.b[1]);
                                s = smmla(s, a[t][2], q.b[2]);
                                s = smmla(s, a[t][3], q.b[3]);
                                if B::BIAS {
                                    s = vsubq_s32(s, bias);
                                }
                                *ac.add(t) = vfmaq_f32(*ac.add(t), vmulq_f32(dk[t], q.d), vcvtq_f32_s32(s));
                                if B::MIN {
                                    let am = accm.as_mut_ptr().add((p * 8 + k) * T + t);
                                    *am = vfmaq_f32(*am, vmulq_f32(mk[t], q.d), vcvtq_f32_s32(q.sum));
                                }
                            }
                        }
                    }
                }
            }
            for p in 0..np {
                let (v0, v1) = (2 * p, 2 * p + 1);
                for t in 0..T {
                    let fold = |s: &[float32x4_t]| {
                        let a = |k: usize| s[(p * 8 + k) * T + t];
                        vaddq_f32(
                            vaddq_f32(vaddq_f32(a(0), a(4)), vaddq_f32(a(2), a(6))),
                            vaddq_f32(vaddq_f32(a(1), a(5)), vaddq_f32(a(3), a(7))),
                        )
                    };
                    // q4_1_dotv's last step: the d sums' total plus the m sums' total
                    let r = if B::MIN { vaddq_f32(fold(acc), fold(accm)) } else { fold(acc) };
                    let mut o = [0.0f32; 4];
                    vst1q_f32(o.as_mut_ptr(), r);
                    let row = r0 + 2 * t;
                    *y.add(v0 * y_stride + row) = o[0];
                    *y.add(v0 * y_stride + row + 1) = o[2];
                    if v1 < nv {
                        *y.add(v1 * y_stride + row) = o[1];
                        *y.add(v1 * y_stride + row + 1) = o[3];
                    }
                }
            }
        }
    }
}

/// The bytes of one block position of 4 Q4_0 rows repacked for SMMLA (q4_0_repack4): the same as 4 blocks.
pub const Q4X4_GROUP: usize = 4 * Q4_0_BLOCK;

/// Repacks 4 Q4_0 rows (each nb * 8 blocks, row_bytes apart) for gemm_q4x4. Each block position holds the 4 fp16
/// scales, then, for rows (0, 1) and (2, 3), two 16-byte registers whose low and high nibbles are SMMLA's A operands as
/// they stand: register 1's low nibbles are [row i w0-7, row j w0-7] and its high ones [w8-15, w8-15], and register 2
/// is the same for w16-23 and w24-31. These are the same integers and scales as the source, only permuted, so any
/// product over it has the source's bits. out holds nb * 8 * Q4X4_GROUP bytes.
pub fn q4_0_repack4(src: &[u8], row_bytes: usize, nb: usize, out: &mut [u8]) {
    assert!(src.len() >= 3 * row_bytes + nb * 8 * Q4_0_BLOCK && out.len() >= nb * 8 * Q4X4_GROUP);
    for bk in 0..nb * 8 {
        let blk = |i: usize| &src[i * row_bytes + bk * Q4_0_BLOCK..i * row_bytes + (bk + 1) * Q4_0_BLOCK];
        // weight n (0..32) of row i, as its nibble value
        let wt = |i: usize, n: usize| if n < 16 { blk(i)[2 + n] & 15 } else { blk(i)[2 + n - 16] >> 4 };
        let o = &mut out[bk * Q4X4_GROUP..(bk + 1) * Q4X4_GROUP];
        for i in 0..4 {
            o[2 * i..2 * i + 2].copy_from_slice(&blk(i)[..2]);
        }
        for t in 0..2 {
            let (ri, rj) = (2 * t, 2 * t + 1);
            for half in 0..2 {
                let base = 8 + t * 32 + half * 16;
                for m in 0..8 {
                    let n = 16 * half + m;
                    o[base + m] = wt(ri, n) | (wt(ri, n + 8) << 4);
                    o[base + 8 + m] = wt(rj, n) | (wt(rj, n + 8) << 4);
                }
            }
        }
    }
}

/// gemm_mmla_packed::<Q40> over rows repacked by q4_0_repack4 (quads: rows / 4 groups of nb * 8 * Q4X4_GROUP bytes),
/// with no unpacking left beyond a mask and a shift. The same bits.
///
/// # Safety
/// FEAT_I8MM; w holds rows / 4 repacked quads; pk is mmla_pack of nv vectors of nb blocks; y as for gemm_mmla_packed.
#[target_feature(enable = "i8mm")]
pub unsafe fn gemm_q4x4(w: &[u8], rows: usize, pk: &[Packed], nv: usize, nb: usize, y: *mut f32, y_stride: usize) {
    // SAFETY: within this function's contract (its # Safety section above)
    unsafe { gemm_x4::<Q4x4>(w, rows, pk, nv, nb, y, y_stride) }
}

/// Rows repacked by q4_0_repack4 against 1-3 vectors by SDOT, 4 rows a pass with one row per lane. For each block
/// position k, the 4 rows' scales are one 8-byte load; each tile register is dotted against the vector's 8 bytes twice
/// over ([x0-7, x0-7], with lanes 0-1 for row i and 2-3 for row j), and one pairwise add leaves the 4 rows' exact sums
/// in the 4 lanes. For each (row, vector) the float steps are q4_0_dot's: (d_w * g.d) fused onto the sub-block's own
/// accumulator block after block, then ((0+4) + (2+6)) + ((1+5) + (3+7)), so the bits are the same as q4_0_dot_rows.
/// The rows of a pass are read as one stream (the 4 interleaved) rather than four. The outputs go to y[v * y_stride +
/// r].
///
/// # Safety
/// FEAT_DotProd; w holds rows / 4 repacked quads of x.len() / nv blocks; rows is a multiple of 4; 1 <= nv <= 3; y is
/// valid for writes at v * y_stride + r, and nothing else touches those elements during the call.
#[target_feature(enable = "dotprod")]
pub unsafe fn q4x4_matmul(w: &[u8], rows: usize, x: &[Groups32], nv: usize, y: *mut f32, y_stride: usize) {
    let nb = x.len() / nv;
    let quad = nb * 8 * Q4X4_GROUP;
    assert!(rows.is_multiple_of(4) && (1..=3).contains(&nv) && x.len() == nv * nb && w.len() >= rows / 4 * quad);
    // SAFETY: within this function's contract (its # Safety section above)
    unsafe {
        match nv {
            1 => q4x4_pass::<1>(w, rows, x, nb, y, y_stride),
            2 => q4x4_pass::<2>(w, rows, x, nb, y, y_stride),
            _ => q4x4_pass::<3>(w, rows, x, nb, y, y_stride),
        }
    }
}

#[inline]
#[target_feature(enable = "dotprod")]
///
/// # Safety
/// The CPU has FEAT_DotProd; w holds rows / 4 quads of gemm_q4x4's layout for nb blocks; x holds NV vectors of nb
/// groups; y is valid for writes at v * y_stride + r for every v < NV and r < rows.
unsafe fn q4x4_pass<const NV: usize>(w: &[u8], rows: usize, x: &[Groups32], nb: usize, y: *mut f32, y_stride: usize) {
    let quad = nb * 8 * Q4X4_GROUP;
    // SAFETY: within this function's contract (its # Safety section above)
    unsafe {
        let m15 = vdupq_n_u8(15);
        for r0 in (0..rows).step_by(4) {
            let base = w.as_ptr().add(r0 / 4 * quad);
            let mut acc = [[vdupq_n_f32(0.0); 8]; NV];
            for b in 0..nb {
                for k in 0..8 {
                    let g = base.add((b * 8 + k) * Q4X4_GROUP);
                    let dw = fcvtl(vld1_u16(g as *const u16));
                    let (r1, r2, r3, r4) =
                        (vld1q_u8(g.add(8)), vld1q_u8(g.add(24)), vld1q_u8(g.add(40)), vld1q_u8(g.add(56)));
                    let lo = |r: uint8x16_t| vreinterpretq_s8_u8(vandq_u8(r, m15));
                    let hi = |r: uint8x16_t| vreinterpretq_s8_u8(vshrq_n_u8::<4>(r));
                    let (a0, a1, a2, a3) = (lo(r1), hi(r1), lo(r2), hi(r2));
                    let (c0, c1, c2, c3) = (lo(r3), hi(r3), lo(r4), hi(r4));
                    for v in 0..NV {
                        let xb = x.get_unchecked(v * nb + b);
                        let a = xb.qs.as_ptr().add(32 * k);
                        let dup = |o: usize| vreinterpretq_s8_s64(vld1q_dup_s64(a.add(o) as *const i64));
                        let (x0, x1, x2, x3) = (dup(0), dup(8), dup(16), dup(24));
                        let s = sdot(sdot(sdot(sdot(vdupq_n_s32(0), a0, x0), a1, x1), a2, x2), a3, x3);
                        let t = sdot(sdot(sdot(sdot(vdupq_n_s32(0), c0, x0), c1, x1), c2, x2), c3, x3);
                        let bias = 8 * xb.sums[k] as i32;
                        let iv = vsubq_s32(vpaddq_s32(s, t), vdupq_n_s32(bias));
                        acc[v][k] = vfmaq_f32(acc[v][k], vmulq_n_f32(dw, xb.d[k]), vcvtq_f32_s32(iv));
                    }
                }
            }
            for (v, a) in acc.iter().enumerate() {
                let r = vaddq_f32(
                    vaddq_f32(vaddq_f32(a[0], a[4]), vaddq_f32(a[2], a[6])),
                    vaddq_f32(vaddq_f32(a[1], a[5]), vaddq_f32(a[3], a[7])),
                );
                vst1q_f32(y.add(v * y_stride + r0), r);
            }
        }
    }
}

pub use crate::lay::{Q8_LAY_GROUP, q8_0_lay4};

/// Sixteen int8 weights against sixteen int8 activations, exactly: each product fits int16 (|w a| <= 128 x 128), the
/// pairs are widened into int32 and summed, so any order gives the same integer. Baseline NEON (no DotProd), so every
/// aarch64 core takes it. quant::iq1_m calls it, having measured faster through it, and quant::dots::dot_w32 takes
/// dot_w32 on aarch64; the 16-wide shared loop stays the compiler's, which measured faster for IQ2_S and IQ2_XS.
///
/// # Safety
/// w and a must each point at 16 readable bytes.
#[inline(always)]
pub(crate) unsafe fn dot_w16(w: *const i8, a: *const i8) -> i32 {
    // SAFETY: within this function's contract (its # Safety section above)
    unsafe {
        let (wv, av) = (vld1q_s8(w), vld1q_s8(a));
        let s = vpaddlq_s16(vmull_s8(vget_low_s8(wv), vget_low_s8(av)));
        vaddvq_s32(vpadalq_s16(s, vmull_high_s8(wv, av)))
    }
}

/// dot_w16 over 32 weights.
///
/// # Safety
/// w and a must each point at 32 readable bytes.
#[inline(always)]
pub(crate) unsafe fn dot_w32(w: *const i8, a: *const i8) -> i32 {
    // SAFETY: within this function's contract (its # Safety section above)
    unsafe {
        let (w0, a0, w1, a1) = (vld1q_s8(w), vld1q_s8(a), vld1q_s8(w.add(16)), vld1q_s8(a.add(16)));
        let mut s = vpaddlq_s16(vmull_s8(vget_low_s8(w0), vget_low_s8(a0)));
        s = vpadalq_s16(s, vmull_high_s8(w0, a0));
        s = vpadalq_s16(s, vmull_s8(vget_low_s8(w1), vget_low_s8(a1)));
        vaddvq_s32(vpadalq_s16(s, vmull_high_s8(w1, a1)))
    }
}

/// Q2_0's 64 codes (four to a byte, low bits first, after the block's 2-byte scale) as the integers -1..2 they stand
/// for: one shift and mask per field, and vst4q writes the four fields interleaved, which is the weights' own order
/// (weight 4i + k is field k of byte i). The same bytes as the scalar unpack in quant::q2_0.
///
/// # Safety
/// blk must point at an 18-byte Q2_0 block and out at 64 writable bytes.
#[inline(always)]
pub(crate) unsafe fn unpack_q2_0(blk: *const u8, out: *mut i8) {
    // SAFETY: within this function's contract (its # Safety section above)
    unsafe {
        let (src, m3, one) = (vld1q_u8(blk.add(2)), vdupq_n_u8(3), vdupq_n_s8(1));
        let f = |v: uint8x16_t| vsubq_s8(vreinterpretq_s8_u8(vandq_u8(v, m3)), one);
        let fields = int8x16x4_t(f(src), f(vshrq_n_u8::<2>(src)), f(vshrq_n_u8::<4>(src)), f(vshrq_n_u8::<6>(src)));
        vst4q_s8(out, fields);
    }
}

/// Q2_K's 256 codes (0..3, no offset) in the order the activations are in: each 16-byte quarter of the code area
/// (after the 16 bytes of scales) holds four groups, field j of quarter h being group (h / 2) * 8 + 2j + h % 2, as
/// quant::q2_k reads it. The same bytes as that scalar unpack.
///
/// # Safety
/// blk must point at an 84-byte Q2_K block and out at 256 writable bytes.
#[inline(always)]
pub(crate) unsafe fn unpack_q2_k(blk: *const u8, out: *mut i8) {
    // SAFETY: within this function's contract (its # Safety section above)
    unsafe {
        let m3 = vdupq_n_u8(3);
        for h in 0..4usize {
            let src = vld1q_u8(blk.add(16 + 16 * h));
            let v = [src, vshrq_n_u8::<2>(src), vshrq_n_u8::<4>(src), vshrq_n_u8::<6>(src)];
            for (j, f) in v.into_iter().enumerate() {
                let g = (h / 2) * 8 + 2 * j + h % 2;
                vst1q_s8(out.add(16 * g), vreinterpretq_s8_u8(vandq_u8(f, m3)));
            }
        }
    }
}

/// A 4-row layout for gemm_x4 / x4_matmul. Each block position (32 weights of 4 rows) takes GROUP bytes, the 4 fp16
/// scales first. ops gives tile t's (rows 2t and 2t + 1) four SMMLA A operands as signed bytes ([row i w0-7, row j
/// w0-7], [w8-15, w8-15], [w16-23, w16-23], [w24-31, w24-31]); BIAS means they are nibbles, so 8 x the activations' sum
/// must be taken off. This trait is only the per-quant part; the passes are shared.
pub trait X4 {
    const GROUP: usize;
    const BIAS: bool;
    /// # Safety
    /// g must be valid for GROUP bytes.
    unsafe fn ops(g: *const u8, t: usize) -> [int8x16_t; 4];
}

/// Q4_0 repacked by q4_0_repack4 (gemm_q4x4's layout).
pub struct Q4x4;
impl X4 for Q4x4 {
    const GROUP: usize = Q4X4_GROUP;
    const BIAS: bool = true;
    #[inline(always)]
    unsafe fn ops(g: *const u8, t: usize) -> [int8x16_t; 4] {
        // SAFETY: the trait's contract: g is valid for GROUP (72) bytes; with t < 2 the loads end by 8 + 32 t + 32 <=
        // 72
        unsafe {
            let (r1, r2) = (vld1q_u8(g.add(8 + 32 * t)), vld1q_u8(g.add(24 + 32 * t)));
            let m15 = vdupq_n_u8(15);
            let lo = |r: uint8x16_t| vreinterpretq_s8_u8(vandq_u8(r, m15));
            let hi = |r: uint8x16_t| vreinterpretq_s8_u8(vshrq_n_u8::<4>(r));
            [lo(r1), hi(r1), lo(r2), hi(r2)]
        }
    }
}

/// IQ4_NL repacked by q4_0_repack4 (its blocks are Q4_0's: an fp16 scale and 32 nibbles): the nibbles looked up in the
/// 16 levels, no bias.
pub struct IQ4NLx4;
impl X4 for IQ4NLx4 {
    const GROUP: usize = Q4X4_GROUP;
    const BIAS: bool = false;
    #[inline(always)]
    unsafe fn ops(g: *const u8, t: usize) -> [int8x16_t; 4] {
        // SAFETY: the trait's contract: g is valid for GROUP (72) bytes; with t < 2 the loads end by 8 + 32 t + 32 <=
        // 72
        unsafe {
            let (r1, r2) = (vld1q_u8(g.add(8 + 32 * t)), vld1q_u8(g.add(24 + 32 * t)));
            let (lv, m15) = (vld1q_s8(IQ4NL_LEVELS.as_ptr()), vdupq_n_u8(15));
            let lo = |r: uint8x16_t| vqtbl1q_s8(lv, vandq_u8(r, m15));
            let hi = |r: uint8x16_t| vqtbl1q_s8(lv, vshrq_n_u8::<4>(r));
            [lo(r1), hi(r1), lo(r2), hi(r2)]
        }
    }
}

/// Q8_0 laid out by q8_0_lay4: the operands as they stand, in four loads.
pub struct Q8x4;
impl X4 for Q8x4 {
    const GROUP: usize = Q8_LAY_GROUP;
    const BIAS: bool = false;
    #[inline(always)]
    unsafe fn ops(g: *const u8, t: usize) -> [int8x16_t; 4] {
        // SAFETY: the trait's contract: g is valid for GROUP (136) bytes; with t < 2 the loads end by 8 + 64 t + 64 <=
        // 136
        unsafe {
            let p = g.add(8 + 64 * t) as *const i8;
            [vld1q_s8(p), vld1q_s8(p.add(16)), vld1q_s8(p.add(32)), vld1q_s8(p.add(48))]
        }
    }
}

/// gemm_q4x4 over any X4 layout (quads: rows / 4 groups of nb * 8 * B::GROUP bytes). For each (row, vector, sub-block)
/// it forms the exact integer sum and then applies gemm_mmla_packed's float steps, so the bits are the same as
/// gemm_mmla_packed over the source (Q8x4 as ::<Q80>, Q4x4 as ::<Q40>, IQ4NLx4 as ::<IQ4NL>) and as the single-vector
/// rows. gemm_pos takes a quad against four pairs of vectors at a time.
///
/// # Safety
/// FEAT_I8MM; w holds rows / 4 laid-out quads; pk is mmla_pack of nv vectors of nb blocks; y as for gemm_mmla_packed.
#[target_feature(enable = "i8mm")]
pub unsafe fn gemm_x4<B: X4>(w: &[u8], rows: usize, pk: &[Packed], nv: usize, nb: usize, y: *mut f32, y_stride: usize) {
    let quad = nb * 8 * B::GROUP;
    assert!(nv > 0 && rows.is_multiple_of(4) && pk.len() >= pack_len(nv, nb) && w.len() >= rows / 4 * quad);
    let src = LaidRows::<B> { w: w.as_ptr(), quad, of: core::marker::PhantomData };
    // SAFETY: within this function's contract (its # Safety section above)
    unsafe { gemm_pos(&src, rows, pk, nv, nb, y, y_stride) }
}

/// Rows of 32-weight blocks as gemm_pos takes them, a quad (4 rows) at a time. Block position i is block i of each row.
trait PosSrc {
    /// The operands are nibbles, so 8 x the activations' sum must be taken off.
    const BIAS: bool;
    /// Whether the operands take enough work to make that they are kept for the vectors after the first four pairs.
    const KEEP: bool;
    /// Position i of quad q: tile t's (rows 2t and 2t + 1) four SMMLA A operands.
    ///
    /// # Safety
    /// The rows reach quad q and position i.
    unsafe fn ops(&self, q: usize, i: usize) -> [[int8x16_t; 4]; 2];
    /// The 4 rows' scales there.
    ///
    /// # Safety
    /// As for ops.
    unsafe fn d(&self, q: usize, i: usize) -> float32x4_t;
}

/// Quads laid out as B says, quad bytes each.
struct LaidRows<B: X4> {
    w: *const u8,
    quad: usize,
    of: core::marker::PhantomData<B>,
}
impl<B: X4> PosSrc for LaidRows<B> {
    const BIAS: bool = B::BIAS;
    const KEEP: bool = false;
    #[inline(always)]
    unsafe fn ops(&self, q: usize, i: usize) -> [[int8x16_t; 4]; 2] {
        // SAFETY: the trait's contract
        unsafe {
            let g = self.w.add(q * self.quad + i * B::GROUP);
            [B::ops(g, 0), B::ops(g, 1)]
        }
    }
    #[inline(always)]
    unsafe fn d(&self, q: usize, i: usize) -> float32x4_t {
        // SAFETY: the trait's contract: a group's first 8 bytes are the four fp16 scales
        unsafe { fcvtl(vld1_u16(self.w.add(q * self.quad + i * B::GROUP) as *const u16)) }
    }
}

/// A type's own rows, row_bytes apart, paired into operands as they are read.
struct OwnRows<B: MmlaBlock> {
    w: *const u8,
    row_bytes: usize,
    of: core::marker::PhantomData<B>,
}
impl<B: MmlaBlock> OwnRows<B> {
    /// Row r (0..4) of quad q's block at position i.
    ///
    /// # Safety
    /// The rows reach it.
    #[inline(always)]
    unsafe fn at(&self, q: usize, i: usize, r: usize) -> *const u8 {
        // SAFETY: the caller's word
        unsafe { self.w.add((4 * q + r) * self.row_bytes + i * B::SIZE) }
    }
}
impl<B: MmlaBlock> PosSrc for OwnRows<B> {
    const BIAS: bool = B::BIAS;
    const KEEP: bool = true;
    #[inline(always)]
    unsafe fn ops(&self, q: usize, i: usize) -> [[int8x16_t; 4]; 2] {
        // SAFETY: the trait's contract
        unsafe {
            let tile = |t: usize| {
                let (li, hi) = B::load(self.at(q, i, 2 * t));
                let (lj, hj) = B::load(self.at(q, i, 2 * t + 1));
                let ((x0, x1), (x2, x3)) = (pair64(li, lj), pair64(hi, hj));
                [x0, x1, x2, x3]
            };
            [tile(0), tile(1)]
        }
    }
    #[inline(always)]
    unsafe fn d(&self, q: usize, i: usize) -> float32x4_t {
        // SAFETY: the trait's contract
        unsafe {
            if B::E8M0 {
                let e: [f32; 4] = core::array::from_fn(|r| crate::e8m0_half(*self.at(q, i, r)));
                return vld1q_f32(e.as_ptr());
            }
            // the fp16 scales widened (FCVTL, exact, as f16_to_f32)
            let hv: [u16; 4] = core::array::from_fn(|r| core::ptr::read_unaligned(self.at(q, i, r).cast::<u16>()));
            fcvtl(vld1_u16(hv.as_ptr()))
        }
    }
}

/// One block position of a quad as PosSrc gave it.
struct Pos {
    a: [[int8x16_t; 4]; 2],
    d: float32x4_t,
}

/// S's quads from q0 on, kept in buf (n positions a quad) as they are made (MAKE), or read back from there.
struct KeptPos<'a, S: PosSrc, const MAKE: bool> {
    src: &'a S,
    buf: *mut Pos,
    q0: usize,
    n: usize,
}
impl<S: PosSrc, const MAKE: bool> KeptPos<'_, S, MAKE> {
    /// # Safety
    /// buf has room for position i of quad q.
    #[inline(always)]
    unsafe fn at(&self, q: usize, i: usize) -> *mut Pos {
        // SAFETY: the caller's word
        unsafe { self.buf.add((q - self.q0) * self.n + i) }
    }
}
impl<S: PosSrc, const MAKE: bool> PosSrc for KeptPos<'_, S, MAKE> {
    const BIAS: bool = S::BIAS;
    const KEEP: bool = false;
    #[inline(always)]
    unsafe fn ops(&self, q: usize, i: usize) -> [[int8x16_t; 4]; 2] {
        // SAFETY: the trait's contract, and buf has room for the quad
        unsafe {
            let at = self.at(q, i);
            if MAKE {
                let a = self.src.ops(q, i);
                (*at).a = a;
                return a;
            }
            (*at).a
        }
    }
    #[inline(always)]
    unsafe fn d(&self, q: usize, i: usize) -> float32x4_t {
        // SAFETY: as for ops
        unsafe {
            let at = self.at(q, i);
            if MAKE {
                (*at).d = self.src.d(q, i);
            }
            (*at).d
        }
    }
}

/// The SMMLA body of the 32-weight blocks: a quad against four pairs of vectors at a time (2 x 4 tiles). The first four
/// pairs take up to 16 rows, then the next four, so the weights and the vectors are both read from L1 after their first
/// pass; with S::KEEP the operands the first pairs' pass makes are kept for the others.
///
/// # Safety
/// The CPU has FEAT_I8MM; src has rows / 4 quads of nb * 8 blocks; pk is mmla_pack of nv vectors (nv > 0) of nb blocks;
/// y is valid for writes at v * y_stride + r for every v < nv and r < rows.
#[target_feature(enable = "i8mm")]
unsafe fn gemm_pos<S: PosSrc>(src: &S, rows: usize, pk: &[Packed], nv: usize, nb: usize, y: *mut f32, y_stride: usize) {
    // the positions kept at a time (a quarter of L1 at most), on the stack unless a row is longer than that
    const KEPT: usize = 128;
    let np = nv.div_ceil(2);
    assert!(rows.is_multiple_of(4) && pk.len() >= np * nb * 8);
    let (keep, n) = (S::KEEP && np > 4, nb * 8);
    let quads = if keep { (KEPT / n).clamp(1, 4) } else { 4 };
    let mut stack = core::mem::MaybeUninit::<[Pos; KEPT]>::uninit();
    let mut heap: Vec<Pos> = Vec::new();
    let buf = if keep && quads * n > KEPT {
        heap.reserve_exact(quads * n);
        heap.as_mut_ptr()
    } else {
        stack.as_mut_ptr().cast::<Pos>()
    };
    for q0 in (0..rows / 4).step_by(quads) {
        let qs = q0..(q0 + quads).min(rows / 4);
        let mut p = 0;
        while p < np {
            // five pairs go as three and two, not four and a lone one
            let many = if np - p == 5 { 3 } else { (np - p).min(4) };
            // SAFETY: within this function's contract (its # Safety section above); with keep, buf has room for quads *
            // n positions, and the first pairs' pass writes every one that the later passes read
            unsafe {
                let (pp, yp, v) = (pk.as_ptr().add(p * n), y.add(2 * p * y_stride), nv - 2 * p);
                if !keep {
                    quads_pos(src, qs.clone(), many, p == 0, pp, v, nb, yp, y_stride);
                } else if p == 0 {
                    let make = KeptPos::<S, true> { src, buf, q0, n };
                    quads_pos(&make, qs.clone(), many, true, pp, v, nb, yp, y_stride);
                } else {
                    let kept = KeptPos::<S, false> { src, buf, q0, n };
                    quads_pos(&kept, qs.clone(), many, false, pp, v, nb, yp, y_stride);
                }
            }
            p += many;
        }
    }
}

/// gemm_pos' quads qs against many <= 4 pairs of vectors.
///
/// # Safety
/// As for gemm_pos: pk points at the first pair's nb * 8 entries, the next pairs' following them, and y at row 0 of its
/// first vector.
#[target_feature(enable = "i8mm")]
unsafe fn quads_pos<S: PosSrc>(
    src: &S,
    qs: core::ops::Range<usize>,
    many: usize,
    first: bool,
    pk: *const Packed,
    nv: usize,
    nb: usize,
    y: *mut f32,
    y_stride: usize,
) {
    for q in qs {
        // SAFETY: within this function's contract (its # Safety section above)
        unsafe {
            let yq = y.add(4 * q);
            match many {
                4 => pos_pairs::<S, 4>(src, q, first, pk, nv, nb, yq, y_stride),
                3 => pos_pairs::<S, 3>(src, q, first, pk, nv, nb, yq, y_stride),
                2 => pos_pairs::<S, 2>(src, q, first, pk, nv, nb, yq, y_stride),
                _ => pos_pairs::<S, 1>(src, q, first, pk, nv, nb, yq, y_stride),
            }
        }
    }
}

/// gemm_pos' pass: quad q against P pairs of vectors. Vector v's four outputs go to y[v * y_stride..], for v < nv (an
/// odd count's last pair is one vector twice). Each block position has its own chain, d_w * d_x fused onto it block
/// after block, and the eight are summed as ((0+4) + (2+6)) + ((1+5) + (3+7)), as the single-vector rows do. A
/// position's chains (2 tiles x P pairs) stay in registers from the row's first block to its last, one position after
/// another; with first, for the pairs that bring the weights in from RAM, the blocks go in their own order, which the
/// core's prefetcher follows, and the chains through memory.
///
/// # Safety
/// As for quads_pos, with y at the quad's first row.
#[target_feature(enable = "i8mm")]
unsafe fn pos_pairs<S: PosSrc, const P: usize>(
    src: &S,
    q: usize,
    first: bool,
    pk: *const Packed,
    nv: usize,
    nb: usize,
    y: *mut f32,
    y_stride: usize,
) {
    // SAFETY: within this function's contract (its # Safety section above)
    unsafe {
        // [k][p][t]: position k's sums of tile t of pair p, lanes [r_i v0, r_i v1, r_j v0, r_j v1]
        let mut sums = [[[vdupq_n_f32(0.0); 2]; P]; 8];
        let step = |b: usize, k: usize, acc: &mut [[float32x4_t; 2]; P]| {
            let e: [&Packed; P] = core::array::from_fn(|p| &*pk.add((p * nb + b) * 8 + k));
            let d = src.d(q, b * 8 + k);
            let dk = [vzip1q_f32(d, d), vzip2q_f32(d, d)];
            let a = src.ops(q, b * 8 + k);
            let mut s = [[vdupq_n_s32(0); 2]; P];
            for o in 0..4 {
                for p in 0..P {
                    for t in 0..2 {
                        s[p][t] = smmla(s[p][t], a[t][o], e[p].b[o]);
                    }
                }
            }
            for p in 0..P {
                for t in 0..2 {
                    if S::BIAS {
                        s[p][t] = vsubq_s32(s[p][t], vshlq_n_s32::<3>(e[p].sum));
                    }
                    acc[p][t] = vfmaq_f32(acc[p][t], vmulq_f32(dk[t], e[p].d), vcvtq_f32_s32(s[p][t]));
                }
            }
        };
        if first {
            for b in 0..nb {
                for k in 0..8 {
                    step(b, k, &mut sums[k]);
                }
            }
        } else {
            for k in 0..8 {
                let mut acc = sums[k];
                for b in 0..nb {
                    step(b, k, &mut acc);
                }
                sums[k] = acc;
            }
        }
        for p in 0..P {
            let fold = |t: usize| {
                let a = |k: usize| sums[k][p][t];
                vaddq_f32(
                    vaddq_f32(vaddq_f32(a(0), a(4)), vaddq_f32(a(2), a(6))),
                    vaddq_f32(vaddq_f32(a(1), a(5)), vaddq_f32(a(3), a(7))),
                )
            };
            let (a, b) = (fold(0), fold(1));
            // each vector's four rows together
            vst1q_f32(y.add(2 * p * y_stride), vuzp1q_f32(a, b));
            if 2 * p + 1 < nv {
                vst1q_f32(y.add((2 * p + 1) * y_stride), vuzp2q_f32(a, b));
            }
        }
    }
}

/// q4x4_matmul over any X4 layout: 1-3 vectors by SDOT, 4 rows a pass with one row per lane. For each (row, vector) the
/// float steps are those of the single-vector rows (d_w * g.d fused onto the sub-block's own accumulator block after
/// block, then ((0+4) + (2+6)) + ((1+5) + (3+7))), so the bits are the same as q8_0_dot_rows / q4_0_dot_rows. The
/// outputs go to y[v * y_stride + r].
///
/// # Safety
/// FEAT_DotProd; w holds rows / 4 laid-out quads of x.len() / nv blocks; rows is a multiple of 4; 1 <= nv <= 3; y is
/// valid for writes at v * y_stride + r, and nothing else touches those elements during the call.
#[target_feature(enable = "dotprod")]
pub unsafe fn x4_matmul<B: X4>(w: &[u8], rows: usize, x: &[Groups32], nv: usize, y: *mut f32, y_stride: usize) {
    let nb = x.len() / nv;
    let quad = nb * 8 * B::GROUP;
    assert!(rows.is_multiple_of(4) && (1..=3).contains(&nv) && x.len() == nv * nb && w.len() >= rows / 4 * quad);
    // SAFETY: within this function's contract (its # Safety section above)
    unsafe {
        match nv {
            1 => x4_pass::<B, 1>(w, rows, x, nb, y, y_stride),
            2 => x4_pass::<B, 2>(w, rows, x, nb, y, y_stride),
            _ => x4_pass::<B, 3>(w, rows, x, nb, y, y_stride),
        }
    }
}

#[inline]
#[target_feature(enable = "dotprod")]
///
/// # Safety
/// The CPU has FEAT_DotProd; w holds rows / 4 quads of B's layout for nb blocks; x holds NV vectors of nb groups; y is
/// valid for writes at v * y_stride + r for every v < NV and r < rows.
unsafe fn x4_pass<B: X4, const NV: usize>(
    w: &[u8],
    rows: usize,
    x: &[Groups32],
    nb: usize,
    y: *mut f32,
    y_stride: usize,
) {
    let quad = nb * 8 * B::GROUP;
    // SAFETY: within this function's contract (its # Safety section above)
    unsafe {
        for r0 in (0..rows).step_by(4) {
            let base = w.as_ptr().add(r0 / 4 * quad);
            let mut acc = [[vdupq_n_f32(0.0); 8]; NV];
            for b in 0..nb {
                for k in 0..8 {
                    let g = base.add((b * 8 + k) * B::GROUP);
                    let dw = fcvtl(vld1_u16(g as *const u16));
                    let [a0, a1, a2, a3] = B::ops(g, 0);
                    let [c0, c1, c2, c3] = B::ops(g, 1);
                    for v in 0..NV {
                        let xb = x.get_unchecked(v * nb + b);
                        let a = xb.qs.as_ptr().add(32 * k);
                        let dup = |o: usize| vreinterpretq_s8_s64(vld1q_dup_s64(a.add(o) as *const i64));
                        let (x0, x1, x2, x3) = (dup(0), dup(8), dup(16), dup(24));
                        let s = sdot(sdot(sdot(sdot(vdupq_n_s32(0), a0, x0), a1, x1), a2, x2), a3, x3);
                        let t = sdot(sdot(sdot(sdot(vdupq_n_s32(0), c0, x0), c1, x1), c2, x2), c3, x3);
                        let mut iv = vpaddq_s32(s, t);
                        if B::BIAS {
                            iv = vsubq_s32(iv, vdupq_n_s32(8 * xb.sums[k] as i32));
                        }
                        acc[v][k] = vfmaq_f32(acc[v][k], vmulq_n_f32(dw, xb.d[k]), vcvtq_f32_s32(iv));
                    }
                }
            }
            for (v, a) in acc.iter().enumerate() {
                let r = vaddq_f32(
                    vaddq_f32(vaddq_f32(a[0], a[4]), vaddq_f32(a[2], a[6])),
                    vaddq_f32(vaddq_f32(a[1], a[5]), vaddq_f32(a[3], a[7])),
                );
                vst1q_f32(y.add(v * y_stride + r0), r);
            }
        }
    }
}

/// gemm_mmla_packed with the packing done here (for one call over these vectors; for many calls, pack once instead).
///
/// # Safety
/// As for gemm_mmla_packed; x holds nv * nb blocks.
#[target_feature(enable = "i8mm")]
pub unsafe fn gemm_mmla<B: MmlaBlock>(
    w: &[u8],
    row_bytes: usize,
    rows: usize,
    x: &[Groups32],
    nv: usize,
    y: *mut f32,
    y_stride: usize,
) {
    let nb = x.len() / nv;
    let mut pk = vec![Packed::default(); pack_len(nv, nb)];
    mmla_pack(x, nv, &mut pk);
    // SAFETY: within this function's contract (its # Safety section above)
    unsafe { gemm_mmla_packed::<B>(w, row_bytes, rows, &pk, nv, nb, y, y_stride) }
}

/// One row of Q4_0 against one vector.
///
/// # Safety
/// The CPU must have FEAT_DotProd, and w must hold x.len() * 8 Q4_0 blocks.
#[target_feature(enable = "dotprod")]
pub unsafe fn q4_0_dot(w: &[u8], x: &[Groups32]) -> f32 {
    let nb = x.len();
    assert!(w.len() >= nb * 8 * Q4_0_BLOCK);
    // SAFETY: within this function's contract (its # Safety section above)
    unsafe {
        let mut acc0 = vdupq_n_f32(0.0);
        let mut acc1 = vdupq_n_f32(0.0);
        let m15 = vdupq_n_u8(15);
        for (b, xb) in x.iter().enumerate() {
            let wb = w.as_ptr().add(b * 8 * Q4_0_BLOCK);
            let mut s = [vdupq_n_s32(0); 8];
            for k in 0..8 {
                let q = vld1q_u8(wb.add(k * Q4_0_BLOCK + 2));
                let w0 = vreinterpretq_s8_u8(vandq_u8(q, m15));
                let w1 = vreinterpretq_s8_u8(vshrq_n_u8(q, 4));
                let a = xb.qs.as_ptr().add(32 * k);
                let t = sdot(vdupq_n_s32(0), w0, vld1q_s8(a));
                s[k] = sdot(t, w1, vld1q_s8(a.add(16)));
            }
            let mut lo = vpaddq_s32(vpaddq_s32(s[0], s[1]), vpaddq_s32(s[2], s[3]));
            let mut hi = vpaddq_s32(vpaddq_s32(s[4], s[5]), vpaddq_s32(s[6], s[7]));
            let bs = vld1q_s16(xb.sums.as_ptr());
            lo = vsubq_s32(lo, vshll_n_s16::<3>(vget_low_s16(bs)));
            hi = vsubq_s32(hi, vshll_high_n_s16::<3>(bs));
            let d = |k: usize| f16_to_f32(u16::from_le_bytes([*wb.add(k * Q4_0_BLOCK), *wb.add(k * Q4_0_BLOCK + 1)]));
            let h0 = [d(0), d(1), d(2), d(3)];
            let h1 = [d(4), d(5), d(6), d(7)];
            let sc0 = vmulq_f32(vld1q_f32(h0.as_ptr()), vld1q_f32(xb.d.as_ptr()));
            let sc1 = vmulq_f32(vld1q_f32(h1.as_ptr()), vld1q_f32(xb.d.as_ptr().add(4)));
            acc0 = vfmaq_f32(acc0, sc0, vcvtq_f32_s32(lo));
            acc1 = vfmaq_f32(acc1, sc1, vcvtq_f32_s32(hi));
        }
        let s = vaddq_f32(acc0, acc1);
        let t = vadd_f32(vget_low_f32(s), vget_high_f32(s));
        vget_lane_f32::<0>(t) + vget_lane_f32::<1>(t)
    }
}

/// Rows of Q4_0 against ONE vector (single-token decode), 2 rows a pass side by side. Each sub-block's activations are
/// loaded once for both rows, the bias (8 x the activations' sums) and g.d once per block, and each row's 8 fp16 scales
/// are put together in general registers and widened whole (FCVTL, exact, as f16_to_f32). Each row's float steps are
/// q4_0_dot's (d_w * g.d into lane k of acc0 / acc1, fused block after block, then ((0+4) + (2+6)) + ((1+5) + (3+7))),
/// so the bits are the same as q4_0_dot. The outputs go to y[r] for r < rows, and an odd last row goes through
/// q4_0_dot. Two rows and not four, and no software prefetch: 4 rows a pass read 4 streams per core, more than the
/// hardware prefetcher follows on long rows (q4_0_dot_rows_var has both options).
///
/// # Safety
/// FEAT_DotProd. (w holds rows * row_bytes, row_bytes >= x.len() * 8 * Q4_0_BLOCK and y >= rows: all asserted.)
#[target_feature(enable = "dotprod")]
pub unsafe fn q4_0_dot_rows(w: &[u8], row_bytes: usize, rows: usize, x: &[Groups32], y: &mut [f32]) {
    // SAFETY: within this function's contract (its # Safety section above)
    unsafe { q4_0_dot_rows_var(w, row_bytes, rows, x, y, 2, 0) }
}

/// q4_0_dot_rows with r rows a pass (2 or 4) and prefetch option pf (0: none, 1: each row's next-pass bytes into L1, 2:
/// into L2). For kernel benchmarks.
///
/// # Safety
/// As for q4_0_dot_rows.
#[doc(hidden)]
#[target_feature(enable = "dotprod")]
pub unsafe fn q4_0_dot_rows_var(
    w: &[u8],
    row_bytes: usize,
    rows: usize,
    x: &[Groups32],
    y: &mut [f32],
    r: usize,
    pf: usize,
) {
    assert!(row_bytes >= x.len() * 8 * Q4_0_BLOCK && w.len() >= rows * row_bytes && y.len() >= rows);
    assert!(r == 1 || r == 2 || r == 4);
    let rr = rows / r * r;
    // SAFETY: within this function's contract (its # Safety section above)
    unsafe {
        for r0 in (0..rr).step_by(r) {
            let (wp, yp) = (w.as_ptr().add(r0 * row_bytes), y.as_mut_ptr().add(r0));
            match r {
                1 => q4_0_dotr::<1>(wp, row_bytes, x, yp, pf),
                2 => q4_0_dotr::<2>(wp, row_bytes, x, yp, pf),
                _ => q4_0_dotr::<4>(wp, row_bytes, x, yp, pf),
            }
        }
    }
    for r in rr..rows {
        // SAFETY: within this function's contract (its # Safety section above)
        y[r] = unsafe { q4_0_dot(&w[r * row_bytes..], x) };
    }
}

/// The 8 fp16 scales of one row's block of 256 (18 bytes apart), widened into lanes k = 0-3 and 4-7. Each group of 4 is
/// put together in a general register and moved over whole, because lane loads (LD1 {v.h}[i]) are slower than plain
/// ones.
#[inline]
///
/// # Safety
/// p points at 8 whole Q4_0 blocks in a row (8 x 18 bytes); the fp16 scale at the start of each is read.
pub(crate) unsafe fn q4_0_scales(p: *const u8) -> (float32x4_t, float32x4_t) {
    // SAFETY: within this function's contract (its # Safety section above)
    unsafe {
        let h = |k: usize| core::ptr::read_unaligned(p.add(k * Q4_0_BLOCK) as *const u16) as u64;
        let w4 = |k: usize| h(k) | h(k + 1) << 16 | h(k + 2) << 32 | h(k + 3) << 48;
        (fcvtl_x(w4(0)), fcvtl_x(w4(4)))
    }
}

/// FCVTL of 4 fp16 values (raw bits) packed in a general register.
///
/// # Safety
/// None beyond its arguments: it works on registers only (unsafe for the intrinsics it calls).
#[inline]
unsafe fn fcvtl_x(h: u64) -> float32x4_t {
    let o: float32x4_t;
    // SAFETY: registers only, on the CPU features this function requires
    unsafe {
        asm!("fmov {o:d}, {h}", "fcvtl {o:v}.4s, {o:v}.4h", h = in(reg) h, o = out(vreg) o,
            options(pure, nomem, nostack));
    }
    o
}

/// Rows of Q4_0 against ONE vector, a row at a time: for each block, the eight sub-blocks' sums first, then reduced 4
/// by 4, less the bias, and scaled. These are the same steps as q4_0_dot, so the bits are the same.
///
/// # Safety
/// FEAT_DotProd. (w holds rows * row_bytes, row_bytes >= x.len() * 8 * Q4_0_BLOCK and y >= rows: all asserted.)
#[target_feature(enable = "dotprod")]
pub unsafe fn q4_0_dot_rows1(w: &[u8], row_bytes: usize, rows: usize, x: &[Groups32], y: &mut [f32]) {
    assert!(row_bytes >= x.len() * 8 * Q4_0_BLOCK && w.len() >= rows * row_bytes && y.len() >= rows);
    // SAFETY: within this function's contract (its # Safety section above)
    unsafe {
        let m15 = vdupq_n_u8(15);
        for (r, yr) in y[..rows].iter_mut().enumerate() {
            let wr = w.as_ptr().add(r * row_bytes);
            let (mut acc0, mut acc1) = (vdupq_n_f32(0.0), vdupq_n_f32(0.0));
            for (b, xb) in x.iter().enumerate() {
                let wb = wr.add(b * 8 * Q4_0_BLOCK);
                let mut s = [vdupq_n_s32(0); 8];
                for (k, sk) in s.iter_mut().enumerate() {
                    let q = vld1q_u8(wb.add(k * Q4_0_BLOCK + 2));
                    let a = xb.qs.as_ptr().add(32 * k);
                    let t = sdot(vdupq_n_s32(0), vreinterpretq_s8_u8(vandq_u8(q, m15)), vld1q_s8(a));
                    *sk = sdot(t, vreinterpretq_s8_u8(vshrq_n_u8::<4>(q)), vld1q_s8(a.add(16)));
                }
                let lo = vpaddq_s32(vpaddq_s32(s[0], s[1]), vpaddq_s32(s[2], s[3]));
                let hi = vpaddq_s32(vpaddq_s32(s[4], s[5]), vpaddq_s32(s[6], s[7]));
                let bs = vld1q_s16(xb.sums.as_ptr());
                let lo = vsubq_s32(lo, vshll_n_s16::<3>(vget_low_s16(bs)));
                let hi = vsubq_s32(hi, vshll_high_n_s16::<3>(bs));
                let (d0, d1) = q4_0_scales(wb);
                let sc0 = vmulq_f32(d0, vld1q_f32(xb.d.as_ptr()));
                let sc1 = vmulq_f32(d1, vld1q_f32(xb.d.as_ptr().add(4)));
                acc0 = vfmaq_f32(acc0, sc0, vcvtq_f32_s32(lo));
                acc1 = vfmaq_f32(acc1, sc1, vcvtq_f32_s32(hi));
            }
            *yr = hsum4x2(acc0, acc1);
        }
    }
}

/// q4_0_dot_rows' pass: R rows (at w, w + row_bytes, ...) into y[0..R]. With R = 4, the four rows' last sums are added
/// up transposed, so the final adds across rows happen in lanes.
#[inline]
#[target_feature(enable = "dotprod")]
///
/// # Safety
/// The CPU has FEAT_DotProd; w points at R rows row_bytes apart, each holding x.len() * 8 Q4_0 blocks; y is valid for
/// writes of R values. (pf is a prefetch distance: prefetches are hints, never faults.)
unsafe fn q4_0_dotr<const R: usize>(w: *const u8, row_bytes: usize, x: &[Groups32], y: *mut f32, pf: usize) {
    // SAFETY: within this function's contract (its # Safety section above)
    unsafe {
        let m15 = vdupq_n_u8(15);
        let mut acc0 = [vdupq_n_f32(0.0); R];
        let mut acc1 = [vdupq_n_f32(0.0); R];
        for (b, xb) in x.iter().enumerate() {
            let wb = |i: usize| w.add(i * row_bytes + b * 8 * Q4_0_BLOCK);
            if pf == 1 || pf == 2 {
                // each row's row for the next pass (R rows on), this block's 144 bytes
                for i in 0..R {
                    let p = wb(i).wrapping_add(R * row_bytes);
                    for l in 0..3 {
                        if pf == 1 {
                            asm!("prfm pldl1keep, [{p}]", p = in(reg) p.wrapping_add(64 * l),
                                options(nostack, readonly, preserves_flags));
                        } else {
                            asm!("prfm pldl2keep, [{p}]", p = in(reg) p.wrapping_add(64 * l),
                                options(nostack, readonly, preserves_flags));
                        }
                    }
                }
            }
            let bs = vld1q_s16(xb.sums.as_ptr());
            let bias = [vshll_n_s16::<3>(vget_low_s16(bs)), vshll_high_n_s16::<3>(bs)];
            let dx = [vld1q_f32(xb.d.as_ptr()), vld1q_f32(xb.d.as_ptr().add(4))];
            let mut dw = [[vdupq_n_f32(0.0); 2]; R];
            for (i, d) in dw.iter_mut().enumerate() {
                let (d0, d1) = q4_0_scales(wb(i));
                *d = [d0, d1];
            }
            // sub-blocks 0-3 go into acc0 and 4-7 into acc1, with each row's four sums pairwise-added into lanes. This
            // is a macro rather than a loop over the halves, because the compiler kept that loop, and the accumulators
            // in memory
            macro_rules! half {
                ($h:literal, $acc:ident) => {{
                    let mut p = [[vdupq_n_s32(0); 2]; R];
                    for j in 0..2 {
                        let mut s = [[vdupq_n_s32(0); 2]; R];
                        for e in 0..2 {
                            let k = 4 * $h + 2 * j + e;
                            let a = xb.qs.as_ptr().add(32 * k);
                            let (a0, a1) = (vld1q_s8(a), vld1q_s8(a.add(16)));
                            for i in 0..R {
                                let q = vld1q_u8(wb(i).add(k * Q4_0_BLOCK + 2));
                                let t = sdot(vdupq_n_s32(0), vreinterpretq_s8_u8(vandq_u8(q, m15)), a0);
                                s[i][e] = sdot(t, vreinterpretq_s8_u8(vshrq_n_u8::<4>(q)), a1);
                            }
                        }
                        for i in 0..R {
                            p[i][j] = vpaddq_s32(s[i][0], s[i][1]);
                        }
                    }
                    for i in 0..R {
                        let v = vsubq_s32(vpaddq_s32(p[i][0], p[i][1]), bias[$h]);
                        $acc[i] = vfmaq_f32($acc[i], vmulq_f32(dw[i][$h], dx[$h]), vcvtq_f32_s32(v));
                    }
                }};
            }
            half!(0, acc0);
            half!(1, acc1);
        }
        if R == 4 {
            // row i's lanes l: s_i[l] = acc0 + acc1. Transposed, lane i of c[l] is s_i[l], and each row's (s[0] +
            // s[2]) + (s[1] + s[3]) is q4_0_dot's last two adds, done lane by lane
            let s: [float32x4_t; 4] = core::array::from_fn(|i| vaddq_f32(acc0[i], acc1[i]));
            let c = tr4(s.map(|v| vreinterpretq_s8_f32(v))).map(|v| vreinterpretq_f32_s8(v));
            vst1q_f32(y, vaddq_f32(vaddq_f32(c[0], c[2]), vaddq_f32(c[1], c[3])));
        } else {
            for i in 0..R {
                *y.add(i) = hsum4x2(acc0[i], acc1[i]);
            }
        }
    }
}

/// Q8_0's block: an fp16 scale and 32 signed bytes.
pub const Q8_0_BLOCK: usize = 34;

/// Rows of Q8_0 against ONE vector (single-token decode: Qwen's attention k and v, the DeltaNet output and the shared
/// experts), 2 rows a pass sharing each sub-block's activations. For each row and block of 256, lane k is sub-block k:
/// the exact sum of weight x activation, then acc[k] = fma(d_w[k] x g.d[k], sum, acc[k]), and fold8 at the end. This is
/// q4_0_dot_rows' order without the nibbles or the 8 x sum bias, which is ggml's Q8_0 order, so the bits are the same
/// as the reference (parity test). The outputs go to y[r] for r < rows, and an odd last row runs alone.
///
/// # Safety
/// FEAT_DotProd. (w holds rows * row_bytes, row_bytes >= x.len() * 8 * 34 and y >= rows: all asserted.)
#[target_feature(enable = "dotprod")]
pub unsafe fn q8_0_dot_rows(w: &[u8], row_bytes: usize, rows: usize, x: &[Groups32], y: &mut [f32]) {
    assert!(row_bytes >= x.len() * 8 * Q8_0_BLOCK && w.len() >= rows * row_bytes && y.len() >= rows);
    let rr = rows / 2 * 2;
    // SAFETY: within this function's contract (its # Safety section above)
    unsafe {
        for r0 in (0..rr).step_by(2) {
            q8_0_dotr::<2>(w.as_ptr().add(r0 * row_bytes), row_bytes, x, y.as_mut_ptr().add(r0));
        }
        for i in rr..rows {
            q8_0_dotr::<1>(w.as_ptr().add(i * row_bytes), row_bytes, x, y.as_mut_ptr().add(i));
        }
    }
}

/// q8_0_dot_rows' pass: R rows (at w, w + row_bytes, ..) into y[0..R].
#[inline]
#[target_feature(enable = "dotprod")]
///
/// # Safety
/// The CPU has FEAT_DotProd; w points at R rows row_bytes apart, each holding x.len() * 8 Q8_0 blocks; y is valid for
/// writes of R values.
unsafe fn q8_0_dotr<const R: usize>(w: *const u8, row_bytes: usize, x: &[Groups32], y: *mut f32) {
    // SAFETY: within this function's contract (its # Safety section above)
    unsafe {
        let mut acc0 = [vdupq_n_f32(0.0); R];
        let mut acc1 = [vdupq_n_f32(0.0); R];
        for (b, xb) in x.iter().enumerate() {
            let wb = |i: usize| w.add(i * row_bytes + b * 8 * Q8_0_BLOCK);
            let dx = [vld1q_f32(xb.d.as_ptr()), vld1q_f32(xb.d.as_ptr().add(4))];
            let mut dw = [[vdupq_n_f32(0.0); 2]; R];
            for (i, d) in dw.iter_mut().enumerate() {
                let h = |k: usize| core::ptr::read_unaligned(wb(i).add(k * Q8_0_BLOCK) as *const u16) as u64;
                let w4 = |k: usize| h(k) | h(k + 1) << 16 | h(k + 2) << 32 | h(k + 3) << 48;
                *d = [fcvtl_x(w4(0)), fcvtl_x(w4(4))];
            }
            macro_rules! half {
                ($h:literal, $acc:ident) => {{
                    let mut p = [[vdupq_n_s32(0); 2]; R];
                    for j in 0..2 {
                        let mut s = [[vdupq_n_s32(0); 2]; R];
                        for e in 0..2 {
                            let k = 4 * $h + 2 * j + e;
                            let a = xb.qs.as_ptr().add(32 * k);
                            let (a0, a1) = (vld1q_s8(a), vld1q_s8(a.add(16)));
                            for i in 0..R {
                                let q = wb(i).add(k * Q8_0_BLOCK + 2) as *const i8;
                                let t = sdot(vdupq_n_s32(0), vld1q_s8(q), a0);
                                s[i][e] = sdot(t, vld1q_s8(q.add(16)), a1);
                            }
                        }
                        for i in 0..R {
                            p[i][j] = vpaddq_s32(s[i][0], s[i][1]);
                        }
                    }
                    for i in 0..R {
                        let v = vpaddq_s32(p[i][0], p[i][1]);
                        $acc[i] = vfmaq_f32($acc[i], vmulq_f32(dw[i][$h], dx[$h]), vcvtq_f32_s32(v));
                    }
                }};
            }
            half!(0, acc0);
            half!(1, acc1);
        }
        for i in 0..R {
            *y.add(i) = hsum4x2(acc0[i], acc1[i]);
        }
    }
}

/// Q4_1's block: fp16 d, fp16 m and 16 bytes of nibbles (weights 0-15 in the low nibbles, 16-31 in the high), with w =
/// d x q + m.
pub const Q4_1_BLOCK: usize = 20;

/// Rows of Q4_1 against ONE vector (Qwen 3.6's expert down matrices), 2 rows a pass. For each block of 256 and block
/// position k: a[k] = fma(d[k] x g.d[k], the exact sum of q x a, a[k]) and m[k] = fma(m[k] x g.d[k], the activations'
/// sum, m[k]); the result is fold8(a) + fold8(m). The bits are the same as the reference (parity test). The outputs go
/// to y[r] for r < rows.
///
/// # Safety
/// FEAT_DotProd. (w holds rows * row_bytes, row_bytes >= x.len() * 8 * 20 and y >= rows: all asserted.)
#[target_feature(enable = "dotprod")]
pub unsafe fn q4_1_dot_rows(w: &[u8], row_bytes: usize, rows: usize, x: &[Groups32], y: &mut [f32]) {
    assert!(row_bytes >= x.len() * 8 * Q4_1_BLOCK && w.len() >= rows * row_bytes && y.len() >= rows);
    let rr = rows / 2 * 2;
    // SAFETY: within this function's contract (its # Safety section above)
    unsafe {
        for r0 in (0..rr).step_by(2) {
            q4_1_dotr::<1>(w.as_ptr().add(r0 * row_bytes), row_bytes, x, y.as_mut_ptr().add(r0));
            q4_1_dotr::<1>(w.as_ptr().add((r0 + 1) * row_bytes), row_bytes, x, y.as_mut_ptr().add(r0 + 1));
        }
        for i in rr..rows {
            q4_1_dotr::<1>(w.as_ptr().add(i * row_bytes), row_bytes, x, y.as_mut_ptr().add(i));
        }
    }
}

/// q4_1_dot_rows' pass: R rows (at w, w + row_bytes, ..) into y[0..R].
#[inline]
#[target_feature(enable = "dotprod")]
///
/// # Safety
/// The CPU has FEAT_DotProd; w points at R rows row_bytes apart, each holding x.len() * 8 Q4_1 blocks; y is valid for
/// writes of R values.
unsafe fn q4_1_dotr<const R: usize>(w: *const u8, row_bytes: usize, x: &[Groups32], y: *mut f32) {
    // SAFETY: within this function's contract (its # Safety section above)
    unsafe {
        let m15 = vdupq_n_u8(15);
        let (mut a0, mut a1) = ([vdupq_n_f32(0.0); R], [vdupq_n_f32(0.0); R]);
        let (mut e0, mut e1) = ([vdupq_n_f32(0.0); R], [vdupq_n_f32(0.0); R]);
        for (b, xb) in x.iter().enumerate() {
            let wb = |i: usize| w.add(i * row_bytes + b * 8 * Q4_1_BLOCK);
            let dx = [vld1q_f32(xb.d.as_ptr()), vld1q_f32(xb.d.as_ptr().add(4))];
            // the activations' sums for each block position (exact), as s16 and then widened
            let s = vld1q_s16(xb.sums.as_ptr());
            let sf = [vcvtq_f32_s32(vmovl_s16(vget_low_s16(s))), vcvtq_f32_s32(vmovl_high_s16(s))];
            for i in 0..R {
                let h =
                    |o: usize, k: usize| core::ptr::read_unaligned(wb(i).add(k * Q4_1_BLOCK + o) as *const u16) as u64;
                let w4 = |o: usize, k: usize| h(o, k) | h(o, k + 1) << 16 | h(o, k + 2) << 32 | h(o, k + 3) << 48;
                let (d0, d1) = (fcvtl_x(w4(0, 0)), fcvtl_x(w4(0, 4)));
                let (n0, n1) = (fcvtl_x(w4(2, 0)), fcvtl_x(w4(2, 4)));
                let mut sums = [vdupq_n_s32(0); 8];
                for (k, sk) in sums.iter_mut().enumerate() {
                    let q = vld1q_u8(wb(i).add(k * Q4_1_BLOCK + 4));
                    let a = xb.qs.as_ptr().add(32 * k);
                    let t = sdot(vdupq_n_s32(0), vreinterpretq_s8_u8(vandq_u8(q, m15)), vld1q_s8(a));
                    *sk = sdot(t, vreinterpretq_s8_u8(vshrq_n_u8::<4>(q)), vld1q_s8(a.add(16)));
                }
                let lo = vpaddq_s32(vpaddq_s32(sums[0], sums[1]), vpaddq_s32(sums[2], sums[3]));
                let hi = vpaddq_s32(vpaddq_s32(sums[4], sums[5]), vpaddq_s32(sums[6], sums[7]));
                a0[i] = vfmaq_f32(a0[i], vmulq_f32(d0, dx[0]), vcvtq_f32_s32(lo));
                a1[i] = vfmaq_f32(a1[i], vmulq_f32(d1, dx[1]), vcvtq_f32_s32(hi));
                e0[i] = vfmaq_f32(e0[i], vmulq_f32(n0, dx[0]), sf[0]);
                e1[i] = vfmaq_f32(e1[i], vmulq_f32(n1, dx[1]), sf[1]);
            }
        }
        for i in 0..R {
            *y.add(i) = hsum4x2(a0[i], a1[i]) + hsum4x2(e0[i], e1[i]);
        }
    }
}

/// Rows of Q4_1 against nv vectors (x is nv x nb blocks, and vector v's outputs go to y[v * y_stride + r]). Each row's
/// nibbles are unpacked once per half block and used for up to 4 vectors. Each vector goes through the steps of
/// q4_1_dot_rows, so the bits are the same (parity test).
///
/// # Safety
/// FEAT_DotProd; y[v * y_stride + r] must be writable for v < nv and r < rows. (The sizes are asserted.)
#[target_feature(enable = "dotprod")]
pub unsafe fn q4_1_matmul(
    w: &[u8],
    row_bytes: usize,
    rows: usize,
    x: &[Groups32],
    nv: usize,
    y: *mut f32,
    y_stride: usize,
) {
    // SAFETY: within this function's contract (its # Safety section above)
    unsafe { dm_matmul(false, w, row_bytes, rows, x, nv, y, y_stride) }
}

/// Q5_1's block: fp16 d, fp16 m, 32 fifth bits (qh, where bit l belongs to weight l) and 16 bytes of nibbles, with w =
/// d x q + m.
pub const Q5_1_BLOCK: usize = 24;

/// Rows of Q4_1 (five = false) or Q5_1 (five = true) against nv vectors, as q4_1_matmul does. For Q5_1 the fifth
/// bits are put over the nibbles first; the steps after that are the same, and so are the bits (parity test).
///
/// # Safety
/// FEAT_DotProd; y[v * y_stride + r] must be writable for v < nv and r < rows. (The sizes are asserted.)
#[target_feature(enable = "dotprod")]
pub unsafe fn dm_matmul(
    five: bool,
    w: &[u8],
    row_bytes: usize,
    rows: usize,
    x: &[Groups32],
    nv: usize,
    y: *mut f32,
    y_stride: usize,
) {
    let nb = x.len() / nv.max(1);
    let bs = if five { Q5_1_BLOCK } else { Q4_1_BLOCK };
    assert!(nv >= 1 && x.len() == nv * nb && row_bytes >= nb * 8 * bs && w.len() >= rows * row_bytes);
    // SAFETY: within this function's contract (its # Safety section above)
    unsafe {
        for r in 0..rows {
            let wr = w.as_ptr().add(r * row_bytes);
            let mut v0 = 0;
            while v0 < nv {
                let (xs, yr) = (x.as_ptr().add(v0 * nb), y.add(v0 * y_stride + r));
                macro_rules! go {
                    ($n:literal) => {
                        if five {
                            q4_1_dotv::<$n, true>(wr, xs, nb, yr, y_stride)
                        } else {
                            q4_1_dotv::<$n, false>(wr, xs, nb, yr, y_stride)
                        }
                    };
                }
                match nv - v0 {
                    1 => go!(1),
                    2 => go!(2),
                    3 => go!(3),
                    _ => go!(4),
                }
                v0 += 4;
            }
        }
    }
}

/// q4_1_matmul' pass: one row (w) against NV vectors (x, nb blocks each) into y[v * y_stride].
#[inline]
#[target_feature(enable = "dotprod")]
///
/// # Safety
/// The CPU has FEAT_DotProd; w points at one row of nb * 8 Q4_1 blocks (Q5_1 with FIVE); x at NV vectors of nb groups,
/// one after another; y is valid for writes at v * y_stride for every v < NV.
unsafe fn q4_1_dotv<const NV: usize, const FIVE: bool>(
    w: *const u8,
    x: *const Groups32,
    nb: usize,
    y: *mut f32,
    y_stride: usize,
) {
    // SAFETY: within this function's contract (its # Safety section above)
    unsafe {
        let m15 = vdupq_n_u8(15);
        let bs = if FIVE { Q5_1_BLOCK } else { Q4_1_BLOCK };
        // Q5_1: byte l of a register takes byte l / 8 of qh's two (bytes 0 and 1 for weights 0-15, bytes 2 and 3 for
        // 16-31) and tests bit l % 8
        const SPREAD: [u8; 16] = [0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1];
        const BIT: [u8; 16] = [1, 2, 4, 8, 16, 32, 64, 128, 1, 2, 4, 8, 16, 32, 64, 128];
        let (sp, bit, fifth) = (vld1q_u8(SPREAD.as_ptr()), vld1q_u8(BIT.as_ptr()), vdupq_n_u8(16));
        let mut a = [[vdupq_n_f32(0.0); 2]; NV];
        let mut e = [[vdupq_n_f32(0.0); 2]; NV];
        for b in 0..nb {
            let wb = w.add(b * 8 * bs);
            let h = |o: usize, k: usize| core::ptr::read_unaligned(wb.add(k * bs + o) as *const u16) as u64;
            let w4 = |o: usize, k: usize| h(o, k) | h(o, k + 1) << 16 | h(o, k + 2) << 32 | h(o, k + 3) << 48;
            let d = [fcvtl_x(w4(0, 0)), fcvtl_x(w4(0, 4))];
            let m = [fcvtl_x(w4(2, 0)), fcvtl_x(w4(2, 4))];
            for hf in 0..2 {
                let mut lo = [vdupq_n_s8(0); 4];
                let mut hi = [vdupq_n_s8(0); 4];
                for j in 0..4 {
                    let blk = wb.add((4 * hf + j) * bs);
                    let q = vld1q_u8(blk.add(if FIVE { 8 } else { 4 }));
                    let (mut l, mut u) = (vandq_u8(q, m15), vshrq_n_u8::<4>(q));
                    if FIVE {
                        let qh = vreinterpretq_u8_u32(vdupq_n_u32(core::ptr::read_unaligned(blk.add(4) as *const u32)));
                        let fl = vandq_u8(vtstq_u8(vqtbl1q_u8(qh, sp), bit), fifth);
                        let fu = vandq_u8(vtstq_u8(vqtbl1q_u8(qh, vaddq_u8(sp, vdupq_n_u8(2))), bit), fifth);
                        l = vorrq_u8(l, fl);
                        u = vorrq_u8(u, fu);
                    }
                    lo[j] = vreinterpretq_s8_u8(l);
                    hi[j] = vreinterpretq_s8_u8(u);
                }
                for v in 0..NV {
                    let xb = &*x.add(v * nb + b);
                    let mut s = [vdupq_n_s32(0); 4];
                    for (j, sj) in s.iter_mut().enumerate() {
                        let p = xb.qs.as_ptr().add(32 * (4 * hf + j));
                        let t = sdot(vdupq_n_s32(0), lo[j], vld1q_s8(p));
                        *sj = sdot(t, hi[j], vld1q_s8(p.add(16)));
                    }
                    let sum = vpaddq_s32(vpaddq_s32(s[0], s[1]), vpaddq_s32(s[2], s[3]));
                    let dx = vld1q_f32(xb.d.as_ptr().add(4 * hf));
                    // the activations' sums for each block position (exact integers)
                    let sf = vcvtq_f32_s32(vmovl_s16(vld1_s16(xb.sums.as_ptr().add(4 * hf))));
                    a[v][hf] = vfmaq_f32(a[v][hf], vmulq_f32(d[hf], dx), vcvtq_f32_s32(sum));
                    e[v][hf] = vfmaq_f32(e[v][hf], vmulq_f32(m[hf], dx), sf);
                }
            }
        }
        for v in 0..NV {
            *y.add(v * y_stride) = hsum4x2(a[v][0], a[v][1]) + hsum4x2(e[v][0], e[v][1]);
        }
    }
}

/// Rows of Q8_0 against nv vectors (as q4_1_matmul): each row's bytes are loaded once per half block for up to 4
/// vectors, and each vector goes through the steps of q8_0_dot_rows, so the bits are the same.
///
/// # Safety
/// FEAT_DotProd; y[v * y_stride + r] must be writable for v < nv and r < rows. (The sizes are asserted.)
#[target_feature(enable = "dotprod")]
pub unsafe fn q8_0_matmul(
    w: &[u8],
    row_bytes: usize,
    rows: usize,
    x: &[Groups32],
    nv: usize,
    y: *mut f32,
    y_stride: usize,
) {
    let nb = x.len() / nv.max(1);
    assert!(nv >= 1 && x.len() == nv * nb && row_bytes >= nb * 8 * Q8_0_BLOCK && w.len() >= rows * row_bytes);
    // SAFETY: within this function's contract (its # Safety section above)
    unsafe {
        for r in 0..rows {
            let wr = w.as_ptr().add(r * row_bytes);
            let mut v0 = 0;
            while v0 < nv {
                let (xs, yr) = (x.as_ptr().add(v0 * nb), y.add(v0 * y_stride + r));
                match nv - v0 {
                    1 => q8_0_dotv::<1>(wr, xs, nb, yr, y_stride),
                    2 => q8_0_dotv::<2>(wr, xs, nb, yr, y_stride),
                    3 => q8_0_dotv::<3>(wr, xs, nb, yr, y_stride),
                    _ => q8_0_dotv::<4>(wr, xs, nb, yr, y_stride),
                }
                v0 += 4;
            }
        }
    }
}

/// q8_0_matmul' pass: one row (w) against NV vectors (x, nb blocks each) into y[v * y_stride].
#[inline]
#[target_feature(enable = "dotprod")]
///
/// # Safety
/// The CPU has FEAT_DotProd; w points at one row of nb * 8 Q8_0 blocks; x at NV vectors of nb groups, one after
/// another; y is valid for writes at v * y_stride for every v < NV.
unsafe fn q8_0_dotv<const NV: usize>(w: *const u8, x: *const Groups32, nb: usize, y: *mut f32, y_stride: usize) {
    // SAFETY: within this function's contract (its # Safety section above)
    unsafe {
        let mut acc = [[vdupq_n_f32(0.0); 2]; NV];
        for b in 0..nb {
            let wb = w.add(b * 8 * Q8_0_BLOCK);
            let h = |k: usize| core::ptr::read_unaligned(wb.add(k * Q8_0_BLOCK) as *const u16) as u64;
            let w4 = |k: usize| h(k) | h(k + 1) << 16 | h(k + 2) << 32 | h(k + 3) << 48;
            let dw = [fcvtl_x(w4(0)), fcvtl_x(w4(4))];
            for hf in 0..2 {
                let mut q = [[vdupq_n_s8(0); 2]; 4];
                for (j, qj) in q.iter_mut().enumerate() {
                    let p = wb.add((4 * hf + j) * Q8_0_BLOCK + 2) as *const i8;
                    *qj = [vld1q_s8(p), vld1q_s8(p.add(16))];
                }
                for v in 0..NV {
                    let xb = &*x.add(v * nb + b);
                    let mut s = [vdupq_n_s32(0); 4];
                    for (j, sj) in s.iter_mut().enumerate() {
                        let p = xb.qs.as_ptr().add(32 * (4 * hf + j));
                        let t = sdot(vdupq_n_s32(0), q[j][0], vld1q_s8(p));
                        *sj = sdot(t, q[j][1], vld1q_s8(p.add(16)));
                    }
                    let sum = vpaddq_s32(vpaddq_s32(s[0], s[1]), vpaddq_s32(s[2], s[3]));
                    let dx = vld1q_f32(xb.d.as_ptr().add(4 * hf));
                    acc[v][hf] = vfmaq_f32(acc[v][hf], vmulq_f32(dw[hf], dx), vcvtq_f32_s32(sum));
                }
            }
        }
        for v in 0..NV {
            *y.add(v * y_stride) = hsum4x2(acc[v][0], acc[v][1]);
        }
    }
}

/// Q5_0's block (ggml): fp16 d, 32 fifth bits (qh, where bit l belongs to weight l) and 16 bytes of nibbles (weights
/// 0-15 low, 16-31 high), with w = d x (q - 16) and q = nibble | fifth bit << 4.
pub const Q5_0_BLOCK: usize = 22;

/// Rows of Q5_0 against nv vectors. Each weight is unpacked to q - 16, an integer in -16..15, which is exactly a Q8_0
/// weight under the same scale; from there on the steps are q8_0_dotv's, so the bits are those of Q8_0 rows holding the
/// same weights (parity test).
///
/// # Safety
/// FEAT_DotProd; y[v * y_stride + r] must be writable for v < nv and r < rows. (The sizes are asserted.)
#[target_feature(enable = "dotprod")]
pub unsafe fn q5_0_matmul(
    w: &[u8],
    row_bytes: usize,
    rows: usize,
    x: &[Groups32],
    nv: usize,
    y: *mut f32,
    y_stride: usize,
) {
    let nb = x.len() / nv.max(1);
    assert!(nv >= 1 && x.len() == nv * nb && row_bytes >= nb * 8 * Q5_0_BLOCK && w.len() >= rows * row_bytes);
    // SAFETY: within this function's contract (its # Safety section above)
    unsafe {
        for r in 0..rows {
            let wr = w.as_ptr().add(r * row_bytes);
            let mut v0 = 0;
            while v0 < nv {
                let (xs, yr) = (x.as_ptr().add(v0 * nb), y.add(v0 * y_stride + r));
                match nv - v0 {
                    1 => q5_0_dotv::<1>(wr, xs, nb, yr, y_stride),
                    2 => q5_0_dotv::<2>(wr, xs, nb, yr, y_stride),
                    3 => q5_0_dotv::<3>(wr, xs, nb, yr, y_stride),
                    _ => q5_0_dotv::<4>(wr, xs, nb, yr, y_stride),
                }
                v0 += 4;
            }
        }
    }
}

/// q5_0_matmul' pass: one row (w) against NV vectors (x, nb blocks each) into y[v * y_stride].
#[inline]
#[target_feature(enable = "dotprod")]
///
/// # Safety
/// The CPU has FEAT_DotProd; w points at one row of nb * 8 Q5_0 blocks; x at NV vectors of nb groups, one after
/// another; y is valid for writes at v * y_stride for every v < NV.
unsafe fn q5_0_dotv<const NV: usize>(w: *const u8, x: *const Groups32, nb: usize, y: *mut f32, y_stride: usize) {
    // SAFETY: within this function's contract (its # Safety section above)
    unsafe {
        let (m15, sixteen) = (vdupq_n_u8(15), vdupq_n_u8(16));
        // byte l of a register takes byte l / 8 of qh's low two (weights 0-15) or high two (16-31), and tests bit l % 8
        const SPREAD: [u8; 16] = [0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1];
        const BIT: [u8; 16] = [1, 2, 4, 8, 16, 32, 64, 128, 1, 2, 4, 8, 16, 32, 64, 128];
        let (sp, bit) = (vld1q_u8(SPREAD.as_ptr()), vld1q_u8(BIT.as_ptr()));
        let sp_hi = vaddq_u8(sp, vdupq_n_u8(2));
        let mut acc = [[vdupq_n_f32(0.0); 2]; NV];
        for b in 0..nb {
            let wb = w.add(b * 8 * Q5_0_BLOCK);
            let h = |k: usize| core::ptr::read_unaligned(wb.add(k * Q5_0_BLOCK) as *const u16) as u64;
            let w4 = |k: usize| h(k) | h(k + 1) << 16 | h(k + 2) << 32 | h(k + 3) << 48;
            let dw = [fcvtl_x(w4(0)), fcvtl_x(w4(4))];
            for hf in 0..2 {
                let mut q = [[vdupq_n_s8(0); 2]; 4];
                for (j, qj) in q.iter_mut().enumerate() {
                    let blk = wb.add((4 * hf + j) * Q5_0_BLOCK);
                    let qh = vreinterpretq_u8_u32(vdupq_n_u32(core::ptr::read_unaligned(blk.add(2) as *const u32)));
                    let ns = vld1q_u8(blk.add(6));
                    let lo = vorrq_u8(vandq_u8(ns, m15), vandq_u8(vtstq_u8(vqtbl1q_u8(qh, sp), bit), sixteen));
                    let hi = vorrq_u8(vshrq_n_u8::<4>(ns), vandq_u8(vtstq_u8(vqtbl1q_u8(qh, sp_hi), bit), sixteen));
                    // q - 16 lies in -16..15, and the wrapped byte is its two's complement
                    *qj = [vreinterpretq_s8_u8(vsubq_u8(lo, sixteen)), vreinterpretq_s8_u8(vsubq_u8(hi, sixteen))];
                }
                for v in 0..NV {
                    let xb = &*x.add(v * nb + b);
                    let mut s = [vdupq_n_s32(0); 4];
                    for (j, sj) in s.iter_mut().enumerate() {
                        let p = xb.qs.as_ptr().add(32 * (4 * hf + j));
                        let t = sdot(vdupq_n_s32(0), q[j][0], vld1q_s8(p));
                        *sj = sdot(t, q[j][1], vld1q_s8(p.add(16)));
                    }
                    let sum = vpaddq_s32(vpaddq_s32(s[0], s[1]), vpaddq_s32(s[2], s[3]));
                    let dx = vld1q_f32(xb.d.as_ptr().add(4 * hf));
                    acc[v][hf] = vfmaq_f32(acc[v][hf], vmulq_f32(dw[hf], dx), vcvtq_f32_s32(sum));
                }
            }
        }
        for v in 0..NV {
            *y.add(v * y_stride) = hsum4x2(acc[v][0], acc[v][1]);
        }
    }
}

/// IQ4_NL's 16 levels (ggml's kvalues_iq4nl).
const IQ4NL_LEVELS: [i8; 16] = [-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113];

/// One row of IQ4_NL (18-byte blocks laid out as Q4_0's: an fp16 scale and 16 bytes of nibbles, weights 0-15 low and
/// 16-31 high) against nb Q8_K blocks. Each block position k has a lane, acc[k] = fma(d_w * g.d[k], dot_k, acc[k]), and
/// the eight are added as ((0+4) + (2+6)) + ((1+5) + (3+7)).
///
/// # Safety
/// FEAT_DotProd; w holds x.len() * 8 blocks.
#[target_feature(enable = "dotprod")]
pub unsafe fn iq4nl_dot(w: &[u8], x: &[Groups32]) -> f32 {
    assert!(w.len() >= x.len() * 8 * Q4_0_BLOCK);
    let mut y = [0f32; 1];
    // SAFETY: within this function's contract (its # Safety section above)
    unsafe { iq4nl_dotr::<1>(w.as_ptr(), 0, x, y.as_mut_ptr()) };
    y[0]
}

/// Rows of IQ4_NL against ONE vector (single-token decode: the experts of ggml-org's Flash Next IQ4_NL), 2 rows a
/// pass sharing each sub-block's activations, with the scales of a block's 8 sub-blocks widened whole. Each row's
/// float steps are iq4nl_dot's, so the bits are the same. The outputs go to y[r] for r < rows, and an odd last row runs
/// alone.
///
/// # Safety
/// FEAT_DotProd. (w holds rows * row_bytes, row_bytes >= x.len() * 8 * 18 and y >= rows: all asserted.)
#[target_feature(enable = "dotprod")]
pub unsafe fn iq4nl_dot_rows(w: &[u8], row_bytes: usize, rows: usize, x: &[Groups32], y: &mut [f32]) {
    assert!(row_bytes >= x.len() * 8 * Q4_0_BLOCK && w.len() >= rows * row_bytes && y.len() >= rows);
    // SAFETY: within this function's contract (its # Safety section above)
    unsafe {
        for r0 in (0..rows / 2 * 2).step_by(2) {
            iq4nl_dotr::<2>(w.as_ptr().add(r0 * row_bytes), row_bytes, x, y.as_mut_ptr().add(r0));
        }
        if !rows.is_multiple_of(2) {
            let i = rows - 1;
            iq4nl_dotr::<1>(w.as_ptr().add(i * row_bytes), row_bytes, x, y.as_mut_ptr().add(i));
        }
    }
}

/// iq4nl_dot_rows' pass: R rows (at w, w + row_bytes, ..) into y[0..R].
#[inline]
#[target_feature(enable = "dotprod")]
///
/// # Safety
/// The CPU has FEAT_DotProd; w points at R rows row_bytes apart, each holding x.len() * 8 IQ4_NL blocks; y is valid for
/// writes of R values.
unsafe fn iq4nl_dotr<const R: usize>(w: *const u8, row_bytes: usize, x: &[Groups32], y: *mut f32) {
    // SAFETY: within this function's contract (its # Safety section above)
    unsafe {
        let m15 = vdupq_n_u8(15);
        let lv = vld1q_s8(IQ4NL_LEVELS.as_ptr());
        let mut acc0 = [vdupq_n_f32(0.0); R];
        let mut acc1 = [vdupq_n_f32(0.0); R];
        for (b, xb) in x.iter().enumerate() {
            let wb = |i: usize| w.add(i * row_bytes + b * 8 * Q4_0_BLOCK);
            let dx = [vld1q_f32(xb.d.as_ptr()), vld1q_f32(xb.d.as_ptr().add(4))];
            let mut dw = [[vdupq_n_f32(0.0); 2]; R];
            for (i, d) in dw.iter_mut().enumerate() {
                let (d0, d1) = q4_0_scales(wb(i));
                *d = [d0, d1];
            }
            macro_rules! half {
                ($h:literal, $acc:ident) => {{
                    let mut p = [[vdupq_n_s32(0); 2]; R];
                    for j in 0..2 {
                        let mut s = [[vdupq_n_s32(0); 2]; R];
                        for e in 0..2 {
                            let k = 4 * $h + 2 * j + e;
                            let a = xb.qs.as_ptr().add(32 * k);
                            let (a0, a1) = (vld1q_s8(a), vld1q_s8(a.add(16)));
                            for i in 0..R {
                                let q = vld1q_u8(wb(i).add(k * Q4_0_BLOCK + 2));
                                let t = sdot(vdupq_n_s32(0), vqtbl1q_s8(lv, vandq_u8(q, m15)), a0);
                                s[i][e] = sdot(t, vqtbl1q_s8(lv, vshrq_n_u8::<4>(q)), a1);
                            }
                        }
                        for i in 0..R {
                            p[i][j] = vpaddq_s32(s[i][0], s[i][1]);
                        }
                    }
                    for i in 0..R {
                        let v = vpaddq_s32(p[i][0], p[i][1]);
                        $acc[i] = vfmaq_f32($acc[i], vmulq_f32(dw[i][$h], dx[$h]), vcvtq_f32_s32(v));
                    }
                }};
            }
            half!(0, acc0);
            half!(1, acc1);
        }
        for i in 0..R {
            *y.add(i) = hsum4x2(acc0[i], acc1[i]);
        }
    }
}

/// Rows of Q4_0 against a few vectors (an MTP verify: 2-3 tokens) by SDOT, using q4_0_dot_rows' scheme with the vectors
/// side by side. Each pass is 2 rows x 2 vectors (an odd vector or row runs by itself); each row's sub-block is
/// unpacked once for both vectors, and each (row, vector) has its own pair of accumulators with q4_0_dot's float steps,
/// so every vector gets the same bits as q4_0_dot. The outputs go to y[v * y_stride + r]. q4_0_matmul_var takes 3 or 4
/// vectors a pass.
///
/// # Safety
/// FEAT_DotProd; y is valid for writes at v * y_stride + r, and nothing else touches those elements during the call. (w
/// holds rows * row_bytes and x holds nv * nb blocks: asserted.)
#[target_feature(enable = "dotprod")]
pub unsafe fn q4_0_matmul(
    w: &[u8],
    row_bytes: usize,
    rows: usize,
    x: &[Groups32],
    nv: usize,
    y: *mut f32,
    y_stride: usize,
) {
    // SAFETY: within this function's contract (its # Safety section above)
    unsafe { q4_0_matmul_var(w, row_bytes, rows, x, nv, y, y_stride, 2, 2) }
}

/// q4_0_matmul with r rows (1 or 2) and up to v vectors (2, 3 or 4) a pass. For kernel benchmarks.
///
/// # Safety
/// As for q4_0_matmul.
#[doc(hidden)]
#[allow(clippy::too_many_arguments)]
#[target_feature(enable = "dotprod")]
pub unsafe fn q4_0_matmul_var(
    w: &[u8],
    row_bytes: usize,
    rows: usize,
    x: &[Groups32],
    nv: usize,
    y: *mut f32,
    y_stride: usize,
    r: usize,
    v: usize,
) {
    let nb = x.len() / nv.max(1);
    assert!(nv > 0 && x.len() == nv * nb && row_bytes >= nb * 8 * Q4_0_BLOCK && w.len() >= rows * row_bytes);
    assert!((r == 1 || r == 2) && (2..=4).contains(&v));
    // SAFETY: within this function's contract (its # Safety section above)
    unsafe {
        let mut r0 = 0;
        while r0 < rows {
            let wp = w.as_ptr().add(r0 * row_bytes);
            let two = r == 2 && r0 + 1 < rows;
            // the vector groups run one after another over the same rows (which are in L1 by then)
            let mut v0 = 0;
            while v0 < nv {
                let g = if nv - v0 >= v {
                    v
                } else if nv - v0 >= 2 {
                    2
                } else {
                    1
                };
                let yp = y.add(v0 * y_stride + r0);
                match (two, g) {
                    (true, 4) => q4_0_dotrv::<2, 4>(wp, row_bytes, x, nb, v0, yp, y_stride),
                    (true, 3) => q4_0_dotrv::<2, 3>(wp, row_bytes, x, nb, v0, yp, y_stride),
                    (true, 2) => q4_0_dotrv::<2, 2>(wp, row_bytes, x, nb, v0, yp, y_stride),
                    (true, _) => q4_0_dotrv::<2, 1>(wp, row_bytes, x, nb, v0, yp, y_stride),
                    (false, 4) => q4_0_dotrv::<1, 4>(wp, row_bytes, x, nb, v0, yp, y_stride),
                    (false, 3) => q4_0_dotrv::<1, 3>(wp, row_bytes, x, nb, v0, yp, y_stride),
                    (false, 2) => q4_0_dotrv::<1, 2>(wp, row_bytes, x, nb, v0, yp, y_stride),
                    (false, _) => q4_0_dotrv::<1, 1>(wp, row_bytes, x, nb, v0, yp, y_stride),
                }
                v0 += g;
            }
            r0 += if two { 2 } else { 1 };
        }
    }
}

/// q4_0_matmul' pass: R rows (at w, w + row_bytes, ...) x vectors v0..v0 + V (vector v at x[v * nb..]) into y[v *
/// y_stride + i] (y already points at vector v0 and the pass's first row).
#[inline]
#[target_feature(enable = "dotprod")]
///
/// # Safety
/// The CPU has FEAT_DotProd; w points at R rows row_bytes apart, each holding nb * 8 Q4_0 blocks; x holds vectors
/// v0..v0 + V of nb groups (vector v at x[v * nb..]); y is valid for writes at v * y_stride + i for v < V and i < R.
unsafe fn q4_0_dotrv<const R: usize, const V: usize>(
    w: *const u8,
    row_bytes: usize,
    x: &[Groups32],
    nb: usize,
    v0: usize,
    y: *mut f32,
    y_stride: usize,
) {
    // SAFETY: within this function's contract (its # Safety section above)
    unsafe {
        let m15 = vdupq_n_u8(15);
        let mut acc0 = [[vdupq_n_f32(0.0); V]; R];
        let mut acc1 = [[vdupq_n_f32(0.0); V]; R];
        for b in 0..nb {
            let wb = |i: usize| w.add(i * row_bytes + b * 8 * Q4_0_BLOCK);
            let xb = |v: usize| x.get_unchecked((v0 + v) * nb + b);
            let mut dw = [[vdupq_n_f32(0.0); 2]; R];
            for (i, d) in dw.iter_mut().enumerate() {
                let (d0, d1) = q4_0_scales(wb(i));
                *d = [d0, d1];
            }
            // as in q4_0_dot_rows: a macro per half, so the accumulators stay in registers
            macro_rules! half {
                ($h:literal, $acc:ident) => {{
                    let mut p = [[[vdupq_n_s32(0); 2]; V]; R];
                    for j in 0..2 {
                        let mut s = [[[vdupq_n_s32(0); 2]; V]; R];
                        for e in 0..2 {
                            let k = 4 * $h + 2 * j + e;
                            let mut q = [[vdupq_n_s8(0); 2]; R];
                            for (i, qi) in q.iter_mut().enumerate() {
                                let b = vld1q_u8(wb(i).add(k * Q4_0_BLOCK + 2));
                                *qi = [vreinterpretq_s8_u8(vandq_u8(b, m15)), vreinterpretq_s8_u8(vshrq_n_u8::<4>(b))];
                            }
                            for v in 0..V {
                                let a = xb(v).qs.as_ptr().add(32 * k);
                                let (a0, a1) = (vld1q_s8(a), vld1q_s8(a.add(16)));
                                for i in 0..R {
                                    s[i][v][e] = sdot(sdot(vdupq_n_s32(0), q[i][0], a0), q[i][1], a1);
                                }
                            }
                        }
                        for i in 0..R {
                            for v in 0..V {
                                p[i][v][j] = vpaddq_s32(s[i][v][0], s[i][v][1]);
                            }
                        }
                    }
                    for v in 0..V {
                        // 8 x the activation sums of sub-blocks 4h..4h+3, widened
                        let bias = vshll_n_s16::<3>(vld1_s16(xb(v).sums.as_ptr().add(4 * $h)));
                        let dx = vld1q_f32(xb(v).d.as_ptr().add(4 * $h));
                        for i in 0..R {
                            let t = vsubq_s32(vpaddq_s32(p[i][v][0], p[i][v][1]), bias);
                            $acc[i][v] = vfmaq_f32($acc[i][v], vmulq_f32(dw[i][$h], dx), vcvtq_f32_s32(t));
                        }
                    }
                }};
            }
            half!(0, acc0);
            half!(1, acc1);
        }
        for i in 0..R {
            for v in 0..V {
                *y.add(v * y_stride + i) = hsum4x2(acc0[i][v], acc1[i][v]);
            }
        }
    }
}

/// FCVTN + FCVTN2: 8 f32 values rounded to fp16 bits (round to nearest even, as vcvt_f16_f32 and F16C's mode 0 do).
///
/// # Safety
/// None beyond its arguments: it works on registers only (unsafe for the intrinsics it calls).
#[inline]
unsafe fn fcvtn8(lo: float32x4_t, hi: float32x4_t) -> uint16x8_t {
    let o: uint16x8_t;
    // SAFETY: registers only, on the CPU features this function requires
    unsafe {
        asm!("fcvtn {o:v}.4h, {a:v}.4s", "fcvtn2 {o:v}.8h, {b:v}.4s", o = out(vreg) o, a = in(vreg) lo, b = in(vreg) hi,
            options(pure, nomem, nostack));
    }
    o
}

/// FCVTL2: the high 4 of 8 fp16 values, widened.
///
/// # Safety
/// None beyond its arguments: it works on registers only (unsafe for the intrinsics it calls).
#[inline]
unsafe fn fcvtl2(h: uint16x8_t) -> float32x4_t {
    let o: float32x4_t;
    // SAFETY: registers only, on the CPU features this function requires
    unsafe {
        asm!("fcvtl2 {o:v}.4s, {h:v}.8h", o = out(vreg) o, h = in(vreg) h, options(pure, nomem, nostack));
    }
    o
}

/// ((0+4) + (2+6)) + ((1+5) + (3+7)) over lanes 0-3 in a and 4-7 in b.
///
/// # Safety
/// None beyond its arguments: it works on registers only (unsafe for the intrinsics it calls).
#[inline]
unsafe fn hsum4x2(a: float32x4_t, b: float32x4_t) -> f32 {
    // SAFETY: registers only, on the CPU features this function requires
    unsafe {
        let s = vaddq_f32(a, b);
        let t = vadd_f32(vget_low_f32(s), vget_high_f32(s));
        vget_lane_f32::<0>(t) + vget_lane_f32::<1>(t)
    }
}

/// The gated delta rule step on 4 fp16 state rows at a time. Each row's steps are its own and unchanged (times alpha,
/// then the dot with k, d = (v - sk) * beta, row + d k rounded to fp16, the dot with q, times q_scale); they are only
/// interleaved, so that four rows' dependent sums run side by side instead of one after another. The bits are the same.
/// `state` holds rows x dim fp16 bits, v and o hold rows values; dim must be a multiple of 16 (and <= 256), rows a
/// multiple of 4.
pub fn delta_rule_h(
    state: &mut [u16],
    q: &[f32],
    k: &[f32],
    v: &[f32],
    alpha: f32,
    beta: f32,
    q_scale: f32,
    o: &mut [f32],
    dim: usize,
) {
    let rows = v.len();
    assert!(
        dim.is_multiple_of(16) && dim <= 256 && rows.is_multiple_of(4) && o.len() == rows && state.len() >= rows * dim
    );
    assert!(q.len() >= dim && k.len() >= dim);
    // SAFETY: NEON and the FP16 conversions are baseline on aarch64, and every access is inside the asserted lengths
    unsafe {
        let alpha_v = vdupq_n_f32(alpha);
        let mut r = [[0.0f32; 256]; 4];
        for j0 in (0..rows).step_by(4) {
            let mut a = [[vdupq_n_f32(0.0); 4]; 4];
            for i in (0..dim).step_by(16) {
                let kv = [
                    vld1q_f32(k.as_ptr().add(i)),
                    vld1q_f32(k.as_ptr().add(i + 4)),
                    vld1q_f32(k.as_ptr().add(i + 8)),
                    vld1q_f32(k.as_ptr().add(i + 12)),
                ];
                for (rr, row) in r.iter_mut().enumerate() {
                    let mp = state.as_ptr().add((j0 + rr) * dim + i);
                    for h in 0..2 {
                        let f = vld1q_u16(mp.add(8 * h));
                        let x0 = vmulq_f32(fcvtl(vget_low_u16(f)), alpha_v);
                        let x1 = vmulq_f32(fcvtl2(f), alpha_v);
                        vst1q_f32(row.as_mut_ptr().add(i + 8 * h), x0);
                        vst1q_f32(row.as_mut_ptr().add(i + 8 * h + 4), x1);
                        a[rr][2 * h] = vfmaq_f32(a[rr][2 * h], x0, kv[2 * h]);
                        a[rr][2 * h + 1] = vfmaq_f32(a[rr][2 * h + 1], x1, kv[2 * h + 1]);
                    }
                }
            }
            let mut delta = [vdupq_n_f32(0.0); 4];
            for rr in 0..4 {
                let sk = hsum4x2(vaddq_f32(a[rr][0], a[rr][2]), vaddq_f32(a[rr][1], a[rr][3]));
                delta[rr] = vdupq_n_f32((v[j0 + rr] - sk) * beta);
            }
            let mut a = [[vdupq_n_f32(0.0); 4]; 4];
            for i in (0..dim).step_by(16) {
                let kv = [
                    vld1q_f32(k.as_ptr().add(i)),
                    vld1q_f32(k.as_ptr().add(i + 4)),
                    vld1q_f32(k.as_ptr().add(i + 8)),
                    vld1q_f32(k.as_ptr().add(i + 12)),
                ];
                let qv = [
                    vld1q_f32(q.as_ptr().add(i)),
                    vld1q_f32(q.as_ptr().add(i + 4)),
                    vld1q_f32(q.as_ptr().add(i + 8)),
                    vld1q_f32(q.as_ptr().add(i + 12)),
                ];
                for (rr, row) in r.iter().enumerate() {
                    let mp = state.as_mut_ptr().add((j0 + rr) * dim + i);
                    for h in 0..2 {
                        let x0 = vfmaq_f32(vld1q_f32(row.as_ptr().add(i + 8 * h)), delta[rr], kv[2 * h]);
                        let x1 = vfmaq_f32(vld1q_f32(row.as_ptr().add(i + 8 * h + 4)), delta[rr], kv[2 * h + 1]);
                        vst1q_u16(mp.add(8 * h), fcvtn8(x0, x1));
                        a[rr][2 * h] = vfmaq_f32(a[rr][2 * h], x0, qv[2 * h]);
                        a[rr][2 * h + 1] = vfmaq_f32(a[rr][2 * h + 1], x1, qv[2 * h + 1]);
                    }
                }
            }
            for rr in 0..4 {
                o[j0 + rr] = hsum4x2(vaddq_f32(a[rr][0], a[rr][2]), vaddq_f32(a[rr][1], a[rr][3])) * q_scale;
            }
        }
    }
}

/// The bytes of a Q6_K block: ql[128] (the low nibbles), qh[64] (the high pairs), 16 int8 group scales and fp16 d.
pub const Q6_K_BLOCK: usize = 210;

/// One pair of vectors' Q6_K block, packed for gemm_q6k: SMMLA's B operand for each of the 16 groups of 16 weights
/// (b[2g] holds activations 16g..16g+7 of both vectors and b[2g + 1] holds 16g+8..16g+15, from Q8_K's qs in weight
/// order), and the blocks' scales per lane as [d_v0, d_v1, d_v0, d_v1].
#[derive(Clone, Copy)]
pub struct PackedQ6 {
    b: [int8x16_t; 32],
    d: float32x4_t,
}

impl Default for PackedQ6 {
    fn default() -> PackedQ6 {
        // SAFETY: plain vectors, for which all-zero bits are valid
        unsafe { core::mem::zeroed() }
    }
}

/// The number of PackedQ6 entries for nv vectors of nb blocks.
pub fn pack_q6_len(nv: usize, nb: usize) -> usize {
    nv.div_ceil(2) * nb
}

/// Packs x (nv x nb blocks) for gemm_q6k: entry p * nb + b holds vectors 2p and 2p + 1 (an odd last vector is paired
/// with itself).
pub fn pack_q6(x: &[BlockQ8K], nv: usize, out: &mut [PackedQ6]) {
    let nb = x.len() / nv;
    assert!(nv > 0 && x.len() == nv * nb && out.len() >= pack_q6_len(nv, nb));
    // SAFETY: NEON is baseline on aarch64; the loads read 16 * g..16 * g + 16 (g < 16) of a block's 256-byte qs, and
    // the local array dv
    unsafe {
        for p in 0..nv.div_ceil(2) {
            let (v0, v1) = (2 * p, (2 * p + 1).min(nv - 1));
            for b in 0..nb {
                let (x0, x1) = (&x[v0 * nb + b], &x[v1 * nb + b]);
                let e = &mut out[p * nb + b];
                for g in 0..16 {
                    let (lo, hi) = pair64(vld1q_s8(x0.qs.as_ptr().add(16 * g)), vld1q_s8(x1.qs.as_ptr().add(16 * g)));
                    e.b[2 * g] = lo;
                    e.b[2 * g + 1] = hi;
                }
                let dv = [x0.d, x1.d, x0.d, x1.d];
                e.d = vld1q_f32(dv.as_ptr());
            }
        }
    }
}

/// One Q6_K block of a row as 16 registers of signed weights (q - 32), where register g holds weights 16g..16g+15.
#[inline]
///
/// # Safety
/// blk points at one whole Q6_K block (210 bytes); its low bits (0..128) and high bits (128..192) are read.
unsafe fn q6k_unpack(blk: *const u8, q: &mut [int8x16_t; 16]) {
    // SAFETY: within this function's contract (its # Safety section above)
    unsafe {
        let (m4, m2, c32) = (vdupq_n_u8(15), vdupq_n_u8(3), vdupq_n_s8(32));
        for n in 0..2 {
            let (ql, qh) = (blk.add(64 * n), blk.add(128 + 32 * n));
            for h in 0..2 {
                let l0 = vld1q_u8(ql.add(16 * h));
                let l1 = vld1q_u8(ql.add(32 + 16 * h));
                let hh = vld1q_u8(qh.add(16 * h));
                let base = 8 * n + h;
                let mk = |lo: uint8x16_t, hi2: uint8x16_t| {
                    vsubq_s8(vreinterpretq_s8_u8(vorrq_u8(lo, vshlq_n_u8::<4>(hi2))), c32)
                };
                q[base] = mk(vandq_u8(l0, m4), vandq_u8(hh, m2));
                q[base + 2] = mk(vandq_u8(l1, m4), vandq_u8(vshrq_n_u8::<2>(hh), m2));
                q[base + 4] = mk(vshrq_n_u8::<4>(l0), vandq_u8(vshrq_n_u8::<4>(hh), m2));
                q[base + 6] = mk(vshrq_n_u8::<4>(l1), vshrq_n_u8::<6>(hh));
            }
        }
    }
}

/// Rows of Q6_K against ONE vector (single-token decode: Qwen's vocabulary head and some FFN tensors), a row a pass.
/// For each block of 256: the exact integer sum of scale_g x sum((q - 32) a) over the 16 groups, then one fused step,
/// acc = fma(d_w * d_x, float(sum), acc). This is gemm_q6k's order for each (row, vector), giving the same bits as the
/// reference (parity test). The outputs go to y[r] for r < rows.
///
/// # Safety
/// FEAT_DotProd. (w holds rows * row_bytes, row_bytes >= x.len() * 210 and y >= rows: all asserted.)
#[target_feature(enable = "dotprod")]
pub unsafe fn q6k_dot_rows(w: &[u8], row_bytes: usize, rows: usize, x: &[BlockQ8K], y: &mut [f32]) {
    assert!(row_bytes >= x.len() * Q6_K_BLOCK && w.len() >= rows * row_bytes && y.len() >= rows);
    // a row a pass: a block's 16 unpacked registers and the 16 activation registers fill the register file
    // SAFETY: within this function's contract (its # Safety section above)
    unsafe {
        for i in 0..rows {
            q6k_dotr::<1>(w.as_ptr().add(i * row_bytes), row_bytes, x, y.as_mut_ptr().add(i));
        }
    }
}

/// Q4_K's block: fp16 d, fp16 dmin, 12 bytes of 6-bit scales and mins, and 128 bytes of nibbles.
pub const Q4_K_BLOCK: usize = 144;
/// Q5_K's block: as Q4_K's, with 32 bytes of fifth bits (qh) before the nibbles.
pub const Q5_K_BLOCK: usize = 176;

/// Q4_K (five = false) or Q5_K (five = true) weights times nv vectors (x is nv x nb blocks; output (v, r) goes to
/// y[v * y_stride + r]), one row per pass, with each block unpacked once and shared by up to 4 vectors. Per block, as
/// in ggml's Q4_K dot product: sumi = sum of sc[j] (q . a over sub-block j) and summs = sum of m[j] (bsum of sub-block
/// j), both exact in int32; the row sums d d8 sumi into one f32 chain and dmin d8 summs into a second (each a fused
/// step), and returns the first minus the second. The bits are the same as the reference (parity test).
///
/// # Safety
/// FEAT_DotProd; y[v * y_stride + r] must be writable for v < nv and r < rows. (The sizes are asserted.)
#[target_feature(enable = "dotprod")]
pub unsafe fn q45k_matmul(
    five: bool,
    w: &[u8],
    row_bytes: usize,
    rows: usize,
    x: &[BlockQ8K],
    nv: usize,
    y: *mut f32,
    y_stride: usize,
) {
    let nb = x.len() / nv.max(1);
    let bs = if five { Q5_K_BLOCK } else { Q4_K_BLOCK };
    assert!(nv >= 1 && x.len() == nv * nb && row_bytes >= nb * bs && w.len() >= rows * row_bytes);
    // SAFETY: within this function's contract (its # Safety section above)
    unsafe {
        for r in 0..rows {
            let wr = w.as_ptr().add(r * row_bytes);
            let mut v0 = 0;
            while v0 < nv {
                let (xs, yr) = (x.as_ptr().add(v0 * nb), y.add(v0 * y_stride + r));
                macro_rules! go {
                    ($n:literal) => {
                        if five {
                            q45k_vec_dot::<$n, true>(wr, xs, nb, yr, y_stride)
                        } else {
                            q45k_vec_dot::<$n, false>(wr, xs, nb, yr, y_stride)
                        }
                    };
                }
                match nv - v0 {
                    1 => go!(1),
                    2 => go!(2),
                    3 => go!(3),
                    _ => go!(4),
                }
                v0 += 4;
            }
        }
    }
}

/// q45k_matmul' pass: one row (w) against NV vectors (x, nb blocks each) into y[v * y_stride].
#[inline]
#[target_feature(enable = "dotprod")]
///
/// # Safety
/// The CPU has FEAT_DotProd; w points at one row of nb Q4_K blocks (Q5_K with FIVE); x at NV vectors of nb blocks, one
/// after another; y is valid for writes at v * y_stride for every v < NV.
unsafe fn q45k_vec_dot<const NV: usize, const FIVE: bool>(
    w: *const u8,
    x: *const BlockQ8K,
    nb: usize,
    y: *mut f32,
    y_stride: usize,
) {
    // SAFETY: within this function's contract (its # Safety section above)
    unsafe {
        let (m4, one) = (vdupq_n_u8(15), vdupq_n_u8(1));
        let bs = if FIVE { Q5_K_BLOCK } else { Q4_K_BLOCK };
        let (mut acc, mut accm) = ([0f32; NV], [0f32; NV]);
        for b in 0..nb {
            let blk = w.add(b * bs);
            let qs = blk.add(if FIVE { 48 } else { 16 });
            let (sc, mn) = crate::q45k_scales(&*(blk.add(4) as *const [u8; 12]));
            let sc16 = vmovl_u8(vld1_u8(sc.as_ptr()));
            let m16 = vmovl_u8(vld1_u8(mn.as_ptr()));
            let sc0 = vreinterpretq_s32_u32(vmovl_u16(vget_low_u16(sc16)));
            let sc1 = vreinterpretq_s32_u32(vmovl_u16(vget_high_u16(sc16)));
            let mm0 = vreinterpretq_s32_u32(vmovl_u16(vget_low_u16(m16)));
            let mm1 = vreinterpretq_s32_u32(vmovl_u16(vget_high_u16(m16)));
            let (h0, h1) =
                if FIVE { (vld1q_u8(blk.add(16)), vld1q_u8(blk.add(32))) } else { (vdupq_n_u8(0), vdupq_n_u8(0)) };
            // q[4j .. 4j + 3] holds sub-block 2j (the low nibbles) in two registers, then 2j + 1 (the high ones) in two
            let mut q = [vdupq_n_s8(0); 16];
            for j in 0..4 {
                let lo = vld1q_u8(qs.add(32 * j));
                let hi = vld1q_u8(qs.add(32 * j + 16));
                let (mut q0, mut q1) = (vandq_u8(lo, m4), vandq_u8(hi, m4));
                let (mut q2, mut q3) = (vshrq_n_u8::<4>(lo), vshrq_n_u8::<4>(hi));
                if FIVE {
                    // bit s of qh[l] is the fifth bit of weight 32 s + l
                    let r0 = vdupq_n_s8(-(2 * j as i8));
                    let r1 = vdupq_n_s8(-(2 * j as i8 + 1));
                    q0 = vorrq_u8(q0, vshlq_n_u8::<4>(vandq_u8(vshlq_u8(h0, r0), one)));
                    q1 = vorrq_u8(q1, vshlq_n_u8::<4>(vandq_u8(vshlq_u8(h1, r0), one)));
                    q2 = vorrq_u8(q2, vshlq_n_u8::<4>(vandq_u8(vshlq_u8(h0, r1), one)));
                    q3 = vorrq_u8(q3, vshlq_n_u8::<4>(vandq_u8(vshlq_u8(h1, r1), one)));
                }
                q[4 * j] = vreinterpretq_s8_u8(q0);
                q[4 * j + 1] = vreinterpretq_s8_u8(q1);
                q[4 * j + 2] = vreinterpretq_s8_u8(q2);
                q[4 * j + 3] = vreinterpretq_s8_u8(q3);
            }
            let fd = crate::f16_to_f32(core::ptr::read_unaligned(blk as *const u16));
            let fm = crate::f16_to_f32(core::ptr::read_unaligned(blk.add(2) as *const u16));
            for v in 0..NV {
                let xb = &*x.add(v * nb + b);
                let p: [int32x4_t; 8] = core::array::from_fn(|k| {
                    let a = xb.qs.as_ptr().add(32 * k);
                    sdot(sdot(vdupq_n_s32(0), q[2 * k], vld1q_s8(a)), q[2 * k + 1], vld1q_s8(a.add(16)))
                });
                let red = |a: int32x4_t, b: int32x4_t, c: int32x4_t, d: int32x4_t| {
                    vpaddq_s32(vpaddq_s32(a, b), vpaddq_s32(c, d))
                };
                let si = vmlaq_s32(vmulq_s32(red(p[0], p[1], p[2], p[3]), sc0), red(p[4], p[5], p[6], p[7]), sc1);
                // each sub-block's activation sum: its two bsums
                let bsv = vpaddq_s16(vld1q_s16(xb.bsums.as_ptr()), vld1q_s16(xb.bsums.as_ptr().add(8)));
                let sm = vmlaq_s32(vmulq_s32(vmovl_s16(vget_low_s16(bsv)), mm0), vmovl_high_s16(bsv), mm1);
                acc[v] = (fd * xb.d).mul_add(vaddvq_s32(si) as f32, acc[v]);
                accm[v] = (fm * xb.d).mul_add(vaddvq_s32(sm) as f32, accm[v]);
            }
        }
        for v in 0..NV {
            *y.add(v * y_stride) = acc[v] - accm[v];
        }
    }
}

/// Rows of Q3_K against nv vectors (x is nv x nb blocks, and vector v's outputs go to y[v * y_stride + r]), a row a
/// pass, each block unpacked once for up to 4 vectors. For each vector and block it forms the reference's exact integer
/// sumi = the sum over the 16 groups of scale_g x sum(value x a), computed here as the sum of scale_g x (u . a) less 4
/// x the sum of scale_g x the group's activation sum (with u = value + 4, in 0..7); then acc = fma(d x d8, sumi, acc).
/// The bits are the same (parity test).
///
/// # Safety
/// FEAT_DotProd; y[v * y_stride + r] must be writable for v < nv and r < rows. (The sizes are asserted.)
#[target_feature(enable = "dotprod")]
pub unsafe fn q3k_matmul(
    w: &[u8],
    row_bytes: usize,
    rows: usize,
    x: &[BlockQ8K],
    nv: usize,
    y: *mut f32,
    y_stride: usize,
) {
    let nb = x.len() / nv.max(1);
    assert!(nv >= 1 && x.len() == nv * nb && row_bytes >= nb * crate::Q3_K_BLOCK && w.len() >= rows * row_bytes);
    // SAFETY: within this function's contract (its # Safety section above)
    unsafe {
        for r in 0..rows {
            let wr = w.as_ptr().add(r * row_bytes);
            let mut v0 = 0;
            while v0 < nv {
                let (xs, yr) = (x.as_ptr().add(v0 * nb), y.add(v0 * y_stride + r));
                match nv - v0 {
                    1 => q3k_dotv::<1>(wr, xs, nb, yr, y_stride),
                    2 => q3k_dotv::<2>(wr, xs, nb, yr, y_stride),
                    3 => q3k_dotv::<3>(wr, xs, nb, yr, y_stride),
                    _ => q3k_dotv::<4>(wr, xs, nb, yr, y_stride),
                }
                v0 += 4;
            }
        }
    }
}

/// q3k_matmul' pass: one row (w) against NV vectors (x, nb blocks each) into y[v * y_stride].
#[inline]
#[target_feature(enable = "dotprod")]
///
/// # Safety
/// The CPU has FEAT_DotProd; w points at one row of nb Q3_K blocks; x at NV vectors of nb blocks, one after another; y
/// is valid for writes at v * y_stride for every v < NV.
unsafe fn q3k_dotv<const NV: usize>(w: *const u8, x: *const BlockQ8K, nb: usize, y: *mut f32, y_stride: usize) {
    // SAFETY: within this function's contract (its # Safety section above)
    unsafe {
        let (three, one) = (vdupq_n_u8(3), vdupq_n_u8(1));
        let mut acc = [0f32; NV];
        for b in 0..nb {
            let blk = w.add(b * crate::Q3_K_BLOCK);
            let sc = crate::q3k_unpack_scales(&*(blk.add(96) as *const [u8; 12]));
            let sc8 = vld1q_s8(sc.as_ptr());
            let (sl, sh) = (vmovl_s8(vget_low_s8(sc8)), vmovl_high_s8(sc8));
            let sv = [vmovl_s16(vget_low_s16(sl)), vmovl_high_s16(sl), vmovl_s16(vget_low_s16(sh)), vmovl_high_s16(sh)];
            // group g = 8n + 2j + hh comes from qs[32n + 16hh ..] >> 2j and hmask[16hh ..] >> (j + 4n), with u =
            // value + 4
            let hm = [vld1q_u8(blk), vld1q_u8(blk.add(16))];
            let q: [int8x16_t; 16] = core::array::from_fn(|g| {
                let (n, j, hh) = (g / 8, g % 8 / 2, g % 2);
                let qs = vld1q_u8(blk.add(32 + 32 * n + 16 * hh));
                let lo = vandq_u8(vshlq_u8(qs, vdupq_n_s8(-(2 * j as i8))), three);
                let hi = vandq_u8(vshlq_u8(hm[hh], vdupq_n_s8(-((j + 4 * n) as i8))), one);
                vreinterpretq_s8_u8(vorrq_u8(lo, vshlq_n_u8::<2>(hi)))
            });
            let fd = crate::f16_to_f32(core::ptr::read_unaligned(blk.add(108) as *const u16));
            for v in 0..NV {
                let xb = &*x.add(v * nb + b);
                let red = |i: usize| {
                    let s: [int32x4_t; 4] = core::array::from_fn(|k| {
                        let g = 4 * i + k;
                        sdot(vdupq_n_s32(0), q[g], vld1q_s8(xb.qs.as_ptr().add(16 * g)))
                    });
                    vpaddq_s32(vpaddq_s32(s[0], s[1]), vpaddq_s32(s[2], s[3]))
                };
                let mut t = vmulq_s32(red(0), sv[0]);
                t = vmlaq_s32(t, red(1), sv[1]);
                t = vmlaq_s32(t, red(2), sv[2]);
                t = vmlaq_s32(t, red(3), sv[3]);
                // the -4 in every value: 4 x the sum of scale_g x the group's activation sum
                let bs = [vld1q_s16(xb.bsums.as_ptr()), vld1q_s16(xb.bsums.as_ptr().add(8))];
                let mut c = vmull_s16(vget_low_s16(bs[0]), vget_low_s16(sl));
                c = vmlal_high_s16(c, bs[0], sl);
                c = vmlal_s16(c, vget_low_s16(bs[1]), vget_low_s16(sh));
                c = vmlal_high_s16(c, bs[1], sh);
                let sumi = vaddvq_s32(t) - 4 * vaddvq_s32(c);
                acc[v] = (fd * xb.d).mul_add(sumi as f32, acc[v]);
            }
        }
        for v in 0..NV {
            *y.add(v * y_stride) = acc[v];
        }
    }
}

/// Rows of IQ4_XS against nv vectors, a row a pass, with each block's levels looked up once for up to 4 vectors. For
/// each vector and block: sumi = the sum over the 8 groups of scale_g x (level . a) (exact), then acc = fma(d x d8,
/// sumi, acc). The bits are the same as the reference (parity test).
///
/// # Safety
/// FEAT_DotProd; y[v * y_stride + r] must be writable for v < nv and r < rows. (The sizes are asserted.)
#[target_feature(enable = "dotprod")]
pub unsafe fn iq4xs_matmul(
    w: &[u8],
    row_bytes: usize,
    rows: usize,
    x: &[BlockQ8K],
    nv: usize,
    y: *mut f32,
    y_stride: usize,
) {
    let nb = x.len() / nv.max(1);
    assert!(nv >= 1 && x.len() == nv * nb && row_bytes >= nb * crate::IQ4_XS_BLOCK && w.len() >= rows * row_bytes);
    // SAFETY: within this function's contract (its # Safety section above)
    unsafe {
        for r in 0..rows {
            let wr = w.as_ptr().add(r * row_bytes);
            let mut v0 = 0;
            while v0 < nv {
                let (xs, yr) = (x.as_ptr().add(v0 * nb), y.add(v0 * y_stride + r));
                match nv - v0 {
                    1 => iq4xs_dotv::<1>(wr, xs, nb, yr, y_stride),
                    2 => iq4xs_dotv::<2>(wr, xs, nb, yr, y_stride),
                    3 => iq4xs_dotv::<3>(wr, xs, nb, yr, y_stride),
                    _ => iq4xs_dotv::<4>(wr, xs, nb, yr, y_stride),
                }
                v0 += 4;
            }
        }
    }
}

/// iq4xs_matmul' pass: one row (w) against NV vectors (x, nb blocks each) into y[v * y_stride].
#[inline]
#[target_feature(enable = "dotprod")]
///
/// # Safety
/// The CPU has FEAT_DotProd; w points at one row of nb IQ4_XS blocks; x at NV vectors of nb blocks, one after another;
/// y is valid for writes at v * y_stride for every v < NV.
unsafe fn iq4xs_dotv<const NV: usize>(w: *const u8, x: *const BlockQ8K, nb: usize, y: *mut f32, y_stride: usize) {
    // SAFETY: within this function's contract (its # Safety section above)
    unsafe {
        let (m4, lv) = (vdupq_n_u8(15), vld1q_s8(crate::IQ4_LEVELS.as_ptr()));
        let mut acc = [0f32; NV];
        for b in 0..nb {
            let blk = w.add(b * crate::IQ4_XS_BLOCK);
            let sc = crate::iq4xs_scales(core::slice::from_raw_parts(blk, 8));
            let (sc0, sc1) = (vld1q_s32(sc.as_ptr()), vld1q_s32(sc.as_ptr().add(4)));
            let mut w0 = [vdupq_n_s8(0); 8];
            let mut w1 = [vdupq_n_s8(0); 8];
            for g in 0..8 {
                let q = vld1q_u8(blk.add(8 + 16 * g));
                w0[g] = vqtbl1q_s8(lv, vandq_u8(q, m4));
                w1[g] = vqtbl1q_s8(lv, vshrq_n_u8::<4>(q));
            }
            let fd = crate::f16_to_f32(core::ptr::read_unaligned(blk as *const u16));
            for v in 0..NV {
                let xb = &*x.add(v * nb + b);
                let p: [int32x4_t; 8] = core::array::from_fn(|g| {
                    let a = xb.qs.as_ptr().add(32 * g);
                    sdot(sdot(vdupq_n_s32(0), w0[g], vld1q_s8(a)), w1[g], vld1q_s8(a.add(16)))
                });
                let red = |a: int32x4_t, b: int32x4_t, c: int32x4_t, d: int32x4_t| {
                    vpaddq_s32(vpaddq_s32(a, b), vpaddq_s32(c, d))
                };
                let si = vmlaq_s32(vmulq_s32(red(p[0], p[1], p[2], p[3]), sc0), red(p[4], p[5], p[6], p[7]), sc1);
                acc[v] = (fd * xb.d).mul_add(vaddvq_s32(si) as f32, acc[v]);
            }
        }
        for v in 0..NV {
            *y.add(v * y_stride) = acc[v];
        }
    }
}

/// Rows of IQ3_S against nv vectors, a row a pass, with each block's levels and signs made once for up to 4 vectors.
/// For each vector and block it forms the reference's exact sumi = the sum over the 8 groups of scale_g x (signed level
/// . a), then acc = fma(d x d8, sumi, acc). The bits are the same (parity test).
///
/// # Safety
/// FEAT_DotProd; y[v * y_stride + r] must be writable for v < nv and r < rows. (The sizes are asserted.)
#[target_feature(enable = "dotprod")]
pub unsafe fn iq3s_matmul(
    w: &[u8],
    row_bytes: usize,
    rows: usize,
    x: &[BlockQ8K],
    nv: usize,
    y: *mut f32,
    y_stride: usize,
) {
    let nb = x.len() / nv.max(1);
    assert!(nv >= 1 && x.len() == nv * nb && row_bytes >= nb * crate::IQ3_S_BLOCK && w.len() >= rows * row_bytes);
    // SAFETY: within this function's contract (its # Safety section above)
    unsafe {
        for r in 0..rows {
            let wr = w.as_ptr().add(r * row_bytes);
            let mut v0 = 0;
            while v0 < nv {
                let (xs, yr) = (x.as_ptr().add(v0 * nb), y.add(v0 * y_stride + r));
                match nv - v0 {
                    1 => iq3s_dotv::<1>(wr, xs, nb, yr, y_stride),
                    2 => iq3s_dotv::<2>(wr, xs, nb, yr, y_stride),
                    3 => iq3s_dotv::<3>(wr, xs, nb, yr, y_stride),
                    _ => iq3s_dotv::<4>(wr, xs, nb, yr, y_stride),
                }
                v0 += 4;
            }
        }
    }
}

/// iq3s_matmul' pass: one row (w) against NV vectors (x, nb blocks each) into y[v * y_stride].
#[inline]
#[target_feature(enable = "dotprod")]
///
/// # Safety
/// The CPU has FEAT_DotProd; w points at one row of nb IQ3_S blocks; x at NV vectors of nb blocks, one after another; y
/// is valid for writes at v * y_stride for every v < NV.
unsafe fn iq3s_dotv<const NV: usize>(w: *const u8, x: *const BlockQ8K, nb: usize, y: *mut f32, y_stride: usize) {
    // SAFETY: within this function's contract (its # Safety section above)
    unsafe {
        // a sign byte spread over its 8 weights: byte l takes byte l / 8 and tests bit l % 8
        const SPREAD: [u8; 16] = [0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1];
        const BIT: [u8; 16] = [1, 2, 4, 8, 16, 32, 64, 128, 1, 2, 4, 8, 16, 32, 64, 128];
        let (sp, bit) = (vld1q_u8(SPREAD.as_ptr()), vld1q_u8(BIT.as_ptr()));
        let mut acc = [0f32; NV];
        for b in 0..nb {
            let blk = w.add(b * crate::IQ3_S_BLOCK);
            let bs = core::slice::from_raw_parts(blk, crate::IQ3_S_BLOCK);
            let sc: [i32; 8] = core::array::from_fn(|g| crate::iq3s_group_scale(bs, g));
            let (sc0, sc1) = (vld1q_s32(sc.as_ptr()), vld1q_s32(sc.as_ptr().add(4)));
            // the signed levels: (level ^ m) - m, with m all ones where the sign bit is set (through iq3s_group's byte
            // array, which is faster here than building them in registers as gemm_iqg does)
            let mut q = [vdupq_n_s8(0); 16];
            for g in 0..8 {
                let (l, s) = crate::iq3s_group(bs, g);
                let sv = vreinterpretq_u8_u32(vdupq_n_u32(s));
                for hh in 0..2 {
                    let m = vtstq_u8(vqtbl1q_u8(sv, vaddq_u8(sp, vdupq_n_u8(2 * hh as u8))), bit);
                    let lv = vld1q_u8(l.as_ptr().add(16 * hh));
                    q[2 * g + hh] = vreinterpretq_s8_u8(vsubq_u8(veorq_u8(lv, m), m));
                }
            }
            let fd = crate::f16_to_f32(core::ptr::read_unaligned(blk as *const u16));
            for v in 0..NV {
                let xb = &*x.add(v * nb + b);
                let p: [int32x4_t; 8] = core::array::from_fn(|g| {
                    let a = xb.qs.as_ptr().add(32 * g);
                    sdot(sdot(vdupq_n_s32(0), q[2 * g], vld1q_s8(a)), q[2 * g + 1], vld1q_s8(a.add(16)))
                });
                let red = |a: int32x4_t, b: int32x4_t, c: int32x4_t, d: int32x4_t| {
                    vpaddq_s32(vpaddq_s32(a, b), vpaddq_s32(c, d))
                };
                let si = vmlaq_s32(vmulq_s32(red(p[0], p[1], p[2], p[3]), sc0), red(p[4], p[5], p[6], p[7]), sc1);
                acc[v] = (fd * xb.d).mul_add(vaddvq_s32(si) as f32, acc[v]);
            }
        }
        for v in 0..NV {
            *y.add(v * y_stride) = acc[v];
        }
    }
}

/// Rows of IQ3_S laid out by iq3s_lay4 (lay: rows / 4 groups of 4 * nb * IQ3S_LAY_BLOCK bytes, so row r starts at r *
/// nb * IQ3S_LAY_BLOCK) against 1-3 vectors, a row a pass. Each block's nibbles become its signed levels with one table
/// lookup per 16 weights (IQ3S_LAY_LEVELS, as iq4xs_dotv looks up IQ4_XS's), then iq3s_dotv's sums and float steps,
/// so the bits are iq3s_matmul's (parity test).
///
/// # Safety
/// FEAT_DotProd; y[v * y_stride + r] must be writable for v < nv and r < rows. (The sizes are asserted.)
#[target_feature(enable = "dotprod")]
pub unsafe fn iq3s_lay_matmul(lay: &[u8], rows: usize, x: &[BlockQ8K], nv: usize, y: *mut f32, y_stride: usize) {
    // SAFETY: within this function's contract (its # Safety section above)
    unsafe { lay_matmul_t::<21>(lay, rows, x, nv, y, y_stride) }
}

/// Rows of IQ3_XXS laid out by iq3xxs_lay4 against 1-3 vectors, as iq3s_lay_matmul over IQ3XXS_LAY_LEVELS, then
/// iqg_dotv's final factor (1/4), so the bits are iqg_matmul's (parity test).
///
/// # Safety
/// As iq3s_lay_matmul.
#[target_feature(enable = "dotprod")]
pub unsafe fn iq3xxs_lay_matmul(lay: &[u8], rows: usize, x: &[BlockQ8K], nv: usize, y: *mut f32, y_stride: usize) {
    // SAFETY: within this function's contract (its # Safety section above)
    unsafe { lay_matmul_t::<18>(lay, rows, x, nv, y, y_stride) }
}

#[inline]
#[target_feature(enable = "dotprod")]
///
/// # Safety
/// The CPU has FEAT_DotProd; y is valid for writes at v * y_stride + r for every v < nv and r < rows. (The slices'
/// sizes are asserted here.)
unsafe fn lay_matmul_t<const T: u32>(lay: &[u8], rows: usize, x: &[BlockQ8K], nv: usize, y: *mut f32, y_stride: usize) {
    let nb = x.len() / nv.max(1);
    let rb = nb * IQ3S_LAY_BLOCK;
    assert!((1..=3).contains(&nv) && x.len() == nv * nb && rows.is_multiple_of(4) && lay.len() >= rows * rb);
    // SAFETY: within this function's contract (its # Safety section above)
    unsafe {
        for r in 0..rows {
            let (wr, yr) = (lay.as_ptr().add(r * rb), y.add(r));
            match nv {
                1 => iq3s_lay_dotv::<1, T>(wr, x.as_ptr(), nb, yr, y_stride),
                2 => iq3s_lay_dotv::<2, T>(wr, x.as_ptr(), nb, yr, y_stride),
                _ => iq3s_lay_dotv::<3, T>(wr, x.as_ptr(), nb, yr, y_stride),
            }
        }
    }
}

/// iq3s_lay_matmul's pass: one laid-out row (w) of IQ3_S (T 21) or IQ3_XXS (18) against NV vectors (x, nb blocks
/// each) into y[v * y_stride].
#[inline]
#[target_feature(enable = "dotprod")]
///
/// # Safety
/// The CPU has FEAT_DotProd; w points at one laid-out row of nb IQ3S_LAY_BLOCK blocks (IQ3_S, or IQ3_XXS with T 18); x
/// at NV vectors of nb blocks, one after another; y is valid for writes at v * y_stride for every v < NV.
unsafe fn iq3s_lay_dotv<const NV: usize, const T: u32>(
    w: *const u8,
    x: *const BlockQ8K,
    nb: usize,
    y: *mut f32,
    y_stride: usize,
) {
    // SAFETY: within this function's contract (its # Safety section above)
    unsafe {
        let levels = if T == 18 { IQ3XXS_LAY_LEVELS.as_ptr() } else { IQ3S_LAY_LEVELS.as_ptr() };
        let (m4, lv) = (vdupq_n_u8(15), vld1q_s8(levels));
        let mut acc = [0f32; NV];
        for b in 0..nb {
            let blk = w.add(b * IQ3S_LAY_BLOCK);
            let sb = core::slice::from_raw_parts(blk.add(2), 4);
            let sc: [i32; 8] = core::array::from_fn(|g| 1 + 2 * ((sb[g / 2] >> (4 * (g % 2))) & 15) as i32);
            let (sc0, sc1) = (vld1q_s32(sc.as_ptr()), vld1q_s32(sc.as_ptr().add(4)));
            let mut w0 = [vdupq_n_s8(0); 8];
            let mut w1 = [vdupq_n_s8(0); 8];
            for g in 0..8 {
                let q = vld1q_u8(blk.add(6 + 16 * g));
                w0[g] = vqtbl1q_s8(lv, vandq_u8(q, m4));
                w1[g] = vqtbl1q_s8(lv, vshrq_n_u8::<4>(q));
            }
            let fd = crate::f16_to_f32(core::ptr::read_unaligned(blk as *const u16));
            for v in 0..NV {
                let xb = &*x.add(v * nb + b);
                let p: [int32x4_t; 8] = core::array::from_fn(|g| {
                    let a = xb.qs.as_ptr().add(32 * g);
                    sdot(sdot(vdupq_n_s32(0), w0[g], vld1q_s8(a)), w1[g], vld1q_s8(a.add(16)))
                });
                let red = |a: int32x4_t, b: int32x4_t, c: int32x4_t, d: int32x4_t| {
                    vpaddq_s32(vpaddq_s32(a, b), vpaddq_s32(c, d))
                };
                let si = vmlaq_s32(vmulq_s32(red(p[0], p[1], p[2], p[3]), sc0), red(p[4], p[5], p[6], p[7]), sc1);
                acc[v] = (fd * xb.d).mul_add(vaddvq_s32(si) as f32, acc[v]);
            }
        }
        // IQ3_XXS: iqg_dotv's final factor; IQ3_S has none
        for v in 0..NV {
            *y.add(v * y_stride) = if T == 18 { acc[v] * crate::iqg_final(18) } else { acc[v] };
        }
    }
}

/// Rows of a grid type laid out by iq2_lay4 (T 16, 17, 22 or 29; lay: rows / 4 groups of 4 * nb * IQ2_LAY_BLOCK bytes)
/// against 1-3 vectors, a row a pass: the nibbles become signed levels with one table lookup per 16 weights, then each
/// run's dot by its scale, exact in int32, and iqg_dotv's float steps and final factor, so the bits are iqg_matmul's
/// (parity test).
///
/// # Safety
/// FEAT_DotProd; y[v * y_stride + r] must be writable for v < nv and r < rows. (The sizes are asserted.)
#[target_feature(enable = "dotprod")]
pub unsafe fn iq2_lay_matmul(
    ty: u32,
    lay: &[u8],
    rows: usize,
    x: &[BlockQ8K],
    nv: usize,
    y: *mut f32,
    y_stride: usize,
) {
    let nb = x.len() / nv.max(1);
    let rb = nb * IQ2_LAY_BLOCK;
    assert!((1..=3).contains(&nv) && x.len() == nv * nb && rows.is_multiple_of(4) && lay.len() >= rows * rb);
    let levels = if ty == 29 { &IQ1M_LAY_LEVELS } else { &IQ2_LAY_LEVELS };
    // SAFETY: within this function's contract (its # Safety section above)
    unsafe {
        for r in 0..rows {
            let (wr, yr) = (lay.as_ptr().add(r * rb), y.add(r));
            match nv {
                1 => iq2_lay_dotv::<1>(wr, x.as_ptr(), nb, levels, yr, y_stride),
                2 => iq2_lay_dotv::<2>(wr, x.as_ptr(), nb, levels, yr, y_stride),
                _ => iq2_lay_dotv::<3>(wr, x.as_ptr(), nb, levels, yr, y_stride),
            }
        }
    }
}

/// iq2_lay_matmul's pass: one laid-out row (w) against NV vectors (x, nb blocks each) into y[v * y_stride].
#[inline]
#[target_feature(enable = "dotprod")]
///
/// # Safety
/// The CPU has FEAT_DotProd; w points at one row of nb IQ2_LAY_BLOCK blocks; x at NV vectors of nb blocks, one after
/// another; y is valid for writes at v * y_stride for every v < NV.
unsafe fn iq2_lay_dotv<const NV: usize>(
    w: *const u8,
    x: *const BlockQ8K,
    nb: usize,
    levels: &[i8; 16],
    y: *mut f32,
    y_stride: usize,
) {
    // SAFETY: within this function's contract (its # Safety section above)
    unsafe {
        let (m4, lv) = (vdupq_n_u8(15), vld1q_s8(levels.as_ptr()));
        let mut acc = [0f32; NV];
        for b in 0..nb {
            let blk = w.add(b * IQ2_LAY_BLOCK);
            // the 16 scales, 2c + 1, as int32
            let c = vld1_u8(blk.add(2));
            let c = vzip1q_u8(vcombine_u8(vand_u8(c, vdup_n_u8(15)), c), vcombine_u8(vshr_n_u8::<4>(c), c));
            let c = vreinterpretq_s8_u8(vaddq_u8(vaddq_u8(c, c), vdupq_n_u8(1)));
            let (c0, c1) = (vmovl_s8(vget_low_s8(c)), vmovl_high_s8(c));
            let sc = [vmovl_s16(vget_low_s16(c0)), vmovl_high_s16(c0), vmovl_s16(vget_low_s16(c1)), vmovl_high_s16(c1)];
            let mut q = [[vdupq_n_s8(0); 2]; 8];
            for (g, q) in q.iter_mut().enumerate() {
                let n = vld1q_u8(blk.add(10 + 16 * g));
                *q = [vqtbl1q_s8(lv, vandq_u8(n, m4)), vqtbl1q_s8(lv, vshrq_n_u8::<4>(n))];
            }
            let fd = crate::f16_to_f32(core::ptr::read_unaligned(blk as *const u16));
            for (v, acc) in acc.iter_mut().enumerate() {
                let xb = &*x.add(v * nb + b);
                let dot = |r: usize| sdot(vdupq_n_s32(0), q[r / 2][r % 2], vld1q_s8(xb.qs.as_ptr().add(16 * r)));
                let mut si = vdupq_n_s32(0);
                for (k, &sc) in sc.iter().enumerate() {
                    let p =
                        vpaddq_s32(vpaddq_s32(dot(4 * k), dot(4 * k + 1)), vpaddq_s32(dot(4 * k + 2), dot(4 * k + 3)));
                    si = vmlaq_s32(si, p, sc);
                }
                *acc = (fd * xb.d).mul_add(vaddvq_s32(si) as f32, *acc);
            }
        }
        for (v, acc) in acc.iter().enumerate() {
            // 1/8 for every one of these types
            *y.add(v * y_stride) = acc * crate::iqg_final(22);
        }
    }
}

/// Rows of a grid IQ type (IQ2_XXS 16, IQ2_XS 17, IQ3_XXS 18, IQ2_S 22 or IQ1_M 29: crate::iqgrid) against nv
/// vectors, a row a pass, each group of 32 built once (signed levels and the scale of each run of 16) for up to 16
/// vectors. For each vector and block it forms the portable kernels' exact sum (each run's dot by its scale), then
/// acc = fma(d x d8, sum, acc), and the type's final factor at the end. The bits are the same (parity test).
///
/// # Safety
/// FEAT_DotProd; y[v * y_stride + r] must be writable for v < nv and r < rows. (The sizes are asserted.)
#[target_feature(enable = "dotprod")]
#[allow(clippy::too_many_arguments)]
pub unsafe fn iqg_matmul(
    ty: u32,
    w: &[u8],
    row_bytes: usize,
    rows: usize,
    x: &[BlockQ8K],
    nv: usize,
    y: *mut f32,
    y_stride: usize,
) {
    let nb = x.len() / nv.max(1);
    assert!(crate::iqg_covers(ty));
    assert!(
        nv >= 1 && x.len() == nv * nb && row_bytes >= nb * crate::iqg_block_bytes(ty) && w.len() >= rows * row_bytes
    );
    // SAFETY: within this function's contract (its # Safety section above)
    unsafe {
        for r in 0..rows {
            let wr = w.as_ptr().add(r * row_bytes);
            let mut v0 = 0;
            while v0 < nv {
                let (xs, yr) = (x.as_ptr().add(v0 * nb), y.add(v0 * y_stride + r));
                // up to 16 vectors a pass, so a block is unpacked once for as many of them as the portable kernels'
                // chunk (on a Snapdragon X at 4 a pass the unpacking repeated; 16 vectors ran 0.8-0.9x the portable)
                let n = match nv - v0 {
                    1 => 1,
                    2 => 2,
                    3 => 3,
                    4..=7 => 4,
                    8..=15 => 8,
                    _ => 16,
                };
                macro_rules! go {
                    ($t:literal) => {
                        match n {
                            1 => iqg_dotv::<1, $t>(wr, xs, nb, yr, y_stride),
                            2 => iqg_dotv::<2, $t>(wr, xs, nb, yr, y_stride),
                            3 => iqg_dotv::<3, $t>(wr, xs, nb, yr, y_stride),
                            4 => iqg_dotv::<4, $t>(wr, xs, nb, yr, y_stride),
                            8 => iqg_dotv::<8, $t>(wr, xs, nb, yr, y_stride),
                            _ => iqg_dotv::<16, $t>(wr, xs, nb, yr, y_stride),
                        }
                    };
                }
                match ty {
                    16 => go!(16),
                    17 => go!(17),
                    18 => go!(18),
                    22 => go!(22),
                    _ => go!(29),
                }
                v0 += n;
            }
        }
    }
}

/// iqg_matmul's pass: one row (w) of type T against NV vectors (x, nb blocks each) into y[v * y_stride].
#[inline]
#[target_feature(enable = "dotprod")]
///
/// # Safety
/// The CPU has FEAT_DotProd; w points at one row of nb blocks of type T; x at NV vectors of nb blocks, one after
/// another; y is valid for writes at v * y_stride for every v < NV.
unsafe fn iqg_dotv<const NV: usize, const T: u32>(
    w: *const u8,
    x: *const BlockQ8K,
    nb: usize,
    y: *mut f32,
    y_stride: usize,
) {
    // SAFETY: within this function's contract (its # Safety section above)
    unsafe {
        let bb = crate::iqg_block_bytes(T);
        let mut acc = [0f32; NV];
        for b in 0..nb {
            let bs = core::slice::from_raw_parts(w.add(b * bb), bb);
            let mut si = [vdupq_n_s32(0); NV];
            for g in 0..8 {
                // the group's signed levels straight into registers, built where they are used (iqg_group_regs)
                let ([q0, q1], sc) = iqg_group_regs::<T>(bs, g);
                for (v, sv) in si.iter_mut().enumerate() {
                    let xq = (*x.add(v * nb + b)).qs.as_ptr().add(32 * g);
                    if T == 16 || T == 18 {
                        // one scale for all 32: both halves summed, then one multiply (exact in int32)
                        let p = sdot(sdot(vdupq_n_s32(0), q0, vld1q_s8(xq)), q1, vld1q_s8(xq.add(16)));
                        *sv = vmlaq_n_s32(*sv, p, sc[0]);
                    } else {
                        *sv = vmlaq_n_s32(*sv, sdot(vdupq_n_s32(0), q0, vld1q_s8(xq)), sc[0]);
                        *sv = vmlaq_n_s32(*sv, sdot(vdupq_n_s32(0), q1, vld1q_s8(xq.add(16))), sc[1]);
                    }
                }
            }
            let fd = crate::f16_to_f32(crate::iqg_d::<T>(bs));
            for v in 0..NV {
                let xb = &*x.add(v * nb + b);
                acc[v] = (fd * xb.d).mul_add(vaddvq_s32(si[v]) as f32, acc[v]);
            }
        }
        for v in 0..NV {
            *y.add(v * y_stride) = acc[v] * crate::iqg_final(T);
        }
    }
}

/// Group g (32 weights) of a block of a grid IQ type T (or IQ3_S, 21) as two registers of signed weights (weights
/// 32g..32g+15 and 32g+16..32g+31, formed as iqg_dotv / iq3s_dotv form them; IQ1_M's are eight times the weight) and
/// the scale of each of the two runs of 16.
#[inline(always)]
///
/// # Safety
/// bs is one whole block of type T and g < 8 (the group's bytes and its grid entries are read).
unsafe fn iqg_group_regs<const T: u32>(bs: &[u8], g: usize) -> ([int8x16_t; 2], [i32; 2]) {
    // SAFETY: within this function's contract (its # Safety section above)
    unsafe {
        const SPREAD: [u8; 16] = [0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1];
        const BIT: [u8; 16] = [1, 2, 4, 8, 16, 32, 64, 128, 1, 2, 4, 8, 16, 32, 64, 128];
        let (sp, bit) = (vld1q_u8(SPREAD.as_ptr()), vld1q_u8(BIT.as_ptr()));
        let signed = |l: uint8x16_t, bits: u16| {
            let sv = vreinterpretq_u8_u16(vdupq_n_u16(bits));
            let m = vtstq_u8(vqtbl1q_u8(sv, sp), bit);
            vreinterpretq_s8_u8(vsubq_u8(veorq_u8(l, m), m))
        };
        // the levels go straight into registers from the grid words (crate::iqgrid::iqg_group's indices, signs and
        // scales, without its byte array: narrow stores read back as a wide load stall the core)
        use crate::quant::{iq2s_grid::IQ2S_GRID, iq2xs_grid::IQ2XS_GRID, iq2xxs_grid::IQ2XXS_GRID};
        use crate::quant::{iq3s_grid::IQ3S_GRID, iq3xxs_grid::IQ3XXS_GRID, ksigns::KSIGNS64};
        // IQ2_XXS's and IQ3_XXS's words in one load (from four bytes the compiler keeps four loads and stitches them);
        // the other types are faster from the four bytes
        let word = |at: usize| {
            if T == 16 || T == 18 {
                assert!(at + 4 <= bs.len());
                u32::from_le(core::ptr::read_unaligned(bs.as_ptr().add(at).cast::<u32>()))
            } else {
                u32::from_le_bytes([bs[at], bs[at + 1], bs[at + 2], bs[at + 3]])
            }
        };
        let u = |a: u64, b: u64| vcombine_u8(vcreate_u8(a), vcreate_u8(b));
        let w2 = |a: u32, b: u32| a as u64 | (b as u64) << 32;
        let pair = |lo: uint8x16_t, hi: uint8x16_t, s: u32| [signed(lo, s as u16), signed(hi, (s >> 16) as u16)];
        // the seven-bit sign codes as eight bytes of -1 or 1 each (KSIGNS64), one load a code, and the levels
        // multiplied by them, as ggml's and ik_llama's NEON kernels do: fewer steps than spreading the sign bits
        let s8 = |c: u32| vld1_s8(KSIGNS64.as_ptr().add((c & 127) as usize).cast());
        let mul = |l: uint8x16_t, a: u32, b: u32| vmulq_s8(vreinterpretq_s8_u8(l), vcombine_s8(s8(a), s8(b)));
        match T {
            16 => {
                let (a0, a1) = (word(2 + 8 * g), word(6 + 8 * g));
                let gr = |k: u32| IQ2XXS_GRID[((a0 >> (8 * k)) & 255) as usize];
                let ls = (2 * (a1 >> 28) + 1) as i32;
                ([mul(u(gr(0), gr(1)), a1, a1 >> 7), mul(u(gr(2), gr(3)), a1 >> 14, a1 >> 21)], [ls, ls])
            }
            17 => {
                let e = bs[66 + g] as i32;
                let q = |k: usize| u16::from_le_bytes([bs[2 + 2 * (4 * g + k)], bs[3 + 2 * (4 * g + k)]]) as u32;
                let (q0, q1, q2, q3) = (q(0), q(1), q(2), q(3));
                let gr = |v: u32| IQ2XS_GRID[(v & 511) as usize];
                (
                    [mul(u(gr(q0), gr(q1)), q0 >> 9, q1 >> 9), mul(u(gr(q2), gr(q3)), q2 >> 9, q3 >> 9)],
                    [2 * (e & 15) + 1, 2 * (e >> 4) + 1],
                )
            }
            18 => {
                let aux = word(66 + 4 * g);
                let q = |i: usize| IQ3XXS_GRID[bs[2 + 8 * g + i] as usize];
                let ls = (2 * (aux >> 28) + 1) as i32;
                let (lo, hi) = (u(w2(q(0), q(1)), w2(q(2), q(3))), u(w2(q(4), q(5)), w2(q(6), q(7))));
                ([mul(lo, aux, aux >> 7), mul(hi, aux >> 14, aux >> 21)], [ls, ls])
            }
            21 => {
                // IQ3_S: one scale for the group's 32 weights, as iq3s_dotv uses it
                let qh = bs[66 + g] as usize;
                let q = |k: usize| IQ3S_GRID[bs[2 + 8 * g + k] as usize | ((qh >> k) & 1) << 8];
                let (lo, hi) = (u(w2(q(0), q(1)), w2(q(2), q(3))), u(w2(q(4), q(5)), w2(q(6), q(7))));
                let sg = crate::iq3s_group_scale(bs, g);
                (pair(lo, hi, word(74 + 4 * g)), [sg, sg])
            }
            23 => {
                // IQ4_XS: the group's 16 bytes hold its first 16 weights in the low nibbles and the next 16 in the
                // high ones, each a level from the 16-entry table; one 6-bit scale for all 32
                let lv = vld1q_s8(crate::IQ4_LEVELS.as_ptr());
                let q = vld1q_u8(bs.as_ptr().add(8 + 16 * g));
                let (lo, hi) = (vqtbl1q_s8(lv, vandq_u8(q, vdupq_n_u8(15))), vqtbl1q_s8(lv, vshrq_n_u8::<4>(q)));
                let sh = u16::from_le_bytes([bs[2], bs[3]]) as i32;
                let sg = (((bs[4 + g / 2] >> (4 * (g % 2))) & 15) as i32 | (((sh >> (2 * g)) & 3) << 4)) - 32;
                ([lo, hi], [sg, sg])
            }
            IQ3S_LAID | IQ3XXS_LAID => {
                // IQ3_S or IQ3_XXS laid out as nibbles (iq3s_lay4, iq3xxs_lay4): IQ4_XS's lookup over the type's 16
                // signed levels, its scale 2s + 1
                let lv = vld1q_s8(if T == IQ3XXS_LAID { IQ3XXS_LAY_LEVELS.as_ptr() } else { IQ3S_LAY_LEVELS.as_ptr() });
                let q = vld1q_u8(bs.as_ptr().add(6 + 16 * g));
                let (lo, hi) = (vqtbl1q_s8(lv, vandq_u8(q, vdupq_n_u8(15))), vqtbl1q_s8(lv, vshrq_n_u8::<4>(q)));
                let sg = 1 + 2 * ((bs[2 + g / 2] >> (4 * (g % 2))) & 15) as i32;
                ([lo, hi], [sg, sg])
            }
            IQ2XXS_LAID | IQ2_LAID | IQ1M_LAID => {
                // the grid types laid out as nibbles (iq2_lay4): the same lookup, with a scale 2c + 1 for each run of
                // 16
                let lv = vld1q_s8(if T == IQ1M_LAID { IQ1M_LAY_LEVELS.as_ptr() } else { IQ2_LAY_LEVELS.as_ptr() });
                let q = vld1q_u8(bs.as_ptr().add(10 + 16 * g));
                let (lo, hi) = (vqtbl1q_s8(lv, vandq_u8(q, vdupq_n_u8(15))), vqtbl1q_s8(lv, vshrq_n_u8::<4>(q)));
                let c = bs[2 + g] as i32;
                ([lo, hi], [1 + 2 * (c & 15), 1 + 2 * (c >> 4)])
            }
            29 => {
                let (gr, sh, s) = crate::iq1m_parts(bs, g);
                let v = |a: u64, b: u64| vcombine_s8(vcreate_s8(a), vcreate_s8(b));
                let w = |i: usize| vaddq_s8(vshlq_n_s8::<3>(v(gr[i], gr[i + 1])), v(sh[i], sh[i + 1]));
                ([w(0), w(2)], [s[0] as i32, s[1] as i32])
            }
            _ => {
                // IQ2_S
                let (h, e) = (bs[66 + g] as usize, bs[74 + g] as i32);
                let gr = |k: usize| IQ2S_GRID[bs[2 + 4 * g + k] as usize | ((h << (8 - 2 * k)) & 0x300)];
                (pair(u(gr(0), gr(1)), u(gr(2), gr(3)), word(34 + 4 * g)), [1 + 2 * (e & 15), 1 + 2 * (e >> 4)])
            }
        }
    }
}

/// Rows of a grid IQ type (IQ2_XXS 16, IQ2_XS 17, IQ3_XXS 18, IQ2_S 22 or IQ1_M 29), IQ3_S (21) or IQ4_XS (23) against
/// many vectors by SMMLA, 4 rows (two 2x2 tiles) a pass, with the vectors packed as for gemm_q6k (pack_q6). Each (row,
/// vector) pair gets iqg_dotv's (iq3s_dotv's, iq4xs_dotv's) integer sum per block (each run's dot by its scale; exact,
/// so the order is free), then acc = fma(d_w * d_x, float(sum), acc), and the type's final factor at the end (none for
/// IQ3_S and IQ4_XS). The bits are the same as iqg_matmul / iq3s_matmul / iq4xs_matmul. rows must be a multiple of 4;
/// the outputs go to y[v * y_stride + r].
///
/// # Safety
/// FEAT_I8MM; w holds rows * row_bytes (row_bytes >= nb x the block size); pk is pack_q6 of nv vectors of nb blocks; y
/// is valid for writes at v * y_stride + r, and nothing else touches those elements during the call.
#[target_feature(enable = "i8mm")]
#[allow(clippy::too_many_arguments)]
pub unsafe fn gemm_iqg(
    ty: u32,
    w: &[u8],
    row_bytes: usize,
    rows: usize,
    pk: &[PackedQ6],
    nv: usize,
    nb: usize,
    y: *mut f32,
    y_stride: usize,
) {
    assert!(crate::iqg_covers(ty) || ty == 21 || ty == 23);
    // SAFETY: within this function's contract (its # Safety section above)
    unsafe {
        match ty {
            21 => gemm_iqg_t::<21>(w, row_bytes, rows, pk, nv, nb, y, y_stride),
            23 => gemm_iqg_t::<23>(w, row_bytes, rows, pk, nv, nb, y, y_stride),
            16 => gemm_iqg_t::<16>(w, row_bytes, rows, pk, nv, nb, y, y_stride),
            17 => gemm_iqg_t::<17>(w, row_bytes, rows, pk, nv, nb, y, y_stride),
            18 => gemm_iqg_t::<18>(w, row_bytes, rows, pk, nv, nb, y, y_stride),
            22 => gemm_iqg_t::<22>(w, row_bytes, rows, pk, nv, nb, y, y_stride),
            _ => gemm_iqg_t::<29>(w, row_bytes, rows, pk, nv, nb, y, y_stride),
        }
    }
}

/// gemm_iqg's type numbers for IQ3_S and IQ3_XXS laid out by iq3s_lay4 / iq3xxs_lay4 (not ggml types).
const IQ3S_LAID: u32 = 121;
const IQ3XXS_LAID: u32 = 118;

/// And for IQ2_XXS (whose two scales a group are one), IQ2_XS and IQ2_S, and IQ1_M, laid out by iq2_lay4.
const IQ2XXS_LAID: u32 = 116;
const IQ2_LAID: u32 = 122;
const IQ1M_LAID: u32 = 129;

/// gemm_iqg over rows of a grid type (ty 16, 17, 22 or 29) laid out by iq2_lay4, with gemm_iqg's bits for the source
/// rows (its final factor included).
///
/// # Safety
/// As gemm_iqg, with lay in place of w.
#[target_feature(enable = "i8mm")]
#[allow(clippy::too_many_arguments)]
pub unsafe fn gemm_iq2_lay(
    ty: u32,
    lay: &[u8],
    rows: usize,
    pk: &[PackedQ6],
    nv: usize,
    nb: usize,
    y: *mut f32,
    y_stride: usize,
) {
    let rb = nb * IQ2_LAY_BLOCK;
    // SAFETY: within this function's contract (its # Safety section above)
    unsafe {
        match ty {
            16 => gemm_iqg_t::<IQ2XXS_LAID>(lay, rb, rows, pk, nv, nb, y, y_stride),
            29 => gemm_iqg_t::<IQ1M_LAID>(lay, rb, rows, pk, nv, nb, y, y_stride),
            _ => gemm_iqg_t::<IQ2_LAID>(lay, rb, rows, pk, nv, nb, y, y_stride),
        }
    }
}

/// gemm_iqg over IQ3_S rows laid out by iq3s_lay4 (lay: rows / 4 groups of 4 * nb * IQ3S_LAY_BLOCK bytes, row r at r *
/// nb * IQ3S_LAY_BLOCK), with gemm_iqg's bits for the source rows: the same integers, scales and d.
///
/// # Safety
/// As gemm_iqg, with lay in place of w.
#[target_feature(enable = "i8mm")]
pub unsafe fn gemm_iq3s_lay(
    lay: &[u8],
    rows: usize,
    pk: &[PackedQ6],
    nv: usize,
    nb: usize,
    y: *mut f32,
    y_stride: usize,
) {
    // SAFETY: within this function's contract (its # Safety section above)
    unsafe { gemm_iqg_t::<IQ3S_LAID>(lay, nb * IQ3S_LAY_BLOCK, rows, pk, nv, nb, y, y_stride) }
}

/// gemm_iqg over IQ3_XXS rows laid out by iq3xxs_lay4, with gemm_iqg's bits for the source rows (its final factor
/// included).
///
/// # Safety
/// As gemm_iqg, with lay in place of w.
#[target_feature(enable = "i8mm")]
pub unsafe fn gemm_iq3xxs_lay(
    lay: &[u8],
    rows: usize,
    pk: &[PackedQ6],
    nv: usize,
    nb: usize,
    y: *mut f32,
    y_stride: usize,
) {
    // SAFETY: within this function's contract (its # Safety section above)
    unsafe { gemm_iqg_t::<IQ3XXS_LAID>(lay, nb * IQ3S_LAY_BLOCK, rows, pk, nv, nb, y, y_stride) }
}

/// Group k (32 weights) of two rows' blocks of type T (IQ2_XXS 16, IQ2_XS 17, IQ3_XXS 18, IQ3_S 21 or IQ2_S 22) as a
/// tile's four SMMLA operands, and each row's scales of its two runs of 16. The weights and scales are
/// iqg_group_regs', but each operand is made in place, 8 weights of row i and 8 of row j, straight from the grid.
#[inline(always)]
///
/// # Safety
/// bi and bj are whole blocks of type T, and k < 8.
unsafe fn grid_tile<const T: u32>(bi: &[u8], bj: &[u8], k: usize) -> ([int8x16_t; 4], [i32; 2], [i32; 2]) {
    use crate::quant::{iq2s_grid::IQ2S_GRID, iq2xs_grid::IQ2XS_GRID, iq2xxs_grid::IQ2XXS_GRID};
    use crate::quant::{iq3s_grid::IQ3S_GRID, iq3xxs_grid::IQ3XXS_GRID, ksigns::KSIGNS64};
    // SAFETY: within this function's contract (its # Safety section above): the reads are inside the blocks, and every
    // index is masked to its grid's (or KSIGNS64's 128) entries
    unsafe {
        assert!(bi.len() >= grid_block(T) && bj.len() >= grid_block(T) && k < 8);
        let (pi, pj) = (bi.as_ptr(), bj.as_ptr());
        let word = |p: *const u8, at: usize| u32::from_le(core::ptr::read_unaligned(p.add(at).cast::<u32>()));
        // two grid entries of 8 weights, or four of 4
        let two = |a: *const u64, b: *const u64| vreinterpretq_u8_u64(vcombine_u64(vld1_u64(a), vld1_u64(b)));
        let four = |a: *const u32, b: *const u32, c: *const u32, d: *const u32| {
            let v = vld1q_lane_u32::<1>(b, vld1q_lane_u32::<0>(a, vdupq_n_u32(0)));
            vreinterpretq_u8_u32(vld1q_lane_u32::<3>(d, vld1q_lane_u32::<2>(c, v)))
        };
        // the levels times the signs of a 7-bit code a row
        let code = |c: u32| KSIGNS64.as_ptr().cast::<u64>().add((c & 127) as usize);
        let by_code = |l: uint8x16_t, a: u32, b: u32| {
            vmulq_s8(vreinterpretq_s8_u8(l), vreinterpretq_s8_u8(two(code(a), code(b))))
        };
        // the levels with the sign bits of byte o of each row's word at `at`
        let by_bits = |at: usize| {
            let s = vld1_lane_u32::<0>(pi.add(at).cast(), vdup_n_u32(0));
            let s = vreinterpret_u8_u32(vld1_lane_u32::<1>(pj.add(at).cast(), s));
            let s = vcombine_u8(s, s);
            const BIT: [u8; 16] = [1, 2, 4, 8, 16, 32, 64, 128, 1, 2, 4, 8, 16, 32, 64, 128];
            const BYTE: [u8; 16] = [0, 0, 0, 0, 0, 0, 0, 0, 4, 4, 4, 4, 4, 4, 4, 4];
            let (bit, byte) = (vld1q_u8(BIT.as_ptr()), vld1q_u8(BYTE.as_ptr()));
            move |l: uint8x16_t, o: u8| {
                let m = vtstq_u8(vqtbl1q_u8(s, vaddq_u8(byte, vdupq_n_u8(o))), bit);
                vreinterpretq_s8_u8(vsubq_u8(veorq_u8(l, m), m))
            }
        };
        match T {
            16 => {
                let (ai, aj, ci, cj) =
                    (word(pi, 2 + 8 * k), word(pj, 2 + 8 * k), word(pi, 6 + 8 * k), word(pj, 6 + 8 * k));
                let gr = |a: u32, o: u32| IQ2XXS_GRID.as_ptr().add(((a >> (8 * o)) & 255) as usize);
                let op = |o: u32| by_code(two(gr(ai, o), gr(aj, o)), ci >> (7 * o), cj >> (7 * o));
                let s = |c: u32| [(2 * (c >> 28) + 1) as i32; 2];
                ([op(0), op(1), op(2), op(3)], s(ci), s(cj))
            }
            17 => {
                let q = |p: *const u8, o: usize| {
                    u16::from_le(core::ptr::read_unaligned(p.add(2 + 2 * (4 * k + o)).cast::<u16>())) as u32
                };
                let op = |o: usize| {
                    let (qi, qj) = (q(pi, o), q(pj, o));
                    let gr = |v: u32| IQ2XS_GRID.as_ptr().add((v & 511) as usize);
                    by_code(two(gr(qi), gr(qj)), qi >> 9, qj >> 9)
                };
                let s = |b: &[u8]| [2 * (b[66 + k] as i32 & 15) + 1, 2 * (b[66 + k] as i32 >> 4) + 1];
                ([op(0), op(1), op(2), op(3)], s(bi), s(bj))
            }
            18 => {
                let (ci, cj) = (word(pi, 66 + 4 * k), word(pj, 66 + 4 * k));
                let gr = |p: *const u8, n: usize| IQ3XXS_GRID.as_ptr().add(*p.add(2 + 8 * k + n) as usize);
                let op = |o: usize| {
                    let l = four(gr(pi, 2 * o), gr(pi, 2 * o + 1), gr(pj, 2 * o), gr(pj, 2 * o + 1));
                    by_code(l, ci >> (7 * o), cj >> (7 * o))
                };
                let s = |c: u32| [(2 * (c >> 28) + 1) as i32; 2];
                ([op(0), op(1), op(2), op(3)], s(ci), s(cj))
            }
            21 => {
                // the eight 9-bit indices of a row at once: a byte each, and a ninth bit from qh
                const BIT: [u16; 8] = [1, 2, 4, 8, 16, 32, 64, 128];
                let idx = |p: *const u8| {
                    let ninth = vtstq_u16(vdupq_n_u16(*p.add(66 + k) as u16), vld1q_u16(BIT.as_ptr()));
                    let v = vorrq_u16(vmovl_u8(vld1_u8(p.add(2 + 8 * k))), vandq_u16(ninth, vdupq_n_u16(256)));
                    let mut i = [0u16; 8];
                    vst1q_u16(i.as_mut_ptr(), v);
                    i
                };
                let (xi, xj) = (idx(pi), idx(pj));
                let gr = |x: &[u16; 8], n: usize| IQ3S_GRID.as_ptr().add(x[n] as usize);
                let signed = by_bits(74 + 4 * k);
                let op = |o: usize| {
                    let l = four(gr(&xi, 2 * o), gr(&xi, 2 * o + 1), gr(&xj, 2 * o), gr(&xj, 2 * o + 1));
                    signed(l, o as u8)
                };
                let (si, sj) = (crate::iq3s_group_scale(bi, k), crate::iq3s_group_scale(bj, k));
                ([op(0), op(1), op(2), op(3)], [si; 2], [sj; 2])
            }
            _ => {
                let gr = |b: &[u8], o: usize| {
                    let i = b[2 + 4 * k + o] as usize | (((b[66 + k] as usize) << (8 - 2 * o)) & 0x300);
                    IQ2S_GRID.as_ptr().add(i)
                };
                let signed = by_bits(34 + 4 * k);
                let op = |o: usize| signed(two(gr(bi, o), gr(bj, o)), o as u8);
                let s = |b: &[u8]| [1 + 2 * (b[74 + k] as i32 & 15), 1 + 2 * (b[74 + k] as i32 >> 4)];
                ([op(0), op(1), op(2), op(3)], s(bi), s(bj))
            }
        }
    }
}

/// The types gemm_iqg takes whose rows need no final factor.
const fn grid_plain(t: u32) -> bool {
    matches!(t, 21 | 23 | IQ3S_LAID)
}

/// The bytes of one block of a row of type t, as gemm_iqg numbers them.
const fn grid_block(t: u32) -> usize {
    match t {
        21 => crate::IQ3_S_BLOCK,
        23 => crate::IQ4_XS_BLOCK,
        IQ3S_LAID | IQ3XXS_LAID => IQ3S_LAY_BLOCK,
        IQ2XXS_LAID | IQ2_LAID | IQ1M_LAID => IQ2_LAY_BLOCK,
        _ => crate::iqg_block_bytes(t),
    }
}

/// gemm_iqg's rows for gemm_rows: rows of blocks of type T, row_bytes apart, each group built from its grid indices,
/// signs and scales (iqg_group_regs).
struct Grid<const T: u32> {
    w: *const u8,
    row_bytes: usize,
}
impl<const T: u32> Grid<T> {
    /// # Safety
    /// Quad q and block b are inside the rows, and r < 4.
    #[inline(always)]
    unsafe fn block(&self, q: usize, b: usize, r: usize) -> &[u8] {
        let bb = grid_block(T);
        // SAFETY: the caller's word that the block is inside the rows
        unsafe { core::slice::from_raw_parts(self.w.add((4 * q + r) * self.row_bytes + b * bb), bb) }
    }
}
impl<const T: u32> RowSrc for Grid<T> {
    const HALVES: bool = !(grid_plain(T) || matches!(T, 16 | 18 | IQ3XXS_LAID | IQ2XXS_LAID));
    const MIN: bool = false;
    const KEEP: bool = true;
    #[inline(always)]
    unsafe fn group(&self, q: usize, b: usize, k: usize) -> Group {
        // SAFETY: the trait's contract
        unsafe {
            let mut g = Group { a: [[vdupq_n_s8(0); 4]; 2], sc: [[vdupq_n_s32(0); 2]; 2] };
            if matches!(T, 16 | 17 | 21) {
                for t in 0..2 {
                    let (ri, rj) = (self.block(q, b, 2 * t), self.block(q, b, 2 * t + 1));
                    let (si, sj);
                    (g.a[t], si, sj) = grid_tile::<T>(ri, rj, k);
                    for h in 0..2 {
                        g.sc[h][t] = vcombine_s32(vdup_n_s32(si[h]), vdup_n_s32(sj[h]));
                    }
                }
                return g;
            }
            for t in 0..2 {
                let (ri, si) = iqg_group_regs::<T>(self.block(q, b, 2 * t), k);
                let (rj, sj) = iqg_group_regs::<T>(self.block(q, b, 2 * t + 1), k);
                for h in 0..2 {
                    (g.a[t][2 * h], g.a[t][2 * h + 1]) = pair64(ri[h], rj[h]);
                    g.sc[h][t] = vcombine_s32(vdup_n_s32(si[h]), vdup_n_s32(sj[h]));
                }
            }
            g
        }
    }
    #[inline(always)]
    unsafe fn d(&self, q: usize, b: usize) -> float32x4_t {
        // SAFETY: the trait's contract
        unsafe {
            let h = |r: usize| {
                let s = self.block(q, b, r);
                if T == 29 { crate::iqg_d::<T>(s) } else { u16::from_le_bytes([s[0], s[1]]) }
            };
            let hv = [h(0), h(1), h(2), h(3)];
            fcvtl(vld1_u16(hv.as_ptr()))
        }
    }
    #[inline(always)]
    unsafe fn mins(&self, _: usize, _: usize) -> ([int8x16_t; 2], float32x4_t) {
        unreachable!("no mins")
    }
}

#[target_feature(enable = "i8mm")]
#[allow(clippy::too_many_arguments)]
///
/// # Safety
/// The CPU has FEAT_I8MM; y is valid for writes at v * y_stride + r for every v < nv and r < rows; pk is pack_q6 of nv
/// vectors of nb blocks. (w's size is asserted here.)
unsafe fn gemm_iqg_t<const T: u32>(
    w: &[u8],
    row_bytes: usize,
    rows: usize,
    pk: &[PackedQ6],
    nv: usize,
    nb: usize,
    y: *mut f32,
    y_stride: usize,
) {
    assert!(nv > 0 && rows.is_multiple_of(4) && row_bytes >= nb * grid_block(T) && pk.len() >= pack_q6_len(nv, nb));
    assert!(w.len() >= rows * row_bytes);
    let fin = match T {
        _ if grid_plain(T) => 1.0,
        IQ3XXS_LAID => crate::iqg_final(18),
        IQ2XXS_LAID | IQ2_LAID | IQ1M_LAID => crate::iqg_final(22),
        _ => crate::iqg_final(T),
    };
    // SAFETY: within this function's contract (its # Safety section above)
    unsafe { gemm_rows(&Grid::<T> { w: w.as_ptr(), row_bytes }, fin, rows, pk, nv, nb, y, y_stride) }
}

/// Rows of Q6_K against nv vectors (x is nv x nb blocks, and vector v's outputs go to y[v * y_stride + r]), a row a
/// pass, each block unpacked once for up to 8 vectors. Each vector follows q6k_dot_rows' steps (an exact integer sum
/// per block, then acc = fma(d_w * d_x, float(sum), acc)), so the bits are the same (parity test).
///
/// # Safety
/// FEAT_DotProd; y[v * y_stride + r] must be writable for v < nv and r < rows. (The sizes are asserted.)
#[target_feature(enable = "dotprod")]
pub unsafe fn q6k_matmul(
    w: &[u8],
    row_bytes: usize,
    rows: usize,
    x: &[BlockQ8K],
    nv: usize,
    y: *mut f32,
    y_stride: usize,
) {
    let nb = x.len() / nv.max(1);
    assert!(nv >= 1 && x.len() == nv * nb && row_bytes >= nb * Q6_K_BLOCK && w.len() >= rows * row_bytes);
    // SAFETY: within this function's contract (its # Safety section above)
    unsafe {
        for r in 0..rows {
            let wr = w.as_ptr().add(r * row_bytes);
            for v0 in (0..nv).step_by(8) {
                let n = (nv - v0).min(8);
                let mut acc = [0f32; 8];
                for b in 0..nb {
                    let blk = wr.add(b * Q6_K_BLOCK);
                    let mut q = [vdupq_n_s8(0); 16];
                    q6k_unpack(blk, &mut q);
                    let sc8 = vld1q_s8(blk.add(192) as *const i8);
                    let (sl, sh) = (vmovl_s8(vget_low_s8(sc8)), vmovl_high_s8(sc8));
                    let sv = [
                        vmovl_s16(vget_low_s16(sl)),
                        vmovl_high_s16(sl),
                        vmovl_s16(vget_low_s16(sh)),
                        vmovl_high_s16(sh),
                    ];
                    let dw = crate::f16_to_f32(u16::from_le_bytes([*blk.add(208), *blk.add(209)]));
                    for (v, ac) in acc[..n].iter_mut().enumerate() {
                        let xb = &*x.as_ptr().add((v0 + v) * nb + b);
                        let red = |i: usize| {
                            let s: [int32x4_t; 4] = core::array::from_fn(|j| {
                                let g = 4 * i + j;
                                sdot(vdupq_n_s32(0), q[g], vld1q_s8(xb.qs.as_ptr().add(16 * g)))
                            });
                            vpaddq_s32(vpaddq_s32(s[0], s[1]), vpaddq_s32(s[2], s[3]))
                        };
                        let mut t = vmulq_s32(red(0), sv[0]);
                        t = vmlaq_s32(t, red(1), sv[1]);
                        t = vmlaq_s32(t, red(2), sv[2]);
                        t = vmlaq_s32(t, red(3), sv[3]);
                        *ac = (dw * xb.d).mul_add(vaddvq_s32(t) as f32, *ac);
                    }
                }
                for (v, ac) in acc[..n].iter().enumerate() {
                    *y.add((v0 + v) * y_stride + r) = *ac;
                }
            }
        }
    }
}

/// Rows of IQ4_NL against nv vectors (as q8_0_matmul): each row's nibbles are looked up once per half block for up
/// to 4 vectors, and each vector follows the steps of iq4nl_dot_rows, so the bits are the same.
///
/// # Safety
/// FEAT_DotProd; y[v * y_stride + r] must be writable for v < nv and r < rows. (The sizes are asserted.)
#[target_feature(enable = "dotprod")]
pub unsafe fn iq4nl_matmul(
    w: &[u8],
    row_bytes: usize,
    rows: usize,
    x: &[Groups32],
    nv: usize,
    y: *mut f32,
    y_stride: usize,
) {
    let nb = x.len() / nv.max(1);
    assert!(nv >= 1 && x.len() == nv * nb && row_bytes >= nb * 8 * Q4_0_BLOCK && w.len() >= rows * row_bytes);
    // SAFETY: within this function's contract (its # Safety section above)
    unsafe {
        for r in 0..rows {
            let wr = w.as_ptr().add(r * row_bytes);
            let mut v0 = 0;
            while v0 < nv {
                let (xs, yr) = (x.as_ptr().add(v0 * nb), y.add(v0 * y_stride + r));
                match nv - v0 {
                    1 => iq4nl_dotv::<1>(wr, xs, nb, yr, y_stride),
                    2 => iq4nl_dotv::<2>(wr, xs, nb, yr, y_stride),
                    3 => iq4nl_dotv::<3>(wr, xs, nb, yr, y_stride),
                    _ => iq4nl_dotv::<4>(wr, xs, nb, yr, y_stride),
                }
                v0 += 4;
            }
        }
    }
}

/// iq4nl_matmul' pass: one row (w) against NV vectors (x, nb blocks each) into y[v * y_stride].
#[inline]
#[target_feature(enable = "dotprod")]
///
/// # Safety
/// The CPU has FEAT_DotProd; w points at one row of nb * 8 IQ4_NL blocks; x at NV vectors of nb groups, one after
/// another; y is valid for writes at v * y_stride for every v < NV.
unsafe fn iq4nl_dotv<const NV: usize>(w: *const u8, x: *const Groups32, nb: usize, y: *mut f32, y_stride: usize) {
    // SAFETY: within this function's contract (its # Safety section above)
    unsafe {
        let m15 = vdupq_n_u8(15);
        let lv = vld1q_s8(IQ4NL_LEVELS.as_ptr());
        let mut acc = [[vdupq_n_f32(0.0); 2]; NV];
        for b in 0..nb {
            let wb = w.add(b * 8 * Q4_0_BLOCK);
            let (d0, d1) = q4_0_scales(wb);
            let dw = [d0, d1];
            for hf in 0..2 {
                let mut q = [[vdupq_n_s8(0); 2]; 4];
                for (j, qj) in q.iter_mut().enumerate() {
                    let b8 = vld1q_u8(wb.add((4 * hf + j) * Q4_0_BLOCK + 2));
                    *qj = [vqtbl1q_s8(lv, vandq_u8(b8, m15)), vqtbl1q_s8(lv, vshrq_n_u8::<4>(b8))];
                }
                for v in 0..NV {
                    let xb = &*x.add(v * nb + b);
                    let mut s = [vdupq_n_s32(0); 4];
                    for (j, sj) in s.iter_mut().enumerate() {
                        let p = xb.qs.as_ptr().add(32 * (4 * hf + j));
                        let t = sdot(vdupq_n_s32(0), q[j][0], vld1q_s8(p));
                        *sj = sdot(t, q[j][1], vld1q_s8(p.add(16)));
                    }
                    let sum = vpaddq_s32(vpaddq_s32(s[0], s[1]), vpaddq_s32(s[2], s[3]));
                    let dx = vld1q_f32(xb.d.as_ptr().add(4 * hf));
                    acc[v][hf] = vfmaq_f32(acc[v][hf], vmulq_f32(dw[hf], dx), vcvtq_f32_s32(sum));
                }
            }
        }
        for v in 0..NV {
            *y.add(v * y_stride) = hsum4x2(acc[v][0], acc[v][1]);
        }
    }
}

/// Rows of MXFP4 against nv vectors, as iq4nl_matmul: each row's nibbles are looked up once per half block (in MXFP4's
/// levels, ggml's doubled E2M1 values) for up to 4 vectors, and each block's dot is scaled by its halved E8M0 scale
/// (crate::e8m0_half) times the activations' group scale. Every vector of a row follows the same steps, so the bits do
/// not depend on how many vectors are in the call.
///
/// # Safety
/// FEAT_DotProd; y[v * y_stride + r] must be writable for v < nv and r < rows. (The sizes are asserted.)
#[target_feature(enable = "dotprod")]
pub unsafe fn mxfp4_matmul(
    w: &[u8],
    row_bytes: usize,
    rows: usize,
    x: &[Groups32],
    nv: usize,
    y: *mut f32,
    y_stride: usize,
) {
    let nb = x.len() / nv.max(1);
    assert!(nv >= 1 && x.len() == nv * nb && row_bytes >= nb * 8 * crate::MXFP4_BLOCK && w.len() >= rows * row_bytes);
    // SAFETY: within this function's contract (its # Safety section above)
    unsafe {
        for r in 0..rows {
            let wr = w.as_ptr().add(r * row_bytes);
            let mut v0 = 0;
            while v0 < nv {
                let (xs, yr) = (x.as_ptr().add(v0 * nb), y.add(v0 * y_stride + r));
                match nv - v0 {
                    1 => mxfp4_dotv::<1>(wr, xs, nb, yr, y_stride),
                    2 => mxfp4_dotv::<2>(wr, xs, nb, yr, y_stride),
                    3 => mxfp4_dotv::<3>(wr, xs, nb, yr, y_stride),
                    _ => mxfp4_dotv::<4>(wr, xs, nb, yr, y_stride),
                }
                v0 += 4;
            }
        }
    }
}

/// mxfp4_matmul's pass: one row (w) against NV vectors (x, nb groups of 256 each) into y[v * y_stride].
#[inline]
#[target_feature(enable = "dotprod")]
///
/// # Safety
/// The CPU has FEAT_DotProd; w points at one row of nb * 8 MXFP4 blocks; x at NV vectors of nb groups, one after
/// another; y is valid for writes at v * y_stride for every v < NV.
unsafe fn mxfp4_dotv<const NV: usize>(w: *const u8, x: *const Groups32, nb: usize, y: *mut f32, y_stride: usize) {
    const B: usize = crate::MXFP4_BLOCK;
    // SAFETY: within this function's contract (its # Safety section above)
    unsafe {
        let m15 = vdupq_n_u8(15);
        let lv = vld1q_s8(crate::MXFP4_LEVELS.as_ptr());
        let mut acc = [[vdupq_n_f32(0.0); 2]; NV];
        for b in 0..nb {
            let wb = w.add(b * 8 * B);
            let sc: [f32; 8] = core::array::from_fn(|k| crate::e8m0_half(*wb.add(k * B)));
            let dw = [vld1q_f32(sc.as_ptr()), vld1q_f32(sc.as_ptr().add(4))];
            for hf in 0..2 {
                let mut q = [[vdupq_n_s8(0); 2]; 4];
                for (j, qj) in q.iter_mut().enumerate() {
                    let b8 = vld1q_u8(wb.add((4 * hf + j) * B + 1));
                    *qj = [vqtbl1q_s8(lv, vandq_u8(b8, m15)), vqtbl1q_s8(lv, vshrq_n_u8::<4>(b8))];
                }
                for v in 0..NV {
                    let xb = &*x.add(v * nb + b);
                    let mut s = [vdupq_n_s32(0); 4];
                    for (j, sj) in s.iter_mut().enumerate() {
                        let p = xb.qs.as_ptr().add(32 * (4 * hf + j));
                        let t = sdot(vdupq_n_s32(0), q[j][0], vld1q_s8(p));
                        *sj = sdot(t, q[j][1], vld1q_s8(p.add(16)));
                    }
                    let sum = vpaddq_s32(vpaddq_s32(s[0], s[1]), vpaddq_s32(s[2], s[3]));
                    let dx = vld1q_f32(xb.d.as_ptr().add(4 * hf));
                    acc[v][hf] = vfmaq_f32(acc[v][hf], vmulq_f32(dw[hf], dx), vcvtq_f32_s32(sum));
                }
            }
        }
        for v in 0..NV {
            *y.add(v * y_stride) = hsum4x2(acc[v][0], acc[v][1]);
        }
    }
}

/// q6k_dot_rows' pass: R rows (at w, w + row_bytes, ..) into y[0..R].
#[inline]
#[target_feature(enable = "dotprod")]
///
/// # Safety
/// The CPU has FEAT_DotProd; w points at R rows row_bytes apart, each holding x.len() Q6_K blocks; y is valid for
/// writes of R values.
unsafe fn q6k_dotr<const R: usize>(w: *const u8, row_bytes: usize, x: &[BlockQ8K], y: *mut f32) {
    // SAFETY: within this function's contract (its # Safety section above)
    unsafe {
        let mut acc = [0f32; R];
        for (b, xb) in x.iter().enumerate() {
            let a: [int8x16_t; 16] = core::array::from_fn(|g| vld1q_s8(xb.qs.as_ptr().add(16 * g)));
            for (i, ac) in acc.iter_mut().enumerate() {
                let blk = w.add(i * row_bytes + b * Q6_K_BLOCK);
                let mut q = [vdupq_n_s8(0); 16];
                q6k_unpack(blk, &mut q);
                // the 16 group scales as four int32 vectors. Each set of 4 groups' dots is reduced pairwise so that
                // lane j holds group 4i + j, then multiplied by its scale (exact integers)
                let sc8 = vld1q_s8(blk.add(192) as *const i8);
                let (sl, sh) = (vmovl_s8(vget_low_s8(sc8)), vmovl_high_s8(sc8));
                let sv =
                    [vmovl_s16(vget_low_s16(sl)), vmovl_high_s16(sl), vmovl_s16(vget_low_s16(sh)), vmovl_high_s16(sh)];
                let s: [int32x4_t; 16] = core::array::from_fn(|g| sdot(vdupq_n_s32(0), q[g], a[g]));
                let red =
                    |i: usize| vpaddq_s32(vpaddq_s32(s[4 * i], s[4 * i + 1]), vpaddq_s32(s[4 * i + 2], s[4 * i + 3]));
                let mut t = vmulq_s32(red(0), sv[0]);
                t = vmlaq_s32(t, red(1), sv[1]);
                t = vmlaq_s32(t, red(2), sv[2]);
                t = vmlaq_s32(t, red(3), sv[3]);
                let dw = crate::f16_to_f32(u16::from_le_bytes([*blk.add(208), *blk.add(209)]));
                *ac = (dw * xb.d).mul_add(vaddvq_s32(t) as f32, *ac);
            }
        }
        for (i, ac) in acc.iter().enumerate() {
            *y.add(i) = *ac;
        }
    }
}

/// Q6_K rows against many vectors by SMMLA, 4 rows (two 2x2 tiles) a pass. For each block, each (row, vector) integer
/// sum of scale_g x sum((q - 32) a) is exact in any order, followed by one fused step per block, acc = fma(d_w * d_x,
/// float(sum), acc), as q6k_matmul does (on NEON and AVX2 alike). The bits are the same as the reference. rows must be
/// a multiple of 4; the outputs go to y[v * y_stride + r].
///
/// # Safety
/// FEAT_I8MM; w holds rows * row_bytes (row_bytes >= nb * 210); pk is pack_q6 of nv vectors of nb blocks; y is valid
/// for writes at v * y_stride + r, and nothing else touches those elements during the call.
#[target_feature(enable = "i8mm")]
pub unsafe fn gemm_q6k(
    w: &[u8],
    row_bytes: usize,
    rows: usize,
    pk: &[PackedQ6],
    nv: usize,
    nb: usize,
    y: *mut f32,
    y_stride: usize,
) {
    assert!(nv > 0 && rows.is_multiple_of(4) && row_bytes >= nb * Q6_K_BLOCK && pk.len() >= pack_q6_len(nv, nb));
    assert!(w.len() >= rows * row_bytes);
    // SAFETY: within this function's contract (its # Safety section above)
    unsafe { gemm_rows(&Own6 { w: w.as_ptr(), row_bytes }, 1.0, rows, pk, nv, nb, y, y_stride) }
}

/// gemm_q6k's rows for gemm_rows, row_bytes apart.
struct Own6 {
    w: *const u8,
    row_bytes: usize,
}
impl Own6 {
    /// Row r (0..4) of quad q's block b.
    ///
    /// # Safety
    /// The rows reach it.
    #[inline(always)]
    unsafe fn block(&self, q: usize, b: usize, r: usize) -> *const u8 {
        // SAFETY: the caller's word
        unsafe { self.w.add((4 * q + r) * self.row_bytes + b * Q6_K_BLOCK) }
    }
}
impl RowSrc for Own6 {
    const HALVES: bool = true;
    const MIN: bool = false;
    const KEEP: bool = true;
    #[inline(always)]
    unsafe fn group(&self, q: usize, b: usize, k: usize) -> Group {
        // SAFETY: the trait's contract: with k < 8 the loads are inside the blocks: the nibbles in bytes 0..128, the
        // high pairs in 128..192 and the scales in 192..208
        unsafe {
            // weights 32k..32k + 16 and the next 16 (q6k_unpack's), and the scales of the two
            let row = |r: usize| {
                let p = self.block(q, b, r);
                let (n, m) = (k / 4, k % 4);
                let half = |h: usize| {
                    let l = vld1q_u8(p.add(64 * n + 32 * (m % 2) + 16 * h));
                    let l = if m < 2 { vandq_u8(l, vdupq_n_u8(15)) } else { vshrq_n_u8::<4>(l) };
                    // the pair at bits 2m, to bits 4 and 5
                    let u = vshlq_u8(vld1q_u8(p.add(128 + 32 * n + 16 * h)), vdupq_n_s8(4 - 2 * m as i8));
                    vsubq_s8(vreinterpretq_s8_u8(vorrq_u8(l, vandq_u8(u, vdupq_n_u8(48)))), vdupq_n_s8(32))
                };
                let s = |h: usize| vdup_n_s32(*p.add(192 + 2 * k + h).cast::<i8>() as i32);
                ([half(0), half(1)], [s(0), s(1)])
            };
            let tile = |i: usize| {
                let ((ri, si), (rj, sj)) = (row(i), row(i + 1));
                let ((a0, a1), (a2, a3)) = (pair64(ri[0], rj[0]), pair64(ri[1], rj[1]));
                ([a0, a1, a2, a3], [vcombine_s32(si[0], sj[0]), vcombine_s32(si[1], sj[1])])
            };
            let ((a0, s0), (a1, s1)) = (tile(0), tile(2));
            Group { a: [a0, a1], sc: [[s0[0], s1[0]], [s0[1], s1[1]]] }
        }
    }
    #[inline(always)]
    unsafe fn d(&self, q: usize, b: usize) -> float32x4_t {
        // SAFETY: the trait's contract: the fp16 d is the block's last two bytes
        unsafe {
            let h: [u16; 4] =
                core::array::from_fn(|r| core::ptr::read_unaligned(self.block(q, b, r).add(208).cast::<u16>()));
            fcvtl(vld1_u16(h.as_ptr()))
        }
    }
    #[inline(always)]
    unsafe fn mins(&self, _: usize, _: usize) -> ([int8x16_t; 2], float32x4_t) {
        unreachable!("no mins")
    }
}

/// One pair of vectors' block packed for gemm_q45k: what pack_q6 packs (the activations as SMMLA's B, and d per lane),
/// plus the eight 32-weight sub-blocks' activation sums s (two bsums each) as SMMLA's B: h holds s >> 6 and l holds
/// s & 63, sub-blocks 0-7 of vector v0 and then of v1. |s| <= 4096, so both fit signed bytes, and a block's sum of
/// min x s is 64 x (mins . h) + (mins . l) exactly.
#[derive(Clone, Copy)]
pub struct PackedK {
    q: PackedQ6,
    h: int8x16_t,
    l: int8x16_t,
}

impl Default for PackedK {
    fn default() -> PackedK {
        // SAFETY: plain vectors, for which all-zero bits are valid
        unsafe { core::mem::zeroed() }
    }
}

/// The number of PackedK entries for nv vectors of nb blocks.
pub fn pack_k_len(nv: usize, nb: usize) -> usize {
    nv.div_ceil(2) * nb
}

/// Packs x (nv x nb blocks) for gemm_q45k: entry p * nb + b holds vectors 2p and 2p + 1 (an odd last vector is paired
/// with itself).
pub fn pack_k(x: &[BlockQ8K], nv: usize, out: &mut [PackedK]) {
    let nb = x.len() / nv;
    assert!(nv > 0 && x.len() == nv * nb && out.len() >= pack_k_len(nv, nb));
    // SAFETY: NEON is baseline on aarch64; the loads read 16 * g..16 * g + 16 (g < 16) of a block's 256-byte qs, its 16
    // bsums, and the local array dv
    unsafe {
        for p in 0..nv.div_ceil(2) {
            let (v0, v1) = (2 * p, (2 * p + 1).min(nv - 1));
            for b in 0..nb {
                let (x0, x1) = (&x[v0 * nb + b], &x[v1 * nb + b]);
                let e = &mut out[p * nb + b];
                for g in 0..16 {
                    let (lo, hi) = pair64(vld1q_s8(x0.qs.as_ptr().add(16 * g)), vld1q_s8(x1.qs.as_ptr().add(16 * g)));
                    e.q.b[2 * g] = lo;
                    e.q.b[2 * g + 1] = hi;
                }
                let dv = [x0.d, x1.d, x0.d, x1.d];
                e.q.d = vld1q_f32(dv.as_ptr());
                let s = |xb: &BlockQ8K| vpaddq_s16(vld1q_s16(xb.bsums.as_ptr()), vld1q_s16(xb.bsums.as_ptr().add(8)));
                let (s0, s1) = (s(x0), s(x1));
                let low = |s: int16x8_t| vmovn_s16(vandq_s16(s, vdupq_n_s16(63)));
                e.h = vcombine_s8(vshrn_n_s16::<6>(s0), vshrn_n_s16::<6>(s1));
                e.l = vcombine_s8(low(s0), low(s1));
            }
        }
    }
}

/// Q4_K (five = false) or Q5_K rows against many vectors by SMMLA, 4 rows (two 2x2 tiles) a pass. Every (row, vector)
/// pair gets the same integer sums as q45k_vec_dot (sumi from the scales, summs from the mins; integer, so their order
/// is free) and the same two fused f32 chains, d d_x sumi and dmin d_x summs, subtracted at the end. The bits are the
/// same as q45k_matmul. rows must be a multiple of 4; the outputs go to y[v * y_stride + r].
///
/// # Safety
/// FEAT_I8MM; w holds rows * row_bytes (row_bytes >= nb x the block size); pk is pack_k of nv vectors of nb blocks; y
/// is valid for writes at v * y_stride + r, and nothing else touches those elements during the call.
#[target_feature(enable = "i8mm")]
pub unsafe fn gemm_q45k(
    five: bool,
    w: &[u8],
    row_bytes: usize,
    rows: usize,
    pk: &[PackedK],
    nv: usize,
    nb: usize,
    y: *mut f32,
    y_stride: usize,
) {
    let bs = if five { Q5_K_BLOCK } else { Q4_K_BLOCK };
    assert!(nv > 0 && rows.is_multiple_of(4) && row_bytes >= nb * bs && pk.len() >= pack_k_len(nv, nb));
    assert!(w.len() >= rows * row_bytes);
    // SAFETY: within this function's contract (its # Safety section above)
    unsafe {
        if five {
            gemm_rows(&Own45::<true> { w: w.as_ptr(), row_bytes }, 1.0, rows, pk, nv, nb, y, y_stride)
        } else {
            gemm_rows(&Own45::<false> { w: w.as_ptr(), row_bytes }, 1.0, rows, pk, nv, nb, y, y_stride)
        }
    }
}

/// gemm_q45k's rows for gemm_rows, row_bytes apart.
struct Own45<const FIVE: bool> {
    w: *const u8,
    row_bytes: usize,
}
impl<const FIVE: bool> Own45<FIVE> {
    /// Row r (0..4) of quad q's block b.
    ///
    /// # Safety
    /// The rows reach it.
    #[inline(always)]
    unsafe fn block(&self, q: usize, b: usize, r: usize) -> *const u8 {
        // SAFETY: the caller's word
        unsafe { self.w.add((4 * q + r) * self.row_bytes + b * if FIVE { Q5_K_BLOCK } else { Q4_K_BLOCK }) }
    }
    /// The 4 rows' fp16 at byte o of block b, widened (FCVTL, exact, as f16_to_f32).
    ///
    /// # Safety
    /// As for block, with o + 2 inside it.
    #[inline(always)]
    unsafe fn halves(&self, q: usize, b: usize, o: usize) -> float32x4_t {
        // SAFETY: the caller's word
        unsafe {
            let h: [u16; 4] =
                core::array::from_fn(|r| core::ptr::read_unaligned(self.block(q, b, r).add(o).cast::<u16>()));
            fcvtl(vld1_u16(h.as_ptr()))
        }
    }
}
impl<const FIVE: bool> RowSrc for Own45<FIVE> {
    const HALVES: bool = false;
    const MIN: bool = true;
    const KEEP: bool = true;
    #[inline(always)]
    unsafe fn group(&self, q: usize, b: usize, k: usize) -> Group {
        // SAFETY: the trait's contract: with k < 8 the loads are inside the blocks: the scales in bytes 4..16, Q5_K's
        // fifth bits in 16..48, and the nibbles in the 128 bytes after those
        unsafe {
            // sub-block k's weights 0-15 and 16-31 (q45k_vec_dot's unpacking), and its scale (crate::q45k_scales)
            let row = |r: usize| {
                let p = self.block(q, b, r);
                let half = |h: usize| {
                    let n = vld1q_u8(p.add(if FIVE { 48 } else { 16 } + 32 * (k / 2) + 16 * h));
                    let v = if k.is_multiple_of(2) { vandq_u8(n, vdupq_n_u8(15)) } else { vshrq_n_u8::<4>(n) };
                    if !FIVE {
                        return vreinterpretq_s8_u8(v);
                    }
                    let f = vtstq_u8(vld1q_u8(p.add(16 + 16 * h)), vdupq_n_u8(1 << k));
                    vreinterpretq_s8_u8(vorrq_u8(v, vandq_u8(f, vdupq_n_u8(16))))
                };
                let s = |i: usize| *p.add(4 + i) as i32;
                let scale = if k < 4 { s(k) & 63 } else { (s(4 + k) & 15) | (s(k - 4) >> 6) << 4 };
                (half(0), half(1), vdup_n_s32(scale))
            };
            let tile = |i: usize| {
                let ((i0, i1, si), (j0, j1, sj)) = (row(i), row(i + 1));
                let ((a0, a1), (a2, a3)) = (pair64(i0, j0), pair64(i1, j1));
                ([a0, a1, a2, a3], vcombine_s32(si, sj))
            };
            let ((a0, s0), (a1, s1)) = (tile(0), tile(2));
            Group { a: [a0, a1], sc: [[s0, s1]; 2] }
        }
    }
    #[inline(always)]
    unsafe fn d(&self, q: usize, b: usize) -> float32x4_t {
        // SAFETY: the trait's contract
        unsafe { self.halves(q, b, 0) }
    }
    #[inline(always)]
    unsafe fn mins(&self, q: usize, b: usize) -> ([int8x16_t; 2], float32x4_t) {
        // SAFETY: the trait's contract: bytes 4..16 are the scales and mins
        unsafe {
            let mins =
                |r: usize| vld1_u8(crate::q45k_scales(&*self.block(q, b, r).add(4).cast::<[u8; 12]>()).1.as_ptr());
            let tile = |i: usize| vreinterpretq_s8_u8(vcombine_u8(mins(i), mins(i + 1)));
            ([tile(0), tile(2)], self.halves(q, b, 2))
        }
    }
}

pub use crate::lay::{IQ1M_LAY_LEVELS, IQ2_LAY_BLOCK, IQ2_LAY_LEVELS, iq2_lay4};
pub use crate::lay::{IQ3S_LAY_BLOCK, IQ3S_LAY_LEVELS, IQ3XXS_LAY_LEVELS, iq3s_lay4, iq3xxs_lay4};
pub use crate::lay::{Q3_LAY_BYTES, Q6_LAY_BYTES, q3k_lay4, q6_lay4, q45k_lay_bytes, q45k_lay4};

/// Q5_K: each operand's fifth bit (bit 4) is ORed in from the sub-block's fifth-bit register h (tile t's operand n is
/// in bit n + 4t of each byte).
#[inline(always)]
///
/// # Safety
/// None beyond its arguments: it works on registers and the array it is given.
unsafe fn fifth(o: &mut [uint8x16_t; 4], h: uint8x16_t, t: usize, b16: uint8x16_t) {
    // SAFETY: within this function's contract (its # Safety section above)
    unsafe {
        let f = if t == 0 {
            [vshlq_n_u8::<4>(h), vshlq_n_u8::<3>(h), vshlq_n_u8::<2>(h), vshlq_n_u8::<1>(h)]
        } else {
            [h, vshrq_n_u8::<1>(h), vshrq_n_u8::<2>(h), vshrq_n_u8::<3>(h)]
        };
        for n in 0..4 {
            o[n] = vorrq_u8(o[n], vandq_u8(f[n], b16));
        }
    }
}

/// gemm_q45k over rows laid out by q45k_lay4 (rows / 4 groups of nb * q45k_lay_bytes(five) bytes), with nothing left to
/// unpack but a mask and a shift (and Q5_K's fifth bit), and the scales already bytes. For each block and (row, vector)
/// it forms the same exact integers isum and imin, takes the same two fused steps, and goes through the blocks in the
/// same order, so the bits are the same as gemm_q45k. gemm_rows takes a quad against four pairs of vectors at a time,
/// with their sums in registers. rows must be a multiple of 4; the outputs go to y[v * y_stride + r].
///
/// # Safety
/// FEAT_I8MM; w holds rows / 4 laid-out quads; pk is pack_k of nv vectors of nb blocks; y is valid for writes at v *
/// y_stride + r, and nothing else touches those elements during the call.
#[target_feature(enable = "i8mm")]
pub unsafe fn gemm_q45k_lay(
    five: bool,
    w: &[u8],
    rows: usize,
    pk: &[PackedK],
    nv: usize,
    nb: usize,
    y: *mut f32,
    y_stride: usize,
) {
    let quad = nb * q45k_lay_bytes(five);
    assert!(nv > 0 && rows.is_multiple_of(4) && pk.len() >= pack_k_len(nv, nb) && w.len() >= rows / 4 * quad);
    // SAFETY: within this function's contract (its # Safety section above)
    unsafe {
        if five {
            gemm_rows(&K45::<true> { w: w.as_ptr(), quad }, 1.0, rows, pk, nv, nb, y, y_stride)
        } else {
            gemm_rows(&K45::<false> { w: w.as_ptr(), quad }, 1.0, rows, pk, nv, nb, y, y_stride)
        }
    }
}

/// Rows laid out by q45k_lay4 against 1-3 vectors by SDOT, 4 rows a pass with one row per lane. Each tile register is
/// dotted against the vector's 8 bytes twice over ([x0-7, x0-7], with lanes 0-1 for row i and 2-3 for row j), and one
/// pairwise add leaves the 4 rows' exact sub-block sums. For each (row, vector) and block it forms the same integers
/// isum and imin and takes the same two fused steps as q45k_matmul, so the bits are the same. The outputs go to
/// y[v * y_stride + r].
///
/// # Safety
/// FEAT_DotProd; w holds rows / 4 laid-out quads of x.len() / nv blocks; rows is a multiple of 4; 1 <= nv <= 3; y is
/// valid for writes at v * y_stride + r, and nothing else touches those elements during the call.
#[target_feature(enable = "dotprod")]
pub unsafe fn q45k_lay_matmul(
    five: bool,
    w: &[u8],
    rows: usize,
    x: &[BlockQ8K],
    nv: usize,
    y: *mut f32,
    y_stride: usize,
) {
    let nb = x.len() / nv;
    assert!(
        rows.is_multiple_of(4)
            && (1..=3).contains(&nv)
            && x.len() == nv * nb
            && w.len() >= rows / 4 * nb * q45k_lay_bytes(five)
    );
    // SAFETY: within this function's contract (its # Safety section above)
    unsafe {
        match (five, nv) {
            (false, 1) => q45k_lay_pass::<false, 1>(w, rows, x, nb, y, y_stride),
            (false, 2) => q45k_lay_pass::<false, 2>(w, rows, x, nb, y, y_stride),
            (false, _) => q45k_lay_pass::<false, 3>(w, rows, x, nb, y, y_stride),
            (true, 1) => q45k_lay_pass::<true, 1>(w, rows, x, nb, y, y_stride),
            (true, 2) => q45k_lay_pass::<true, 2>(w, rows, x, nb, y, y_stride),
            (true, _) => q45k_lay_pass::<true, 3>(w, rows, x, nb, y, y_stride),
        }
    }
}

#[target_feature(enable = "dotprod")]
///
/// # Safety
/// The CPU has FEAT_DotProd; w holds rows / 4 quads of q45k_lay4's layout for nb blocks; x holds NV vectors of nb
/// blocks; y is valid for writes at v * y_stride + r for every v < NV and r < rows.
unsafe fn q45k_lay_pass<const FIVE: bool, const NV: usize>(
    w: &[u8],
    rows: usize,
    x: &[BlockQ8K],
    nb: usize,
    y: *mut f32,
    y_stride: usize,
) {
    let lb = q45k_lay_bytes(FIVE);
    let quad = nb * lb;
    // SAFETY: within this function's contract (its # Safety section above)
    unsafe {
        let (m15, b16) = (vdupq_n_u8(15), vdupq_n_u8(16));
        for r0 in (0..rows).step_by(4) {
            let base = w.as_ptr().add(r0 / 4 * quad);
            let mut acc = [vdupq_n_f32(0.0); NV];
            let mut accm = [vdupq_n_f32(0.0); NV];
            for b in 0..nb {
                let g = base.add(b * lb);
                let mut isum = [vdupq_n_s32(0); NV];
                let mut imin = [vdupq_n_s32(0); NV];
                for k in 0..8 {
                    // the 4 rows' scale and min as lanes [r0 r1 r2 r3] (the layout holds each twice)
                    let lanes = |o: usize| {
                        let s = vmovl_u8(vreinterpret_u8_u32(vld1_dup_u32(g.add(o) as *const u32)));
                        vreinterpretq_s32_u32(vmovl_u16(vget_low_u16(s)))
                    };
                    let (sc, mn) = (lanes(16 + 4 * k), lanes(48 + 4 * k));
                    let hq = if FIVE { vld1q_u8(g.add(592 + 16 * k)) } else { vdupq_n_u8(0) };
                    let mut a = [[vdupq_n_s8(0); 4]; 2];
                    for (t, at) in a.iter_mut().enumerate() {
                        let wp = g.add(80 + (2 * k + t) * 32);
                        let (r1, r2) = (vld1q_u8(wp), vld1q_u8(wp.add(16)));
                        let mut o = [vandq_u8(r1, m15), vshrq_n_u8::<4>(r1), vandq_u8(r2, m15), vshrq_n_u8::<4>(r2)];
                        if FIVE {
                            fifth(&mut o, hq, t, b16);
                        }
                        *at = [
                            vreinterpretq_s8_u8(o[0]),
                            vreinterpretq_s8_u8(o[1]),
                            vreinterpretq_s8_u8(o[2]),
                            vreinterpretq_s8_u8(o[3]),
                        ];
                    }
                    for v in 0..NV {
                        let xb = x.get_unchecked(v * nb + b);
                        let xp = xb.qs.as_ptr().add(32 * k);
                        let dup = |o: usize| vreinterpretq_s8_s64(vld1q_dup_s64(xp.add(o) as *const i64));
                        let (x0, x1, x2, x3) = (dup(0), dup(8), dup(16), dup(24));
                        let s =
                            sdot(sdot(sdot(sdot(vdupq_n_s32(0), a[0][0], x0), a[0][1], x1), a[0][2], x2), a[0][3], x3);
                        let t =
                            sdot(sdot(sdot(sdot(vdupq_n_s32(0), a[1][0], x0), a[1][1], x1), a[1][2], x2), a[1][3], x3);
                        isum[v] = vmlaq_s32(isum[v], vpaddq_s32(s, t), sc);
                        let bs = xb.bsums[2 * k] as i32 + xb.bsums[2 * k + 1] as i32;
                        imin[v] = vmlaq_s32(imin[v], mn, vdupq_n_s32(bs));
                    }
                }
                let (d, dm) = (fcvtl(vld1_u16(g as *const u16)), fcvtl(vld1_u16(g.add(8) as *const u16)));
                for v in 0..NV {
                    let xd = x.get_unchecked(v * nb + b).d;
                    acc[v] = vfmaq_f32(acc[v], vmulq_n_f32(d, xd), vcvtq_f32_s32(isum[v]));
                    accm[v] = vfmaq_f32(accm[v], vmulq_n_f32(dm, xd), vcvtq_f32_s32(imin[v]));
                }
            }
            for v in 0..NV {
                vst1q_f32(y.add(v * y_stride + r0), vsubq_f32(acc[v], accm[v]));
            }
        }
    }
}

/// A tile's sums of min x activation sum for one pair of vectors, from its rows' mins ([row i k0-7, row j k0-7], 0..63)
/// and the pair's packed sums (PackedK's h and l): exact.
#[inline]
#[target_feature(enable = "i8mm")]
///
/// # Safety
/// The CPU must have FEAT_I8MM; it works on registers only.
unsafe fn min_sums(mn: int8x16_t, h: int8x16_t, l: int8x16_t) -> int32x4_t {
    // SAFETY: within this function's contract (its # Safety section above)
    unsafe { smmla(vshlq_n_s32::<6>(smmla(vdupq_n_s32(0), mn, h)), mn, l) }
}

/// A group of 32 weights of a quad's 4 rows: a[t] is tile t's (rows 2t and 2t + 1) SMMLA A operands as signed bytes, 8
/// weights of each of its rows an operand, and sc[h][t] its scales for half h as lanes [s_i, s_i, s_j, s_j].
#[derive(Clone, Copy)]
struct Group {
    a: [[int8x16_t; 4]; 2],
    sc: [[int32x4_t; 2]; 2],
}

/// Rows of 256-weight blocks as gemm_rows takes them, a quad (4 rows) at a time.
trait RowSrc {
    /// Whether each half of a group has its own scale; otherwise sc[0] is for all 32 weights and sc[1] is not read.
    const HALVES: bool;
    /// Whether the blocks have mins (Q4_K, Q5_K), whose sums go on a chain of their own.
    const MIN: bool;
    /// Whether the operands take enough work to make that they are kept for the vectors after the first four pairs.
    const KEEP: bool;
    /// Group k of block b of quad q.
    ///
    /// # Safety
    /// The rows reach quad q and block b, and k < 8.
    unsafe fn group(&self, q: usize, b: usize, k: usize) -> Group;
    /// The 4 rows' d of block b of quad q.
    ///
    /// # Safety
    /// The rows reach quad q and block b.
    unsafe fn d(&self, q: usize, b: usize) -> float32x4_t;
    /// The two tiles' mins as min_sums takes them, and the 4 rows' dmin (MIN only).
    ///
    /// # Safety
    /// The rows reach quad q and block b.
    unsafe fn mins(&self, q: usize, b: usize) -> ([int8x16_t; 2], float32x4_t);
}

/// q45k_lay4's layout, quad bytes a quad.
struct K45<const FIVE: bool> {
    w: *const u8,
    quad: usize,
}
impl<const FIVE: bool> RowSrc for K45<FIVE> {
    const HALVES: bool = false;
    const MIN: bool = true;
    const KEEP: bool = FIVE;
    #[inline(always)]
    unsafe fn group(&self, q: usize, b: usize, k: usize) -> Group {
        // SAFETY: the trait's contract: with k < 8 the operands' loads end by 80 + 15 * 32 + 32 = 592 and Q5_K's fifth
        // bits by 592 + 7 * 16 + 16 = 720, and bytes 16..48 are the scales
        unsafe {
            let g = self.w.add(q * self.quad + b * q45k_lay_bytes(FIVE));
            let m15 = vdupq_n_u8(15);
            let ops = |t: usize| {
                let wp = g.add(80 + (2 * k + t) * 32);
                let (r1, r2) = (vld1q_u8(wp), vld1q_u8(wp.add(16)));
                let mut o = [vandq_u8(r1, m15), vshrq_n_u8::<4>(r1), vandq_u8(r2, m15), vshrq_n_u8::<4>(r2)];
                if FIVE {
                    fifth(&mut o, vld1q_u8(g.add(592 + 16 * k)), t, vdupq_n_u8(16));
                }
                [
                    vreinterpretq_s8_u8(o[0]),
                    vreinterpretq_s8_u8(o[1]),
                    vreinterpretq_s8_u8(o[2]),
                    vreinterpretq_s8_u8(o[3]),
                ]
            };
            // bytes [r0 r1 r2 r3] go to the tile lanes [r0 r0 r1 r1] and [r2 r2 r3 r3]
            let v = vmovl_u8(vreinterpret_u8_u32(vld1_dup_u32(g.add(16 + 4 * k) as *const u32)));
            let z = vzip1q_u16(v, v);
            let sc = [vreinterpretq_s32_u32(vmovl_u16(vget_low_u16(z))), vreinterpretq_s32_u32(vmovl_high_u16(z))];
            Group { a: [ops(0), ops(1)], sc: [sc; 2] }
        }
    }
    #[inline(always)]
    unsafe fn d(&self, q: usize, b: usize) -> float32x4_t {
        // SAFETY: the trait's contract: bytes 0..8 are the four d
        unsafe { fcvtl(vld1_u16(self.w.add(q * self.quad + b * q45k_lay_bytes(FIVE)) as *const u16)) }
    }
    #[inline(always)]
    unsafe fn mins(&self, q: usize, b: usize) -> ([int8x16_t; 2], float32x4_t) {
        // SAFETY: the trait's contract: bytes 48..80 are the mins, sub-block after sub-block, and 8..16 the four dmin
        unsafe {
            let g = self.w.add(q * self.quad + b * q45k_lay_bytes(FIVE));
            let m = vld4_u8(g.add(48));
            let tile = |i: uint8x8_t, j: uint8x8_t| vreinterpretq_s8_u8(vcombine_u8(i, j));
            ([tile(m.0, m.1), tile(m.2, m.3)], fcvtl(vld1_u16(g.add(8) as *const u16)))
        }
    }
}

/// q6_lay4's layout (Q3 = false) and q3k_lay4's, quad bytes a quad.
struct K6<const Q3: bool> {
    w: *const u8,
    quad: usize,
}
impl<const Q3: bool> K6<Q3> {
    const LB: usize = if Q3 { Q3_LAY_BYTES } else { Q6_LAY_BYTES };
}
impl<const Q3: bool> RowSrc for K6<Q3> {
    const HALVES: bool = true;
    const MIN: bool = false;
    const KEEP: bool = true;
    #[inline(always)]
    unsafe fn group(&self, q: usize, b: usize, k: usize) -> Group {
        // SAFETY: the trait's contract is q6_lay_ops' and q3_lay_ops', and bytes 8..72 are the int8 scales
        unsafe {
            let g = self.w.add(q * self.quad + b * Self::LB);
            let half = |h: usize, t: usize| {
                if Q3 { q3_lay_ops(g, 2 * k + h, t) } else { q6_lay_ops(g, 2 * k + h, t) }
            };
            let ops = |t: usize| {
                let ([o0, o1], [o2, o3]) = (half(0, t), half(1, t));
                [o0, o1, o2, o3]
            };
            let scales = |h: usize| {
                let v = vmovl_s8(vreinterpret_s8_u32(vld1_dup_u32(g.add(8 + 4 * (2 * k + h)) as *const u32)));
                let z = vzip1q_s16(v, v);
                [vmovl_s16(vget_low_s16(z)), vmovl_high_s16(z)]
            };
            Group { a: [ops(0), ops(1)], sc: [scales(0), scales(1)] }
        }
    }
    #[inline(always)]
    unsafe fn d(&self, q: usize, b: usize) -> float32x4_t {
        // SAFETY: the trait's contract: bytes 0..8 are the four d
        unsafe { fcvtl(vld1_u16(self.w.add(q * self.quad + b * Self::LB) as *const u16)) }
    }
    #[inline(always)]
    unsafe fn mins(&self, _: usize, _: usize) -> ([int8x16_t; 2], float32x4_t) {
        unreachable!("no mins")
    }
}

/// One block of a quad as RowSrc gave it.
struct Quad {
    a: [[[int8x16_t; 4]; 2]; 8],
    sc: [[[int32x4_t; 2]; 2]; 8],
    mn: [int8x16_t; 2],
    d: float32x4_t,
    dm: float32x4_t,
}

/// S's quads from q0 on, kept in buf (nb blocks a quad) as they are made (MAKE), or read back from there.
struct Kept<'a, S: RowSrc, const MAKE: bool> {
    src: &'a S,
    buf: *mut Quad,
    q0: usize,
    nb: usize,
}
impl<S: RowSrc, const MAKE: bool> Kept<'_, S, MAKE> {
    /// # Safety
    /// buf holds block b of quad q.
    #[inline(always)]
    unsafe fn at(&self, q: usize, b: usize) -> *mut Quad {
        // SAFETY: the caller's word
        unsafe { self.buf.add((q - self.q0) * self.nb + b) }
    }
}
impl<S: RowSrc, const MAKE: bool> RowSrc for Kept<'_, S, MAKE> {
    const HALVES: bool = S::HALVES;
    const MIN: bool = S::MIN;
    const KEEP: bool = false;
    #[inline(always)]
    unsafe fn group(&self, q: usize, b: usize, k: usize) -> Group {
        // SAFETY: the trait's contract, and buf has room for the quad; only places inside a Quad are read or written
        unsafe {
            let at = self.at(q, b);
            let a = (&raw mut (*at).a).cast::<[[int8x16_t; 4]; 2]>().add(k);
            let sc = (&raw mut (*at).sc).cast::<[[int32x4_t; 2]; 2]>().add(k);
            if MAKE {
                let g = self.src.group(q, b, k);
                *a = g.a;
                (*sc)[0] = g.sc[0];
                if S::HALVES {
                    (*sc)[1] = g.sc[1];
                }
                return g;
            }
            Group { a: *a, sc: [(*sc)[0], if S::HALVES { (*sc)[1] } else { (*sc)[0] }] }
        }
    }
    #[inline(always)]
    unsafe fn d(&self, q: usize, b: usize) -> float32x4_t {
        // SAFETY: as for group
        unsafe {
            let at = self.at(q, b);
            if MAKE {
                (*at).d = self.src.d(q, b);
            }
            (*at).d
        }
    }
    #[inline(always)]
    unsafe fn mins(&self, q: usize, b: usize) -> ([int8x16_t; 2], float32x4_t) {
        // SAFETY: as for group
        unsafe {
            let at = self.at(q, b);
            if MAKE {
                ((*at).mn, (*at).dm) = self.src.mins(q, b);
            }
            ((*at).mn, (*at).dm)
        }
    }
}

/// A pair of vectors' packed block as gemm_rows reads it.
trait RowPack {
    fn q(&self) -> &PackedQ6;
    /// The activation sums as min_sums takes them (rows with mins only).
    fn sums(&self) -> (int8x16_t, int8x16_t);
}
impl RowPack for PackedQ6 {
    #[inline(always)]
    fn q(&self) -> &PackedQ6 {
        self
    }
    #[inline(always)]
    fn sums(&self) -> (int8x16_t, int8x16_t) {
        unreachable!("no mins")
    }
}
impl RowPack for PackedK {
    #[inline(always)]
    fn q(&self) -> &PackedQ6 {
        &self.q
    }
    #[inline(always)]
    fn sums(&self) -> (int8x16_t, int8x16_t) {
        (self.h, self.l)
    }
}

/// The SMMLA body of the 256-weight blocks: a quad against four pairs of vectors at a time (2 x 4 tiles), whose
/// integer sums stay in registers through each block and whose float chains go from the row's first block to its last
/// before anything is stored to y. The first four pairs take up to 16 rows, then the next four, so the weights and the
/// vectors are both read from L1 after their first pass; with S::KEEP the operands the first pairs' pass makes are kept
/// for the others. For each block and (row, vector) the integer sum is exact, so its order is free, and the fused steps
/// (d's chain, and with S::MIN the mins' own, taken off at the end) go through the blocks in order. Each output is then
/// multiplied by fin (the grid types' final factor, else 1).
///
/// # Safety
/// The CPU has FEAT_I8MM; src has rows / 4 quads of nb blocks; pk holds nv vectors (nv > 0) of nb blocks; y is valid
/// for writes at v * y_stride + r for every v < nv and r < rows.
#[target_feature(enable = "i8mm")]
unsafe fn gemm_rows<S: RowSrc, E: RowPack>(
    src: &S,
    fin: f32,
    rows: usize,
    pk: &[E],
    nv: usize,
    nb: usize,
    y: *mut f32,
    y_stride: usize,
) {
    // the blocks kept at a time (a quarter of L1 at most), on the stack unless a row is longer than that
    const BLOCKS: usize = 16;
    let np = nv.div_ceil(2);
    assert!(rows.is_multiple_of(4) && pk.len() >= np * nb);
    let keep = S::KEEP && np > 4;
    let quads = if keep { (16 / nb).clamp(1, 4) } else { 4 };
    let mut stack = core::mem::MaybeUninit::<[Quad; BLOCKS]>::uninit();
    let mut heap: Vec<Quad> = Vec::new();
    let buf = if keep && quads * nb > BLOCKS {
        heap.reserve_exact(quads * nb);
        heap.as_mut_ptr()
    } else {
        stack.as_mut_ptr().cast::<Quad>()
    };
    for q0 in (0..rows / 4).step_by(quads) {
        let qs = q0..(q0 + quads).min(rows / 4);
        let mut p = 0;
        while p < np {
            // five pairs go as three and two, not four and a lone one
            let n = if np - p == 5 { 3 } else { (np - p).min(4) };
            // SAFETY: within this function's contract (its # Safety section above); with keep, buf has room for quads *
            // nb blocks, and the first pairs' pass writes every one that the later passes read
            unsafe {
                let (pp, yp, v) = (pk.as_ptr().add(p * nb), y.add(2 * p * y_stride), nv - 2 * p);
                if !keep {
                    quads_pairs(src, qs.clone(), n, fin, pp, v, nb, yp, y_stride);
                } else if p == 0 {
                    let make = Kept::<S, true> { src, buf, q0, nb };
                    quads_pairs(&make, qs.clone(), n, fin, pp, v, nb, yp, y_stride);
                } else {
                    let kept = Kept::<S, false> { src, buf, q0, nb };
                    quads_pairs(&kept, qs.clone(), n, fin, pp, v, nb, yp, y_stride);
                }
            }
            p += n;
        }
    }
}

/// gemm_rows' quads qs against n <= 4 pairs of vectors.
///
/// # Safety
/// As for gemm_rows: pk points at the first pair's nb entries, the next pairs' following them, and y at row 0 of its
/// first vector.
#[target_feature(enable = "i8mm")]
unsafe fn quads_pairs<S: RowSrc, E: RowPack>(
    src: &S,
    qs: core::ops::Range<usize>,
    n: usize,
    fin: f32,
    pk: *const E,
    nv: usize,
    nb: usize,
    y: *mut f32,
    y_stride: usize,
) {
    for q in qs {
        // SAFETY: within this function's contract (its # Safety section above)
        unsafe {
            let yq = y.add(4 * q);
            match n {
                4 => quad_pairs::<S, E, 4>(src, q, fin, pk, nv, nb, yq, y_stride),
                3 => quad_pairs::<S, E, 3>(src, q, fin, pk, nv, nb, yq, y_stride),
                2 => quad_pairs::<S, E, 2>(src, q, fin, pk, nv, nb, yq, y_stride),
                _ => quad_pairs::<S, E, 1>(src, q, fin, pk, nv, nb, yq, y_stride),
            }
        }
    }
}

/// gemm_rows' pass: quad q against P pairs of vectors. Vector v's four outputs go to y[v * y_stride..], for v < nv (an
/// odd count's last pair is one vector twice).
///
/// # Safety
/// As for quads_pairs, with y at the quad's first row.
#[target_feature(enable = "i8mm")]
unsafe fn quad_pairs<S: RowSrc, E: RowPack, const P: usize>(
    src: &S,
    q: usize,
    fin: f32,
    pk: *const E,
    nv: usize,
    nb: usize,
    y: *mut f32,
    y_stride: usize,
) {
    // SAFETY: within this function's contract (its # Safety section above)
    unsafe {
        // [p][t]: tile t of pair p, lanes [r_i v0, r_i v1, r_j v0, r_j v1]
        let mut acc = [[vdupq_n_f32(0.0); 2]; P];
        let mut accm = [[vdupq_n_f32(0.0); 2]; P];
        for b in 0..nb {
            let e: [&E; P] = core::array::from_fn(|p| &*pk.add(p * nb + b));
            let mut isum = [[vdupq_n_s32(0); 2]; P];
            for k in 0..8 {
                let Group { a, sc } = src.group(q, b, k);
                let mut s = [[vdupq_n_s32(0); 2]; P];
                for o in 0..4 {
                    for p in 0..P {
                        let x = *e[p].q().b.get_unchecked(4 * k + o);
                        for t in 0..2 {
                            s[p][t] = smmla(s[p][t], a[t][o], x);
                        }
                    }
                    if o == 3 || S::HALVES && o == 1 {
                        let h = if S::HALVES { o / 2 } else { 0 };
                        for p in 0..P {
                            for t in 0..2 {
                                isum[p][t] = vmlaq_s32(isum[p][t], s[p][t], sc[h][t]);
                                s[p][t] = vdupq_n_s32(0);
                            }
                        }
                    }
                }
            }
            let d = src.d(q, b);
            let dt = [vzip1q_f32(d, d), vzip2q_f32(d, d)];
            for p in 0..P {
                for t in 0..2 {
                    acc[p][t] = vfmaq_f32(acc[p][t], vmulq_f32(dt[t], e[p].q().d), vcvtq_f32_s32(isum[p][t]));
                }
            }
            if S::MIN {
                let (mn, m) = src.mins(q, b);
                let mt = [vzip1q_f32(m, m), vzip2q_f32(m, m)];
                for p in 0..P {
                    let (h, l) = e[p].sums();
                    for t in 0..2 {
                        let imin = min_sums(mn[t], h, l);
                        accm[p][t] = vfmaq_f32(accm[p][t], vmulq_f32(mt[t], e[p].q().d), vcvtq_f32_s32(imin));
                    }
                }
            }
        }
        for p in 0..P {
            let [mut a, mut b] = acc[p];
            if S::MIN {
                (a, b) = (vsubq_f32(a, accm[p][0]), vsubq_f32(b, accm[p][1]));
            }
            if fin != 1.0 {
                (a, b) = (vmulq_n_f32(a, fin), vmulq_n_f32(b, fin));
            }
            // each vector's four rows together
            vst1q_f32(y.add(2 * p * y_stride), vuzp1q_f32(a, b));
            if 2 * p + 1 < nv {
                vst1q_f32(y.add((2 * p + 1) * y_stride), vuzp2q_f32(a, b));
            }
        }
    }
}

/// Group g's two A operands for tile t, from a q6_lay4 block g0 (signed, q - 32).
#[inline(always)]
///
/// # Safety
/// g0 points at one whole q6_lay4 block (repack.rs), g < 16 and t < 2.
unsafe fn q6_lay_ops(g0: *const u8, g: usize, t: usize) -> [int8x16_t; 2] {
    // SAFETY: within this function's contract (its # Safety section above)
    unsafe {
        let (m15, m48, c32) = (vdupq_n_u8(15), vdupq_n_u8(48), vdupq_n_s8(32));
        let r = vld1q_u8(g0.add(72 + (2 * g + t) * 16));
        let h = vld1q_u8(g0.add(584 + 16 * g));
        let (h0, h1) = if t == 0 {
            (vandq_u8(vshlq_n_u8::<4>(h), m48), vandq_u8(vshlq_n_u8::<2>(h), m48))
        } else {
            (vandq_u8(h, m48), vandq_u8(vshrq_n_u8::<2>(h), m48))
        };
        let o0 = vorrq_u8(vandq_u8(r, m15), h0);
        let o1 = vorrq_u8(vshrq_n_u8::<4>(r), h1);
        [vsubq_s8(vreinterpretq_s8_u8(o0), c32), vsubq_s8(vreinterpretq_s8_u8(o1), c32)]
    }
}

/// Group g's two A operands for tile t, from a q3k_lay4 block g0 (signed, the source's value: the low bits, less 4
/// where the block's bit says so).
#[inline(always)]
///
/// # Safety
/// g0 points at one whole q3k_lay4 block (repack.rs), g < 16 and t < 2.
unsafe fn q3_lay_ops(g0: *const u8, g: usize, t: usize) -> [int8x16_t; 2] {
    // SAFETY: within this function's contract (its # Safety section above)
    unsafe {
        let (m3, m4) = (vdupq_n_u8(3), vdupq_n_u8(4));
        let r = vld1q_u8(g0.add(72 + 16 * g));
        let h = vld1q_u8(g0.add(328 + 16 * (g / 2)));
        let (lo, k) = ((4 * t) as i8, (4 * (g % 2) + 2 * t) as i8);
        let o = |s: i8| {
            let l = vandq_u8(vshlq_u8(r, vdupq_n_s8(-(lo + 2 * s))), m3);
            // the operand's bit k + s, moved to bit 2 (4)
            let f = vandq_u8(vshlq_u8(h, vdupq_n_s8(2 - (k + s))), m4);
            vsubq_s8(vreinterpretq_s8_u8(l), vreinterpretq_s8_u8(f))
        };
        [o(0), o(1)]
    }
}

/// gemm_q6_lay over rows laid out by q3k_lay4 (rows / 4 groups of nb * Q3_LAY_BYTES bytes): the same body, with
/// q3_lay_ops for the operands. For each block and (row, vector) it forms q3k_matmul's exact integer sum (the scaled
/// group sums of the signed values, where q3k_matmul takes 4 x the scaled activation sums off the unsigned ones), takes
/// the same fused step and goes through the blocks in the same order, so the bits are the same as q3k_matmul's. pk is
/// pack_q6 of the vectors.
///
/// # Safety
/// As for gemm_q6_lay, with q3k_lay4's layout.
#[target_feature(enable = "i8mm")]
pub unsafe fn gemm_q3_lay(w: &[u8], rows: usize, pk: &[PackedQ6], nv: usize, nb: usize, y: *mut f32, y_stride: usize) {
    // SAFETY: within this function's contract (its # Safety section above)
    unsafe { gemm_lay16::<true>(w, rows, pk, nv, nb, y, y_stride) }
}

/// gemm_q6k over rows laid out by q6_lay4 (rows / 4 groups of nb * Q6_LAY_BYTES bytes). The operands come out of a
/// mask, a shift and an OR, and the scales are already bytes in row order. For each block and (row, vector) it forms
/// the same exact integer sum, takes the same fused step, and goes through the blocks in the same order, so the bits
/// are the same as gemm_q6k. gemm_rows takes a quad against four pairs of vectors at a time, with their sums in
/// registers. rows must be a multiple of 4; the outputs go to y[v * y_stride + r].
///
/// # Safety
/// FEAT_I8MM; w holds rows / 4 laid-out quads; pk is pack_q6 of nv vectors of nb blocks; y is valid for writes at v *
/// y_stride + r, and nothing else touches those elements during the call.
#[target_feature(enable = "i8mm")]
pub unsafe fn gemm_q6_lay(w: &[u8], rows: usize, pk: &[PackedQ6], nv: usize, nb: usize, y: *mut f32, y_stride: usize) {
    // SAFETY: within this function's contract (its # Safety section above)
    unsafe { gemm_lay16::<false>(w, rows, pk, nv, nb, y, y_stride) }
}

/// gemm_q6_lay (Q3 = false) and gemm_q3_lay (Q3 = true): their layouts keep the d values, the scales and the groups of
/// 16 weights in the same places, and differ in the operands' bits.
#[target_feature(enable = "i8mm")]
///
/// # Safety
/// The CPU has FEAT_I8MM; y is valid for writes at v * y_stride + r for every v < nv and r < rows; pk is pack_q6 of nv
/// vectors of nb blocks. (The sizes are asserted here.)
unsafe fn gemm_lay16<const Q3: bool>(
    w: &[u8],
    rows: usize,
    pk: &[PackedQ6],
    nv: usize,
    nb: usize,
    y: *mut f32,
    y_stride: usize,
) {
    let quad = nb * if Q3 { Q3_LAY_BYTES } else { Q6_LAY_BYTES };
    assert!(nv > 0 && rows.is_multiple_of(4) && pk.len() >= pack_q6_len(nv, nb) && w.len() >= rows / 4 * quad);
    // SAFETY: within this function's contract (its # Safety section above)
    unsafe { gemm_rows(&K6::<Q3> { w: w.as_ptr(), quad }, 1.0, rows, pk, nv, nb, y, y_stride) }
}

/// Rows laid out by q6_lay4 against 1-3 vectors by SDOT, 4 rows a pass with one row per lane (q45k_lay_matmul's
/// scheme). For each (row, vector) and block it forms the same exact integer sum and takes the same fused step as
/// q6k_matmul, so the bits are the same. The outputs go to y[v * y_stride + r].
///
/// # Safety
/// FEAT_DotProd; w holds rows / 4 laid-out quads of x.len() / nv blocks; rows is a multiple of 4; 1 <= nv <= 3; y is
/// valid for writes at v * y_stride + r, and nothing else touches those elements during the call.
#[target_feature(enable = "dotprod")]
pub unsafe fn q6_lay_matmul(w: &[u8], rows: usize, x: &[BlockQ8K], nv: usize, y: *mut f32, y_stride: usize) {
    let nb = x.len() / nv;
    assert!(
        rows.is_multiple_of(4)
            && (1..=3).contains(&nv)
            && x.len() == nv * nb
            && w.len() >= rows / 4 * nb * Q6_LAY_BYTES
    );
    // SAFETY: within this function's contract (its # Safety section above)
    unsafe {
        match nv {
            1 => q6_lay_pass::<1, false>(w, rows, x, nb, y, y_stride),
            2 => q6_lay_pass::<2, false>(w, rows, x, nb, y, y_stride),
            _ => q6_lay_pass::<3, false>(w, rows, x, nb, y, y_stride),
        }
    }
}

/// q6_lay_matmul over rows laid out by q3k_lay4, with q3_lay_ops for the operands: for each (row, vector) and block
/// the same exact integer sum and fused step as q3k_matmul, so the bits are the same.
///
/// # Safety
/// As for q6_lay_matmul, with q3k_lay4's layout.
#[target_feature(enable = "dotprod")]
pub unsafe fn q3k_lay_matmul(w: &[u8], rows: usize, x: &[BlockQ8K], nv: usize, y: *mut f32, y_stride: usize) {
    let nb = x.len() / nv;
    assert!(
        rows.is_multiple_of(4)
            && (1..=3).contains(&nv)
            && x.len() == nv * nb
            && w.len() >= rows / 4 * nb * Q3_LAY_BYTES
    );
    // SAFETY: within this function's contract (its # Safety section above)
    unsafe {
        match nv {
            1 => q6_lay_pass::<1, true>(w, rows, x, nb, y, y_stride),
            2 => q6_lay_pass::<2, true>(w, rows, x, nb, y, y_stride),
            _ => q6_lay_pass::<3, true>(w, rows, x, nb, y, y_stride),
        }
    }
}

/// q6_lay_matmul's pass (Q3 = false) and q3k_lay_matmul's (Q3 = true).
#[target_feature(enable = "dotprod")]
///
/// # Safety
/// The CPU has FEAT_DotProd; w holds rows / 4 quads of q6_lay4's (or with Q3 q3k_lay4's) layout for nb blocks; x holds
/// NV vectors of nb blocks; y is valid for writes at v * y_stride + r for every v < NV and r < rows.
unsafe fn q6_lay_pass<const NV: usize, const Q3: bool>(
    w: &[u8],
    rows: usize,
    x: &[BlockQ8K],
    nb: usize,
    y: *mut f32,
    y_stride: usize,
) {
    let lb = if Q3 { Q3_LAY_BYTES } else { Q6_LAY_BYTES };
    let quad = nb * lb;
    // SAFETY: within this function's contract (its # Safety section above)
    unsafe {
        for r0 in (0..rows).step_by(4) {
            let base = w.as_ptr().add(r0 / 4 * quad);
            let mut acc = [vdupq_n_f32(0.0); NV];
            for b in 0..nb {
                let g0 = base.add(b * lb);
                let mut isum = [vdupq_n_s32(0); NV];
                for g in 0..16 {
                    // the 4 rows' scales as lanes [r0 r1 r2 r3]
                    let v = vmovl_s8(vreinterpret_s8_u32(vld1_dup_u32(g0.add(8 + 4 * g) as *const u32)));
                    let sc = vmovl_s16(vget_low_s16(v));
                    let (a0, a1) = if Q3 {
                        (q3_lay_ops(g0, g, 0), q3_lay_ops(g0, g, 1))
                    } else {
                        (q6_lay_ops(g0, g, 0), q6_lay_ops(g0, g, 1))
                    };
                    for v in 0..NV {
                        let xp = x.get_unchecked(v * nb + b).qs.as_ptr().add(16 * g);
                        let dup = |o: usize| vreinterpretq_s8_s64(vld1q_dup_s64(xp.add(o) as *const i64));
                        let (x0, x1) = (dup(0), dup(8));
                        let s = sdot(sdot(vdupq_n_s32(0), a0[0], x0), a0[1], x1);
                        let t = sdot(sdot(vdupq_n_s32(0), a1[0], x0), a1[1], x1);
                        isum[v] = vmlaq_s32(isum[v], vpaddq_s32(s, t), sc);
                    }
                }
                let d = fcvtl(vld1_u16(g0 as *const u16));
                for v in 0..NV {
                    acc[v] = vfmaq_f32(acc[v], vmulq_n_f32(d, x.get_unchecked(v * nb + b).d), vcvtq_f32_s32(isum[v]));
                }
            }
            for v in 0..NV {
                vst1q_f32(y.add(v * y_stride + r0), acc[v]);
            }
        }
    }
}

/// delta_rule_f32_scalar in NEON, matching it lane for lane, four rows a pass so their chains overlap. The state is
/// read from src (a revertible block's base) when one is given, else from `state`, and written to `state` - one read
/// and one write a step instead of a copy followed by two. dim must be a multiple of 16.
#[allow(clippy::too_many_arguments)]
pub fn delta_rule_f32(
    src: Option<&[f32]>,
    state: &mut [f32],
    q: &[f32],
    k: &[f32],
    v: &[f32],
    alpha: f32,
    beta: f32,
    q_scale: f32,
    o: &mut [f32],
    dim: usize,
) {
    let rows = v.len();
    assert!(dim.is_multiple_of(16) && o.len() >= rows && state.len() >= rows * dim && q.len() >= dim && k.len() >= dim);
    assert!(src.is_none_or(|s| s.len() >= rows * dim));
    const R: usize = 4;
    let rr = rows / R * R;
    // SAFETY: NEON is baseline on aarch64, and every access is inside the asserted lengths
    unsafe {
        let mp = state.as_mut_ptr();
        let sp: *const f32 = src.map_or(mp as *const f32, |s| s.as_ptr());
        let mut j0 = 0;
        // the group size is a constant in each call of f32_rows, so its accumulators stay in registers (a group size
        // known only at run time kept them on the stack, which is much slower). The same operations per row
        while j0 < rr {
            f32_rows::<R>(sp, mp, k.as_ptr(), q.as_ptr(), v, o, j0, alpha, beta, q_scale, dim);
            j0 += R;
        }
        while j0 < rows {
            f32_rows::<1>(sp, mp, k.as_ptr(), q.as_ptr(), v, o, j0, alpha, beta, q_scale, dim);
            j0 += 1;
        }
    }
}

/// delta_rule_f32's rows j0..j0 + N.
///
/// # Safety
/// As delta_rule_f32 asserts: the rows are inside sp and mp, and k and q hold dim floats.
#[inline(always)]
#[allow(clippy::too_many_arguments)]
unsafe fn f32_rows<const N: usize>(
    sp: *const f32,
    mp: *mut f32,
    kp: *const f32,
    qp: *const f32,
    v: &[f32],
    o: &mut [f32],
    j0: usize,
    alpha: f32,
    beta: f32,
    q_scale: f32,
    dim: usize,
) {
    // SAFETY: within this function's contract (its # Safety section above)
    unsafe {
        let alpha_v = vdupq_n_f32(alpha);
        let mut a = [[vdupq_n_f32(0.0); 4]; N];
        for i in (0..dim).step_by(16) {
            let kv =
                [vld1q_f32(kp.add(i)), vld1q_f32(kp.add(i + 4)), vld1q_f32(kp.add(i + 8)), vld1q_f32(kp.add(i + 12))];
            for t in 0..N {
                let (rs, rw) = (sp.add((j0 + t) * dim + i), mp.add((j0 + t) * dim + i));
                for l in 0..4 {
                    let x = vmulq_f32(vld1q_f32(rs.add(4 * l)), alpha_v);
                    vst1q_f32(rw.add(4 * l), x);
                    a[t][l] = vfmaq_f32(a[t][l], x, kv[l]);
                }
            }
        }
        let mut delta = [vdupq_n_f32(0.0); N];
        for t in 0..N {
            let sk = hsum4x2(vaddq_f32(a[t][0], a[t][2]), vaddq_f32(a[t][1], a[t][3]));
            delta[t] = vdupq_n_f32((*v.get_unchecked(j0 + t) - sk) * beta);
        }
        let mut a = [[vdupq_n_f32(0.0); 4]; N];
        for i in (0..dim).step_by(16) {
            let kv =
                [vld1q_f32(kp.add(i)), vld1q_f32(kp.add(i + 4)), vld1q_f32(kp.add(i + 8)), vld1q_f32(kp.add(i + 12))];
            let qv =
                [vld1q_f32(qp.add(i)), vld1q_f32(qp.add(i + 4)), vld1q_f32(qp.add(i + 8)), vld1q_f32(qp.add(i + 12))];
            for t in 0..N {
                let rw = mp.add((j0 + t) * dim + i);
                for l in 0..4 {
                    let x = vfmaq_f32(vld1q_f32(rw.add(4 * l)), delta[t], kv[l]);
                    vst1q_f32(rw.add(4 * l), x);
                    a[t][l] = vfmaq_f32(a[t][l], x, qv[l]);
                }
            }
        }
        for t in 0..N {
            let sum = hsum4x2(vaddq_f32(a[t][0], a[t][2]), vaddq_f32(a[t][1], a[t][3]));
            *o.get_unchecked_mut(j0 + t) = sum * q_scale;
        }
    }
}

/// crate::delta_rule_f32_sigma on four rows at a time: one pass a row (load, the pending update, the optional fold,
/// store, and both products), with k, q and the previous k loaded once for the four rows.
#[allow(clippy::too_many_arguments)]
pub fn delta_rule_f32_sigma(
    src: Option<&[f32]>,
    state: &mut [f32],
    kp: &[f32],
    cp: &[f32],
    fold: f32,
    q: &[f32],
    k: &[f32],
    v: &[f32],
    beta: f32,
    sigma: f32,
    kq: f32,
    q_scale: f32,
    o: &mut [f32],
    c: &mut [f32],
    dim: usize,
) {
    let rows = v.len();
    assert!(dim.is_multiple_of(16) && o.len() >= rows && c.len() >= rows && cp.len() >= rows);
    assert!(state.len() >= rows * dim && q.len() >= dim && k.len() >= dim && kp.len() >= dim);
    assert!(src.is_none_or(|s| s.len() >= rows * dim));
    const R: usize = 4;
    let rr = rows / R * R;
    let s = Sig { kpp: kp.as_ptr(), kk: k.as_ptr(), qq: q.as_ptr(), fold, beta, sigma, kq, q_scale, dim };
    // SAFETY: NEON is baseline on aarch64, and every access is inside the asserted lengths
    unsafe {
        let mp = state.as_mut_ptr();
        let sp: *const f32 = src.map_or(mp as *const f32, |s| s.as_ptr());
        let mut j0 = 0;
        while j0 < rr {
            sigma_rows::<R>(&s, sp, mp, cp, v, o, c, j0);
            j0 += R;
        }
        while j0 < rows {
            sigma_rows::<1>(&s, sp, mp, cp, v, o, c, j0);
            j0 += 1;
        }
    }
}

/// delta_rule_f32_sigma's constants for one token.
struct Sig {
    kpp: *const f32,
    kk: *const f32,
    qq: *const f32,
    fold: f32,
    beta: f32,
    sigma: f32,
    kq: f32,
    q_scale: f32,
    dim: usize,
}

/// delta_rule_f32_sigma's rows j0..j0 + N (N a constant, so the accumulators stay in registers).
///
/// # Safety
/// As delta_rule_f32_sigma asserts.
#[inline(always)]
#[allow(clippy::too_many_arguments)]
unsafe fn sigma_rows<const N: usize>(
    s: &Sig,
    sp: *const f32,
    mp: *mut f32,
    cp: &[f32],
    v: &[f32],
    o: &mut [f32],
    c: &mut [f32],
    j0: usize,
) {
    // SAFETY: within this function's contract (its # Safety section above)
    unsafe {
        let folding = s.fold != 1.0;
        let fv = vdupq_n_f32(s.fold);
        let mut ak = [[vdupq_n_f32(0.0); 2]; N];
        let mut aq = [[vdupq_n_f32(0.0); 2]; N];
        let mut cv = [vdupq_n_f32(0.0); N];
        for t in 0..N {
            cv[t] = vdupq_n_f32(*cp.get_unchecked(j0 + t));
        }
        for i in (0..s.dim).step_by(8) {
            let kpv = [vld1q_f32(s.kpp.add(i)), vld1q_f32(s.kpp.add(i + 4))];
            let kv = [vld1q_f32(s.kk.add(i)), vld1q_f32(s.kk.add(i + 4))];
            let qv = [vld1q_f32(s.qq.add(i)), vld1q_f32(s.qq.add(i + 4))];
            for t in 0..N {
                let (rs, rw) = (sp.add((j0 + t) * s.dim + i), mp.add((j0 + t) * s.dim + i));
                for l in 0..2 {
                    let mut x = vfmaq_f32(vld1q_f32(rs.add(4 * l)), cv[t], kpv[l]);
                    if folding {
                        x = vmulq_f32(x, fv);
                    }
                    vst1q_f32(rw.add(4 * l), x);
                    ak[t][l] = vfmaq_f32(ak[t][l], x, kv[l]);
                    aq[t][l] = vfmaq_f32(aq[t][l], x, qv[l]);
                }
            }
        }
        for t in 0..N {
            let sk = hsum4x2(ak[t][0], ak[t][1]);
            let sq = hsum4x2(aq[t][0], aq[t][1]);
            let d = (*v.get_unchecked(j0 + t) - s.sigma * sk) * s.beta;
            *c.get_unchecked_mut(j0 + t) = d / s.sigma;
            *o.get_unchecked_mut(j0 + t) = s.sigma.mul_add(sq, d * s.kq) * s.q_scale;
        }
    }
}
