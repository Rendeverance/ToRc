//! x86mm.rs - rows against several vectors on x86-64 (AVX2, FMA, F16C, and VNNI where the CPU has it: AVX-VNNI, or
//! AVX512-VNNI on 256-bit registers).
//!
//! These are the NEON passes of neon.rs (q8_0_dotv, q4_1_dotv, iq4nl_dotv, q45k_vec_dot, q3k_dotv, iq4xs_dotv,
//! iq3s_dotv, q6k_matmul) in 256-bit registers. Each row's block is unpacked once for several vectors. For each vector,
//! each group's dot product is formed exactly as an integer, the group sums are gathered one per lane (the NEON vpaddq
//! tree, 8 wide) and weighted by the group scales as int32 (as the NEON vmulq / vmlaq do), and then the float steps the
//! bits require are applied.
//!
//! Q8_0 / Q4_1 / Q5_1 / IQ4_NL (q8_0_dotv, q4_1_dotv, iq4nl_dotv): lane k holds block position k and its exact sum,
//! acc[k] = fma(d_w[k] x g.d[k], sum, acc[k]) (Q4_1 and Q5_1 also form accm[k] = fma(m[k] x g.d[k], the activations'
//! sum, accm[k]), added afterwards), and the eight lanes are folded as ((0+4)+(2+6))+((1+5)+(3+7)) (hsum4x2). The
//! K-quants and the IQ types (q45k_vec_dot, q3k_dotv, q6k_matmul, iq4xs_dotv, iq3s_dotv): for each block, the exact sum
//! of scale_g x (group g's dot), less the offset term (for Q3_K 4, and for Q6_K 32, times the scale-weighted activation
//! sums; for Q4_K / Q5_K the mins are kept apart), then acc = fma(d_w x d8, float(sum), acc) for each vector. Integer
//! sums are exact whatever instructions compute them, so the bits are those of the NEON passes and of the reference
//! (parity test).
//!
//! References (MIT: ggml / llama.cpp, github.com/ggml-org/ggml): the block layouts and reference dot products of these
//! types; the x86 signed-by-signed byte product as |w| (unsigned) times a with w's sign put onto a (_mm256_sign_epi8,
//! as in ggml's mul_sum_i8_pairs); Q3_K's scale applied to the int16 pair sums by madd (as in ggml's AVX2
//! ggml_vec_dot_q3_K_q8_K, and likewise for Q4_K, Q5_K, Q6_K, IQ4_XS and IQ3_S); and the IQ3_S grid (iq3s_grid.rs).

use super::x86dot::fold;
use crate::{BlockQ8K, Groups32, Q8s};
use core::arch::x86_64::*;

const Q8_0_BLOCK: usize = 34;
const Q4_1_BLOCK: usize = 20;
const Q5_1_BLOCK: usize = 24;
const Q5_0_BLOCK: usize = 22;
const IQ4NL_BLOCK: usize = 18;
const Q6_K_BLOCK: usize = 210;
const Q4_K_BLOCK: usize = 144;
const Q5_K_BLOCK: usize = 176;
const IQ4NL_LEVELS: [i8; 16] = [-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113];

/// Lane k: the sum of the eight int32 lanes of s[k] (exact).
#[inline(always)]
unsafe fn sums8(s: &[__m256i; 8]) -> __m256i {
    // SAFETY: AVX2 register arithmetic, no memory touched
    unsafe {
        let a = _mm256_hadd_epi32(_mm256_hadd_epi32(s[0], s[1]), _mm256_hadd_epi32(s[2], s[3]));
        let b = _mm256_hadd_epi32(_mm256_hadd_epi32(s[4], s[5]), _mm256_hadd_epi32(s[6], s[7]));
        let lo = _mm_add_epi32(_mm256_castsi256_si128(a), _mm256_extracti128_si256::<1>(a));
        let hi = _mm_add_epi32(_mm256_castsi256_si128(b), _mm256_extracti128_si256::<1>(b));
        _mm256_set_m128i(hi, lo)
    }
}

/// Lane v: the total of t[v]'s eight int32 lanes for v < NV (0 beyond; exact). This is sums8 across the vectors, so a
/// block's float steps for all NV vectors take one instruction each, with the same per-lane steps as one vector at a
/// time.
#[inline(always)]
unsafe fn totals<const NV: usize>(t: &[__m256i; NV]) -> __m256i {
    // SAFETY: register arithmetic, no memory touched
    unsafe { sums8(&std::array::from_fn(|v| if v < NV { t[v] } else { _mm256_setzero_si256() })) }
}

/// Lane v: vector v's block-b scale (x[v * nb + b].d) for v < NV (0 beyond).
#[inline(always)]
unsafe fn d8s<const NV: usize>(x: *const BlockQ8K, nb: usize, b: usize) -> __m256 {
    // SAFETY: the caller's x holds NV vectors of nb blocks, b < nb, and d is the eight floats loaded
    unsafe {
        let d: [f32; 8] = std::array::from_fn(|v| if v < NV { (*x.add(v * nb + b)).d } else { 0.0 });
        _mm256_loadu_ps(d.as_ptr())
    }
}

/// Writes lane v of a to y[v * ys], for v < NV.
#[inline(always)]
unsafe fn store_nv<const NV: usize>(a: __m256, y: *mut f32, ys: usize) {
    // SAFETY: r is the eight floats stored, NV is at most 8, and the caller's y is writable at v * ys for v < NV
    unsafe {
        let mut r = [0f32; 8];
        _mm256_storeu_ps(r.as_mut_ptr(), a);
        for v in 0..NV {
            *y.add(v * ys) = r[v];
        }
    }
}

/// Unsigned bytes u times signed bytes s, with each four adjacent products summed into an int32 lane (SDOT's shape).
/// This is exact: the pairs fit int16 for every operand used here. VNNI: 0 = AVX2 (maddubs, then madd by ones), 1 =
/// AVX-VNNI's VPDPBUSD, 2 = the same instruction from AVX512-VNNI on 256-bit registers (AVX512VL), for the CPUs that
/// have the AVX-512 form and not the AVX one (AMD Zen 4; Intel Ice Lake to Sapphire Rapids).
#[inline(always)]
unsafe fn dot4<const VNNI: u8>(u: __m256i, s: __m256i) -> __m256i {
    // SAFETY: register arithmetic; VNNI is a form the CPU has (matmul picks it by vnni)
    unsafe {
        match VNNI {
            1 => _mm256_dpbusd_avx_epi32(_mm256_setzero_si256(), u, s),
            2 => _mm256_dpbusd_epi32(_mm256_setzero_si256(), u, s),
            _ => _mm256_madd_epi16(_mm256_maddubs_epi16(u, s), _mm256_set1_epi16(1)),
        }
    }
}

/// acc plus the int16 pair products of p and s, summed in pairs into int32 lanes (VPDPWSSD's shape; on AVX2, madd
/// then add). Exact: every caller's pair sums fit int32. VNNI as for dot4.
#[inline(always)]
unsafe fn wssd<const VNNI: u8>(acc: __m256i, p: __m256i, s: __m256i) -> __m256i {
    // SAFETY: register arithmetic; VNNI is a form the CPU has (matmul picks it by vnni)
    unsafe {
        match VNNI {
            1 => _mm256_dpwssd_avx_epi32(acc, p, s),
            2 => _mm256_dpwssd_epi32(acc, p, s),
            _ => _mm256_add_epi32(acc, _mm256_madd_epi16(p, s)),
        }
    }
}

/// A run of 16 (or 32) weights against a run of activations, whole: what quant::dots asks for, once per vector per
/// block, from code that unpacked the block already. The weights come signed out of a grid or a nibble, so this is the
/// signed-by-signed shape of the module header: |w| into the unsigned slot and w's sign carried onto the activations.
/// Exact as written: the widest operands these formats reach are 15 and 127, so a pair of products stays at 3810 in
/// int16, and madd's groups of four stay in int32. VNNI (dot4's other arm) would fold the pair and the add into one
/// instruction; it is left out here because these calls are one per 16 or 32 weights, where the pair and the add are
/// two instructions and the call's own load and store dominate.
#[inline(always)]
pub(crate) unsafe fn dot_w16(w: *const i8, a: *const i8) -> i32 {
    // SAFETY: the caller's w and a hold the 16 bytes read of each
    unsafe {
        let wv = _mm_loadu_si128(w as *const __m128i);
        let av = _mm_loadu_si128(a as *const __m128i);
        let p = _mm_maddubs_epi16(_mm_sign_epi8(wv, wv), _mm_sign_epi8(av, wv));
        let s = _mm_madd_epi16(p, _mm_set1_epi16(1));
        let s = _mm_add_epi32(s, _mm_shuffle_epi32::<0b00_11_10_01>(s));
        let s = _mm_add_epi32(s, _mm_shuffle_epi32::<0b01_00_11_10>(s));
        _mm_cvtsi128_si32(s)
    }
}

/// 16 where the weights are plain codes and never negative (Q2_K's 0..3), so the sign fold above is not needed:
/// the codes go straight into the unsigned slot. That path is decode, where a shorter chain matters more than the
/// instruction it saves.
#[inline(always)]
pub(crate) unsafe fn dot_w16u(w: *const i8, a: *const i8) -> i32 {
    // SAFETY: the caller's w and a hold the 16 bytes read of each
    unsafe {
        let p = _mm_maddubs_epi16(_mm_loadu_si128(w as *const __m128i), _mm_loadu_si128(a as *const __m128i));
        let s = _mm_madd_epi16(p, _mm_set1_epi16(1));
        let s = _mm_add_epi32(s, _mm_shuffle_epi32::<0b00_11_10_01>(s));
        let s = _mm_add_epi32(s, _mm_shuffle_epi32::<0b01_00_11_10>(s));
        _mm_cvtsi128_si32(s)
    }
}

/// 32 of them, in 256-bit registers: one maddubs, dot4's AVX2 arm, and the eight int32 lanes folded.
#[inline(always)]
pub(crate) unsafe fn dot_w32(w: *const i8, a: *const i8) -> i32 {
    // SAFETY: the caller's w and a hold the 32 bytes read of each
    unsafe {
        let wv = _mm256_loadu_si256(w as *const __m256i);
        let av = _mm256_loadu_si256(a as *const __m256i);
        let s = dot4::<0>(_mm256_sign_epi8(wv, wv), _mm256_sign_epi8(av, wv));
        let mut q = _mm_add_epi32(_mm256_castsi256_si128(s), _mm256_extracti128_si256::<1>(s));
        q = _mm_add_epi32(q, _mm_shuffle_epi32::<0b00_11_10_01>(q));
        q = _mm_add_epi32(q, _mm_shuffle_epi32::<0b01_00_11_10>(q));
        _mm_cvtsi128_si32(q)
    }
}

/// Q2_0's 64 codes - four to a byte, low bits first - written out as the integers -1..2 they stand for. The scalar
/// form is a shift, a mask and an offset per weight: 64 of them per block, which on a one-vector row (a decoded
/// token) is the whole cost of reading the block. Here it is a shift and a mask per four codes, and the four runs are
/// interleaved into the order the weights and activations are in.
///
/// The source is Q2_0's block, whose first two bytes are the scale: the codes start at `blk + 2`.
#[inline(always)]
pub(crate) unsafe fn unpack_q2_0(blk: *const u8, out: *mut i8) {
    // SAFETY: the caller's block is Q2_0's 18 bytes, of which 2..18 are read, and out takes the 64 weights written
    unsafe {
        let src = _mm_loadu_si128(blk.add(2) as *const __m128i);
        let lo3 = _mm_set1_epi8(3);
        // field g of every byte: shifting the 16-bit pair right by 2g brings bits 2g..2g+1 of its low byte to the
        // bottom, and the mask drops whatever came over from the byte above it
        let f = [
            _mm_and_si128(src, lo3),
            _mm_and_si128(_mm_srli_epi16::<2>(src), lo3),
            _mm_and_si128(_mm_srli_epi16::<4>(src), lo3),
            _mm_and_si128(_mm_srli_epi16::<6>(src), lo3),
        ];
        let a = _mm_unpacklo_epi8(f[0], f[1]);
        let b = _mm_unpacklo_epi8(f[2], f[3]);
        let c = _mm_unpackhi_epi8(f[0], f[1]);
        let d = _mm_unpackhi_epi8(f[2], f[3]);
        let one = _mm256_set1_epi8(1);
        let w0 = _mm256_sub_epi8(_mm256_setr_m128i(_mm_unpacklo_epi16(a, b), _mm_unpackhi_epi16(a, b)), one);
        let w1 = _mm256_sub_epi8(_mm256_setr_m128i(_mm_unpacklo_epi16(c, d), _mm_unpackhi_epi16(c, d)), one);
        _mm256_storeu_si256(out as *mut __m256i, w0);
        _mm256_storeu_si256(out.add(32) as *mut __m256i, w1);
    }
}

/// Q2_K's 256 codes (0..3, plain, no offset) in weight order. Its packing already keeps one weight per byte - the
/// four fields of a byte belong to the four groups of that byte's parity - so unlike Q2_0 there is nothing to
/// interleave: four shifts and masks per sixteen source bytes, and each run goes straight to its group. This mirrors
/// q2_k.rs's own chunk/half/shift reading of the block, byte for byte.
#[inline(always)]
pub(crate) unsafe fn unpack_q2_k(blk: *const u8, out: *mut i8) {
    // SAFETY: the caller's block holds its codes at 16..80, which are the bytes read, and out takes 256 (g is at most
    // 15)
    unsafe {
        let lo3 = _mm_set1_epi8(3);
        for h in 0..4usize {
            // the four 16-byte halves of the code area, which starts after the scales at blk + 16: half h carries the
            // groups (h / 2) * 8 + 2j + (h % 2) for j in 0..4
            let src = _mm_loadu_si128(blk.add(16 + 16 * h) as *const __m128i);
            for j in 0..4usize {
                let v = match j {
                    0 => _mm_and_si128(src, lo3),
                    1 => _mm_and_si128(_mm_srli_epi16::<2>(src), lo3),
                    2 => _mm_and_si128(_mm_srli_epi16::<4>(src), lo3),
                    _ => _mm_and_si128(_mm_srli_epi16::<6>(src), lo3),
                };
                let g = (h / 2) * 8 + 2 * j + (h % 2);
                _mm_storeu_si128(out.add(16 * g) as *mut __m128i, v);
            }
        }
    }
}

/// The 8 fp16 values at p + off, p + stride + off, .., widened exactly (neon.rs fcvtl_x, 8 at once).
#[inline(always)]
unsafe fn halves8(p: *const u8, stride: usize, off: usize) -> __m256 {
    // SAFETY: the caller's p holds eight blocks, stride bytes apart, with the two bytes at off inside each
    unsafe {
        let h: [u16; 8] = std::array::from_fn(|k| core::ptr::read_unaligned(p.add(k * stride + off) as *const u16));
        _mm256_cvtph_ps(_mm_loadu_si128(h.as_ptr().cast()))
    }
}

/// Software prefetch, for products over a single vector (decode) only: there each weight byte carries too little
/// arithmetic to cover the wait for memory, so while a block is multiplied, the block this many blocks further along
/// the row is asked for. With several vectors the arithmetic covers it. TORC_X86_PF_BLOCKS=<n> sets the distance
/// (default 16; 0 turns it off).
pub(crate) fn lookahead_blocks(nv: usize) -> usize {
    static N: std::sync::LazyLock<usize> =
        std::sync::LazyLock::new(|| crate::switches::num("TORC_X86_PF_BLOCKS").unwrap_or(16));
    if nv == 1 { *N } else { 0 }
}

/// Asks for the block of `len` bytes that starts `blocks` blocks after `blk`, every 64-byte line of it (nothing for 0
/// blocks). Past the row's end this is harmless: a prefetch never faults, so the address is formed with wrapping_add.
#[inline(always)]
pub(crate) unsafe fn ask_ahead(blk: *const u8, blocks: usize, len: usize) {
    if blocks == 0 {
        return;
    }
    let p = blk.wrapping_add(blocks * len);
    // SAFETY: a prefetch never faults and changes nothing the program reads; the addresses are formed with
    // wrapping_add
    unsafe {
        let mut off = 0;
        while off < len {
            _mm_prefetch::<_MM_HINT_T0>(p.wrapping_add(off) as *const i8);
            off += 64;
        }
    }
}

/// Q5_1's or IQ3_S's sign or fifth bits spread over 32 bytes: byte l takes byte l / 8 of the u32 and keeps bit l % 8
/// (as neon.rs SPREAD / BIT do), giving all ones where the bit is set.
#[inline(always)]
pub(crate) unsafe fn bits32(m: u32) -> __m256i {
    // SAFETY: AVX2 register arithmetic, no memory touched
    unsafe {
        let spread = _mm256_setr_epi8(
            0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 2, 2, 2, 2, 2, 2, 2, 2, 3, 3, 3, 3, 3, 3, 3, 3,
        );
        let bit = _mm256_set1_epi64x(0x8040201008040201u64 as i64);
        _mm256_cmpeq_epi8(_mm256_and_si256(_mm256_shuffle_epi8(_mm256_set1_epi32(m as i32), spread), bit), bit)
    }
}

// the sign codes of IQ2_XXS, IQ2_XS and IQ3_XXS as eight bytes of -1 or 1 each, so four table reads give the register
// _mm256_sign_epi8 takes
use crate::quant::ksigns::KSIGNS64 as SIGNS64;

/// IQ1_M's shifts for a group from its four shift bits (bit k for weights 8k .. 8k + 7): eight bytes of -1 where the
/// bit is set and 1 where it is not, so one load gives the register in place of four picks.
static SH16: [[u64; 4]; 16] = {
    let mut t = [[0u64; 4]; 16];
    let mut n = 0;
    while n < 16 {
        let mut k = 0;
        while k < 4 {
            t[n][k] = if (n >> k) & 1 == 1 { u64::MAX } else { 0x0101_0101_0101_0101 };
            k += 1;
        }
        n += 1;
    }
    t
};

/// IQ1_M group g as [|w|, w, the int16 scale of each run of sixteen (low 128 bits for weights 0-15)], with w = 8 x
/// grid + shift (never 0) made in a register: crate::iq1m_parts' values, its shifts from SH16 in one load.
#[inline(always)]
pub(crate) unsafe fn iq1m_group_reg(blk: &[u8], g: usize) -> [__m256i; 3] {
    use crate::quant::iq1s_grid::IQ1S_GRID;
    // SAFETY: the one load is a whole entry of SH16 (32 bytes); blk, the grid and SH16 are indexed with their bounds
    // checked
    unsafe {
        let (h0, h1) = (blk[32 + 2 * g] as usize, blk[33 + 2 * g] as usize);
        let gr = |k: usize, h: usize| IQ1S_GRID[blk[4 * g + k] as usize | ((h << (8 - 4 * (k % 2))) & 0x700)] as i64;
        let grid = _mm256_set_epi64x(gr(3, h1), gr(2, h1), gr(1, h0), gr(0, h0));
        let n = ((h0 >> 3) & 1) | ((h0 >> 6) & 2) | ((h1 >> 1) & 4) | ((h1 >> 4) & 8);
        let sh = _mm256_loadu_si256(SH16[n].as_ptr().cast());
        let g2 = _mm256_add_epi8(grid, grid);
        let g4 = _mm256_add_epi8(g2, g2);
        let w8 = _mm256_add_epi8(_mm256_add_epi8(g4, g4), sh);
        let e = u16::from_le_bytes([blk[48 + 2 * (g / 2)], blk[49 + 2 * (g / 2)]]) >> (6 * (g % 2));
        let (s0, s1) = ((2 * (e & 7) + 1) as i16, (2 * ((e >> 3) & 7) + 1) as i16);
        [_mm256_abs_epi8(w8), w8, _mm256_set_m128i(_mm_set1_epi16(s1), _mm_set1_epi16(s0))]
    }
}

/// Group g of a grid IQ block of type T (IQ2_XXS, IQ2_XS, IQ3_XXS, IQ2_S) as [its 32 levels, -1 or 1 for each
/// weight's sign, the int16 scale of each run of sixteen (low 128 bits for weights 0-15)]: crate::iqg_group's values,
/// with the grid words and sign words set into the registers directly, as ggml's AVX2 IQ3_XXS dot does (MIT), so
/// nothing goes through memory on the way.
#[inline(always)]
unsafe fn iqg_group_reg<const T: u32>(blk: &[u8], g: usize) -> [__m256i; 3] {
    use crate::quant::iq3xxs_grid::IQ3XXS_GRID;
    use crate::quant::{iq2s_grid::IQ2S_GRID, iq2xs_grid::IQ2XS_GRID, iq2xxs_grid::IQ2XXS_GRID};
    // SAFETY: register arithmetic; blk, the grids and the sign table are indexed with their bounds checked
    unsafe {
        let word = |at: usize| u32::from_le_bytes([blk[at], blk[at + 1], blk[at + 2], blk[at + 3]]);
        let q64 = |a: u64, b: u64, c: u64, d: u64| _mm256_set_epi64x(d as i64, c as i64, b as i64, a as i64);
        let s4 = |c: u32| {
            let s = |k: u32| SIGNS64[((c >> (7 * k)) & 127) as usize];
            q64(s(0), s(1), s(2), s(3))
        };
        let runs = |a: i16, b: i16| _mm256_set_m128i(_mm_set1_epi16(b), _mm_set1_epi16(a));
        match T {
            16 => {
                let (a0, a1) = (word(2 + 8 * g), word(6 + 8 * g));
                let gr = |k: u32| IQ2XXS_GRID[((a0 >> (8 * k)) & 255) as usize];
                let ls = (2 * (a1 >> 28) + 1) as i16;
                [q64(gr(0), gr(1), gr(2), gr(3)), s4(a1), _mm256_set1_epi16(ls)]
            }
            17 => {
                let e = blk[66 + g];
                let q = |k: usize| u16::from_le_bytes([blk[2 + 2 * (4 * g + k)], blk[3 + 2 * (4 * g + k)]]) as usize;
                let (q0, q1, q2, q3) = (q(0), q(1), q(2), q(3));
                let s = |q: usize| SIGNS64[q >> 9];
                [
                    q64(IQ2XS_GRID[q0 & 511], IQ2XS_GRID[q1 & 511], IQ2XS_GRID[q2 & 511], IQ2XS_GRID[q3 & 511]),
                    q64(s(q0), s(q1), s(q2), s(q3)),
                    runs((2 * (e & 15) + 1) as i16, (2 * (e >> 4) + 1) as i16),
                ]
            }
            18 => {
                let aux = word(66 + 4 * g);
                let gr = |i: usize| IQ3XXS_GRID[blk[2 + 8 * g + i] as usize] as i32;
                let l = _mm256_set_epi32(gr(7), gr(6), gr(5), gr(4), gr(3), gr(2), gr(1), gr(0));
                [l, s4(aux), _mm256_set1_epi16((2 * (aux >> 28) + 1) as i16)]
            }
            _ => {
                let (h, e) = (blk[66 + g] as usize, blk[74 + g]);
                let gr = |k: usize| IQ2S_GRID[blk[2 + 4 * g + k] as usize | ((h << (8 - 2 * k)) & 0x300)];
                [
                    q64(gr(0), gr(1), gr(2), gr(3)),
                    _mm256_or_si256(bits32(word(34 + 4 * g)), _mm256_set1_epi8(1)),
                    runs((1 + 2 * (e & 15)) as i16, (1 + 2 * (e >> 4)) as i16),
                ]
            }
        }
    }
}

/// One row (w) of Q8_0 (K = 0), Q4_1 (1), IQ4_NL (2), Q5_1 (3), Q5_0 (4) or MXFP4 (5) against NV vectors (x, nb blocks
/// each), into y[v * ys]: q8_0_dotv / q4_1_dotv / iq4nl_dotv, with both halves of a block of 256 in one register.
/// Q5_0's weights are unpacked to q - 16 (exactly a Q8_0 weight under the same scale) and then go Q8_0's way. MXFP4's
/// weights are unpacked as w + 12 (0..24, unsigned), so the activations go in as they are (no sign step for each
/// vector), and 12 x each group's activation sum is taken off its integer sum: the same integer as the sum of w x a.
#[inline(always)]
unsafe fn lanes_pass<const NV: usize, const VNNI: u8, const K: u8>(
    w: *const u8,
    x: *const Groups32,
    nb: usize,
    y: *mut f32,
    ys: usize,
) {
    // SAFETY: the caller's w holds nb x 8 blocks of bs bytes, each read to its own end at most, and x NV vectors of
    // nb blocks; the level tables are 16 bytes, and y is writable at v * ys for v < NV
    unsafe {
        let bs = match K {
            0 => Q8_0_BLOCK,
            1 => Q4_1_BLOCK,
            3 => Q5_1_BLOCK,
            4 => Q5_0_BLOCK,
            5 => crate::MXFP4_BLOCK,
            _ => IQ4NL_BLOCK,
        };
        let dm = K == 1 || K == 3;
        let off = K == 5;
        let m15 = _mm_set1_epi8(15);
        // MXFP4's levels are its doubled E2M1 values (-12..12, here plus 12), as IQ4_NL's are its own (a table of 16
        // bytes either way)
        let levels = if off { crate::MXFP4_LEVELS.as_ptr() } else { IQ4NL_LEVELS.as_ptr() };
        let lv = _mm256_broadcastsi128_si256(_mm_loadu_si128(levels.cast()));
        let lv = if off { _mm256_add_epi8(lv, _mm256_set1_epi8(12)) } else { lv };
        let mut a = [_mm256_setzero_ps(); NV];
        let mut e = [_mm256_setzero_ps(); NV];
        let ahead = lookahead_blocks(NV);
        for b in 0..nb {
            let wb = w.add(b * 8 * bs);
            ask_ahead(wb, ahead, 8 * bs);
            // MXFP4: each block's scale is one E8M0 byte, halved (crate::e8m0_half, exact)
            let d = if K == 5 {
                let e: [f32; 8] = std::array::from_fn(|k| crate::e8m0_half(*wb.add(k * bs)));
                _mm256_loadu_ps(e.as_ptr())
            } else {
                halves8(wb, bs, 0)
            };
            let m = if dm { halves8(wb, bs, 2) } else { _mm256_setzero_ps() };
            // for each block position k: the unsigned operand (the weight, w + 12 for MXFP4, or |w| for the other
            // signed types) and, for those, w itself (whose sign goes onto a)
            let mut u = [_mm256_setzero_si256(); 8];
            let mut q = [_mm256_setzero_si256(); 8];
            for k in 0..8 {
                let p = wb.add(k * bs);
                let nib = |o: usize| {
                    let b16 = _mm_loadu_si128(p.add(o).cast());
                    _mm256_set_m128i(_mm_and_si128(_mm_srli_epi16::<4>(b16), m15), _mm_and_si128(b16, m15))
                };
                match K {
                    0 => {
                        q[k] = _mm256_loadu_si256(p.add(2).cast());
                        u[k] = _mm256_abs_epi8(q[k]);
                    }
                    1 => u[k] = nib(4),
                    3 => {
                        let fifth = bits32(core::ptr::read_unaligned(p.add(4) as *const u32));
                        u[k] = _mm256_or_si256(nib(8), _mm256_and_si256(fifth, _mm256_set1_epi8(16)));
                    }
                    4 => {
                        let fifth = bits32(core::ptr::read_unaligned(p.add(2) as *const u32));
                        let q5 = _mm256_or_si256(nib(6), _mm256_and_si256(fifth, _mm256_set1_epi8(16)));
                        q[k] = _mm256_sub_epi8(q5, _mm256_set1_epi8(16));
                        u[k] = _mm256_abs_epi8(q[k]);
                    }
                    5 => u[k] = _mm256_shuffle_epi8(lv, nib(1)),
                    _ => {
                        q[k] = _mm256_shuffle_epi8(lv, nib(2));
                        u[k] = _mm256_abs_epi8(q[k]);
                    }
                }
            }
            for v in 0..NV {
                let xb = &*x.add(v * nb + b);
                let s: [__m256i; 8] = std::array::from_fn(|k| {
                    let av = _mm256_loadu_si256(xb.qs.as_ptr().add(32 * k).cast());
                    dot4::<VNNI>(u[k], if dm || off { av } else { _mm256_sign_epi8(av, q[k]) })
                });
                let mut t = sums8(&s);
                if off {
                    let sa = _mm256_cvtepi16_epi32(_mm_loadu_si128(xb.sums.as_ptr().cast()));
                    t = _mm256_sub_epi32(t, _mm256_mullo_epi32(sa, _mm256_set1_epi32(12)));
                }
                let dx = _mm256_loadu_ps(xb.d.as_ptr());
                a[v] = _mm256_fmadd_ps(_mm256_mul_ps(d, dx), _mm256_cvtepi32_ps(t), a[v]);
                if dm {
                    // the activations' sum for each block position (exact integers)
                    let sf = _mm256_cvtepi16_epi32(_mm_loadu_si128(xb.sums.as_ptr().cast()));
                    e[v] = _mm256_fmadd_ps(_mm256_mul_ps(m, dx), _mm256_cvtepi32_ps(sf), e[v]);
                }
            }
        }
        for v in 0..NV {
            *y.add(v * ys) = if dm { fold(a[v]) + fold(e[v]) } else { fold(a[v]) };
        }
    }
}

/// Register k's scale words for 16-weight groups (Q3_K, Q6_K): words 0-7 hold scale_2k and 8-15 hold scale_2k+1, made
/// by one byte shuffle of the int16 scales 0-7 (lo) or 8-15 (hi), each held in both lanes.
#[inline(always)]
unsafe fn sv16<const K: i8>(lo: __m256i, hi: __m256i) -> __m256i {
    // SAFETY: AVX2 register arithmetic, no memory touched
    unsafe {
        let (e, o) = (4 * (K % 4), 4 * (K % 4) + 2);
        _mm256_shuffle_epi8(
            if K < 4 { lo } else { hi },
            _mm256_setr_epi8(
                e,
                e + 1,
                e,
                e + 1,
                e,
                e + 1,
                e,
                e + 1,
                e,
                e + 1,
                e,
                e + 1,
                e,
                e + 1,
                e,
                e + 1,
                o,
                o + 1,
                o,
                o + 1,
                o,
                o + 1,
                o,
                o + 1,
                o,
                o + 1,
                o,
                o + 1,
                o,
                o + 1,
                o,
                o + 1,
            ),
        )
    }
}

/// One row (w) of Q6_K against NV vectors (x, nb blocks each), into y[v * ys] (q6k_matmul' sum). The 256 values are
/// 0..63 (the low four bits from ql, the top two from qh), and register k = 4n + j holds weights 128n + 32j .. + 32
/// (groups 2k and 2k + 1). Register by register, each vector's int16 pair sums of q x a are multiplied by the group
/// scale and added pairwise into its int32 accumulator (ggml's AVX2 Q6_K form, MIT; exact, since the pairs are at most
/// 16128 and are multiplied by at most 128), less 32 x the sum of scale_g x the group's activation sum; then acc =
/// fma(d_w x d8, sum, acc).
#[inline(always)]
unsafe fn q6k_pass<const NV: usize, const VNNI: u8>(
    w: *const u8,
    x: *const BlockQ8K,
    nb: usize,
    y: *mut f32,
    ys: usize,
) {
    // SAFETY: the caller's w holds nb blocks of 210 bytes (ql to 128, qh to 192, the scales to 208, d last) and x NV
    // vectors of nb blocks; y is writable at v * ys for v < NV
    unsafe {
        let (low4, low2) = (_mm256_set1_epi8(0x0f), _mm256_set1_epi8(0x03));
        let mut acc = _mm256_setzero_ps();
        let ahead = lookahead_blocks(NV);
        for b in 0..nb {
            let blk = w.add(b * Q6_K_BLOCK);
            ask_ahead(blk, ahead, Q6_K_BLOCK);
            let sc16 = _mm256_cvtepi8_epi16(_mm_loadu_si128(blk.add(192).cast()));
            let s_lo = _mm256_broadcastsi128_si256(_mm256_castsi256_si128(sc16));
            let s_hi = _mm256_broadcastsi128_si256(_mm256_extracti128_si256::<1>(sc16));
            let mut t = [_mm256_setzero_si256(); NV];
            macro_rules! reg {
                ($k:literal, $l:expr, $h:expr) => {{
                    let q =
                        _mm256_or_si256(_mm256_and_si256($l, low4), _mm256_slli_epi16::<4>(_mm256_and_si256($h, low2)));
                    let sv = sv16::<$k>(s_lo, s_hi);
                    for (v, tv) in t.iter_mut().enumerate() {
                        let a = _mm256_loadu_si256((*x.add(v * nb + b)).qs.as_ptr().add(32 * $k).cast());
                        let p = _mm256_maddubs_epi16(q, a);
                        *tv = wssd::<VNNI>(*tv, p, sv);
                    }
                }};
            }
            let ld = |o: usize| _mm256_loadu_si256(blk.add(o).cast());
            reg!(0, ld(0), ld(128));
            reg!(1, ld(32), _mm256_srli_epi16::<2>(ld(128)));
            reg!(2, _mm256_srli_epi16::<4>(ld(0)), _mm256_srli_epi16::<4>(ld(128)));
            reg!(3, _mm256_srli_epi16::<4>(ld(32)), _mm256_srli_epi16::<6>(ld(128)));
            reg!(4, ld(64), ld(160));
            reg!(5, ld(96), _mm256_srli_epi16::<2>(ld(160)));
            reg!(6, _mm256_srli_epi16::<4>(ld(64)), _mm256_srli_epi16::<4>(ld(160)));
            reg!(7, _mm256_srli_epi16::<4>(ld(96)), _mm256_srli_epi16::<6>(ld(160)));
            let dw = crate::f16_to_f32(core::ptr::read_unaligned(blk.add(208) as *const u16));
            for (v, tv) in t.iter_mut().enumerate() {
                // the -32 offset: 32 x the sum over groups of scale x the group's activation sum
                let c = _mm256_madd_epi16(_mm256_loadu_si256((*x.add(v * nb + b)).bsums.as_ptr().cast()), sc16);
                *tv = _mm256_sub_epi32(*tv, _mm256_slli_epi32::<5>(c));
            }
            acc = _mm256_fmadd_ps(
                _mm256_mul_ps(_mm256_set1_ps(dw), d8s::<NV>(x, nb, b)),
                _mm256_cvtepi32_ps(totals(&t)),
                acc,
            );
        }
        store_nv::<NV>(acc, y, ys);
    }
}

/// Unpacks the 12 scale bytes at q of a Q4_K / Q5_K block (ggml's get_scale_min_k4 layout) into one register: the
/// eight 6-bit scales in bytes 0-7, the eight 6-bit mins in bytes 8-15. Same result as lib.rs q45k_scales.
#[inline(always)]
unsafe fn q45k_scales_x(q: *const u8) -> __m128i {
    // SAFETY: the caller's q holds the 12 bytes read
    unsafe {
        let w = |i: usize| core::ptr::read_unaligned(q.add(i) as *const u32);
        let (a, b, c) = (w(0), w(4), w(8));
        let (low6, low4, top2) = (0x3f3f3f3fu32, 0x0f0f0f0fu32, 0x03030303u32);
        _mm_setr_epi32(
            (a & low6) as i32,
            ((c & low4) | (((a >> 6) & top2) << 4)) as i32,
            (b & low6) as i32,
            (((c >> 4) & low4) | (((b >> 6) & top2) << 4)) as i32,
        )
    }
}

/// One row (w) of Q4_K (FIVE = false) or Q5_K (true) against NV vectors (x, nb blocks each), into y[v * ys]
/// (q45k_vec_dot's sums). Sub-block by sub-block, each vector's int16 pair sums of q x a are multiplied by scale_k and
/// added pairwise into its int32 accumulator (the scale goes in the madd, as in ggml's AVX2 Q4_K product, MIT; exact,
/// since the pairs are at most 7936 and are multiplied by at most 63). The summs (the mins against the bsums) and the
/// two f32 chains, d d8 sumi and dmin d8 summs, are as in q45k_vec_dot. It goes register by register so AVX2's 16
/// registers can hold the vectors' accumulators.
#[inline(always)]
unsafe fn q45k_pass<const NV: usize, const VNNI: u8, const FIVE: bool>(
    w: *const u8,
    x: *const BlockQ8K,
    nb: usize,
    y: *mut f32,
    ys: usize,
) {
    // SAFETY: the caller's w holds nb blocks of bs bytes (the scales to 16, Q5_K's qh to 48, qs last) and x NV
    // vectors of nb blocks; y is writable at v * ys for v < NV
    unsafe {
        let bs = if FIVE { Q5_K_BLOCK } else { Q4_K_BLOCK };
        let (low4, one) = (_mm256_set1_epi8(0x0f), _mm256_set1_epi8(1));
        let (mut acc, mut accm) = (_mm256_setzero_ps(), _mm256_setzero_ps());
        let ahead = lookahead_blocks(NV);
        for b in 0..nb {
            let blk = w.add(b * bs);
            ask_ahead(blk, ahead, bs);
            let qs = blk.add(if FIVE { 48 } else { 16 });
            let sm = q45k_scales_x(blk.add(4));
            let s16 = _mm_cvtepu8_epi16(sm);
            let m16 = _mm_cvtepu8_epi16(_mm_srli_si128::<8>(sm));
            let qh = if FIVE { _mm256_loadu_si256(blk.add(16).cast()) } else { _mm256_setzero_si256() };
            let mut t = [_mm256_setzero_si256(); NV];
            // sub-block 2j is the low nibbles of qs[32j..32j + 32] and 2j + 1 the high ones; Q5_K's fifth bit for
            // weight l of sub-block k is bit k of qh[l]
            macro_rules! reg {
                ($k:literal, $n:expr) => {{
                    let q = if FIVE {
                        _mm256_or_si256($n, _mm256_slli_epi16::<4>(_mm256_and_si256(_mm256_srli_epi16::<$k>(qh), one)))
                    } else {
                        $n
                    };
                    let sv = _mm256_broadcastw_epi16(_mm_srli_si128::<{ 2 * $k }>(s16));
                    for (v, tv) in t.iter_mut().enumerate() {
                        let a = _mm256_loadu_si256((*x.add(v * nb + b)).qs.as_ptr().add(32 * $k).cast());
                        let p = _mm256_maddubs_epi16(q, a);
                        *tv = wssd::<VNNI>(*tv, p, sv);
                    }
                }};
            }
            let ld = |j: usize| _mm256_loadu_si256(qs.add(32 * j).cast());
            reg!(0, _mm256_and_si256(ld(0), low4));
            reg!(1, _mm256_and_si256(_mm256_srli_epi16::<4>(ld(0)), low4));
            reg!(2, _mm256_and_si256(ld(1), low4));
            reg!(3, _mm256_and_si256(_mm256_srli_epi16::<4>(ld(1)), low4));
            reg!(4, _mm256_and_si256(ld(2), low4));
            reg!(5, _mm256_and_si256(_mm256_srli_epi16::<4>(ld(2)), low4));
            reg!(6, _mm256_and_si256(ld(3), low4));
            reg!(7, _mm256_and_si256(_mm256_srli_epi16::<4>(ld(3)), low4));
            let fd = crate::f16_to_f32(core::ptr::read_unaligned(blk as *const u16));
            let fm = crate::f16_to_f32(core::ptr::read_unaligned(blk.add(2) as *const u16));
            // min_j x the sub-block's activation sum
            let pm: [__m256i; NV] = std::array::from_fn(|v| {
                let bs = &(*x.add(v * nb + b)).bsums;
                let s32: [i16; 8] = std::array::from_fn(|k| bs[2 * k].wrapping_add(bs[2 * k + 1]));
                _mm256_castsi128_si256(_mm_madd_epi16(m16, _mm_loadu_si128(s32.as_ptr().cast())))
            });
            let pm: [__m256i; NV] = std::array::from_fn(|v| _mm256_inserti128_si256::<1>(pm[v], _mm_setzero_si128()));
            let d8 = d8s::<NV>(x, nb, b);
            acc = _mm256_fmadd_ps(_mm256_mul_ps(_mm256_set1_ps(fd), d8), _mm256_cvtepi32_ps(totals(&t)), acc);
            accm = _mm256_fmadd_ps(_mm256_mul_ps(_mm256_set1_ps(fm), d8), _mm256_cvtepi32_ps(totals(&pm)), accm);
        }
        store_nv::<NV>(_mm256_sub_ps(acc, accm), y, ys);
    }
}

/// Unpacks the 12 scale bytes at q of a Q3_K block into one register of sixteen signed scales, -32..31. In ggml's
/// layout bytes 0-7 hold the low nibbles and bytes 8-11 the high two bits; the shuffle follows ggml's AVX2 Q3_K (its
/// aux words), then 32 is subtracted. Same result as lib.rs q3k_unpack_scales.
#[inline(always)]
pub(crate) unsafe fn q3k_scales_x(q: *const u8) -> __m128i {
    // SAFETY: the caller's q holds the 12 bytes read
    unsafe {
        let w = |i: usize| core::ptr::read_unaligned(q.add(i) as *const u32);
        let (a0, a1, a2) = (w(0), w(4), w(8));
        let (low4, top2) = (0x0f0f0f0fu32, 0x03030303u32);
        let o = _mm_setr_epi32(
            ((a0 & low4) | ((a2 & top2) << 4)) as i32,
            ((a1 & low4) | (((a2 >> 2) & top2) << 4)) as i32,
            (((a0 >> 4) & low4) | (((a2 >> 4) & top2) << 4)) as i32,
            (((a1 >> 4) & low4) | (((a2 >> 6) & top2) << 4)) as i32,
        );
        _mm_sub_epi8(o, _mm_set1_epi8(32))
    }
}

/// One row (w) of Q3_K against NV vectors (x, nb blocks each), into y[v * ys] (q3k_dotv's sum), with u = value + 4
/// (0..7). Register k = 4n + j holds groups 2k and 2k + 1: qs[32n..32n + 32] >> 2j, and bit k of hmask[0..32]. For each
/// vector, the int16 pair sums of u x a are multiplied by their group's scale and added pairwise into int32 lanes
/// (ggml's AVX2 Q3_K product, MIT: _mm256_madd_epi16(scale, maddubs(q, a)); exact, since the pairs fit int16 and their
/// scaled sums fit int32), less 4 x the sum of scale_g x the group's activation sum; then acc = fma(d x d8, sum, acc).
#[inline(always)]
unsafe fn q3k_pass<const NV: usize, const VNNI: u8>(
    w: *const u8,
    x: *const BlockQ8K,
    nb: usize,
    y: *mut f32,
    ys: usize,
) {
    // SAFETY: the caller's w holds nb blocks of 110 bytes (hmask to 32, qs to 96, the scales to 108, d last) and x NV
    // vectors of nb blocks; y is writable at v * ys for v < NV
    unsafe {
        let (three, one) = (_mm256_set1_epi8(3), _mm256_set1_epi8(1));
        let mut acc = _mm256_setzero_ps();
        let ahead = lookahead_blocks(NV);
        for b in 0..nb {
            let blk = w.add(b * crate::Q3_K_BLOCK);
            ask_ahead(blk, ahead, crate::Q3_K_BLOCK);
            let sc16 = _mm256_cvtepi8_epi16(q3k_scales_x(blk.add(96)));
            // the int16 scales 0-7 and 8-15, each in both lanes
            let s_lo = _mm256_broadcastsi128_si256(_mm256_castsi256_si128(sc16));
            let s_hi = _mm256_broadcastsi128_si256(_mm256_extracti128_si256::<1>(sc16));
            let hm = _mm256_loadu_si256(blk.cast());
            let qs = [_mm256_loadu_si256(blk.add(32).cast()), _mm256_loadu_si256(blk.add(64).cast())];
            // register by register, with each vector's int32 sum in its own accumulator: AVX2's 16 registers cannot
            // hold the block's 8 unpacked registers and 8 scale vectors across the vectors (neon.rs has 32)
            let mut t = [_mm256_setzero_si256(); NV];
            macro_rules! reg {
                ($k:literal, $n:literal, $j2:literal, $hs:expr) => {{
                    let u = _mm256_or_si256(
                        _mm256_and_si256(_mm256_srli_epi16::<$j2>(qs[$n]), three),
                        _mm256_slli_epi16::<2>(_mm256_and_si256($hs, one)),
                    );
                    let sv = sv16::<$k>(s_lo, s_hi);
                    for (v, tv) in t.iter_mut().enumerate() {
                        let a = _mm256_loadu_si256((*x.add(v * nb + b)).qs.as_ptr().add(32 * $k).cast());
                        let p = _mm256_maddubs_epi16(u, a);
                        *tv = wssd::<VNNI>(*tv, p, sv);
                    }
                }};
            }
            reg!(0, 0, 0, hm);
            reg!(1, 0, 2, _mm256_srli_epi16::<1>(hm));
            reg!(2, 0, 4, _mm256_srli_epi16::<2>(hm));
            reg!(3, 0, 6, _mm256_srli_epi16::<3>(hm));
            reg!(4, 1, 0, _mm256_srli_epi16::<4>(hm));
            reg!(5, 1, 2, _mm256_srli_epi16::<5>(hm));
            reg!(6, 1, 4, _mm256_srli_epi16::<6>(hm));
            reg!(7, 1, 6, _mm256_srli_epi16::<7>(hm));
            let d = crate::f16_to_f32(core::ptr::read_unaligned(blk.add(108) as *const u16));
            for (v, tv) in t.iter_mut().enumerate() {
                let c = _mm256_madd_epi16(_mm256_loadu_si256((*x.add(v * nb + b)).bsums.as_ptr().cast()), sc16);
                *tv = _mm256_sub_epi32(*tv, _mm256_slli_epi32::<2>(c));
            }
            acc = _mm256_fmadd_ps(
                _mm256_mul_ps(_mm256_set1_ps(d), d8s::<NV>(x, nb, b)),
                _mm256_cvtepi32_ps(totals(&t)),
                acc,
            );
        }
        store_nv::<NV>(acc, y, ys);
    }
}

/// One row (w) of IQ4_XS against NV vectors (x, nb blocks each), into y[v * ys] (iq4xs_dotv's sum). Group by group,
/// each vector's int16 pair sums of |level| x (a with the level's sign) are multiplied by scale_g and added pairwise
/// into its int32 accumulator (exact, since the pairs are at most 32258 and are multiplied by at most 32); then acc =
/// fma(d x d8, sum, acc).
#[inline(always)]
unsafe fn iq4xs_pass<const NV: usize, const VNNI: u8>(
    w: *const u8,
    x: *const BlockQ8K,
    nb: usize,
    y: *mut f32,
    ys: usize,
) {
    // SAFETY: the caller's w holds nb blocks of 136 bytes (d and the scales to 8, then 16 for each of 8 groups) and x
    // NV vectors of nb blocks; the level table is 16 bytes, and y is writable at v * ys for v < NV
    unsafe {
        let m15 = _mm_set1_epi8(15);
        let lv = _mm256_broadcastsi128_si256(_mm_loadu_si128(crate::IQ4_LEVELS.as_ptr().cast()));
        let mut acc = _mm256_setzero_ps();
        let ahead = lookahead_blocks(NV);
        for b in 0..nb {
            let blk = w.add(b * crate::IQ4_XS_BLOCK);
            ask_ahead(blk, ahead, crate::IQ4_XS_BLOCK);
            let sc = crate::iq4xs_scales(core::slice::from_raw_parts(blk, 8));
            let s16 = _mm_packs_epi32(_mm_loadu_si128(sc.as_ptr().cast()), _mm_loadu_si128(sc.as_ptr().add(4).cast()));
            let mut t = [_mm256_setzero_si256(); NV];
            macro_rules! grp {
                ($g:literal) => {{
                    let b16 = _mm_loadu_si128(blk.add(8 + 16 * $g).cast());
                    let nib = _mm256_set_m128i(_mm_and_si128(_mm_srli_epi16::<4>(b16), m15), _mm_and_si128(b16, m15));
                    let q = _mm256_shuffle_epi8(lv, nib);
                    let u = _mm256_abs_epi8(q);
                    let sv = _mm256_broadcastw_epi16(_mm_srli_si128::<{ 2 * $g }>(s16));
                    for (v, tv) in t.iter_mut().enumerate() {
                        let a = _mm256_loadu_si256((*x.add(v * nb + b)).qs.as_ptr().add(32 * $g).cast());
                        let p = _mm256_maddubs_epi16(u, _mm256_sign_epi8(a, q));
                        *tv = wssd::<VNNI>(*tv, p, sv);
                    }
                }};
            }
            grp!(0);
            grp!(1);
            grp!(2);
            grp!(3);
            grp!(4);
            grp!(5);
            grp!(6);
            grp!(7);
            let d = crate::f16_to_f32(core::ptr::read_unaligned(blk as *const u16));
            acc = _mm256_fmadd_ps(
                _mm256_mul_ps(_mm256_set1_ps(d), d8s::<NV>(x, nb, b)),
                _mm256_cvtepi32_ps(totals(&t)),
                acc,
            );
        }
        store_nv::<NV>(acc, y, ys);
    }
}

/// One row (w) of IQ3_S against NV vectors (x, nb blocks each), into y[v * ys] (iq3s_dotv's sum). Group by group, its
/// 32 unsigned levels (crate::iq3s_group) and signs are made once, and each vector's int16 pair sums of level x (a with
/// the weight's sign) are multiplied by scale_g and added pairwise into its int32 accumulator (exact); then acc = fma(d
/// x d8, sum, acc).
#[inline(always)]
unsafe fn iq3s_pass<const NV: usize, const VNNI: u8>(
    w: *const u8,
    x: *const BlockQ8K,
    nb: usize,
    y: *mut f32,
    ys: usize,
) {
    // SAFETY: the caller's w holds nb blocks of IQ3_S_BLOCK bytes, sliced as such and indexed with bounds checks, and
    // x NV vectors of nb blocks; l is the 32 bytes loaded, and y is writable at v * ys for v < NV
    unsafe {
        let one = _mm256_set1_epi8(1);
        let mut acc = _mm256_setzero_ps();
        let ahead = lookahead_blocks(NV);
        for b in 0..nb {
            let blk = w.add(b * crate::IQ3_S_BLOCK);
            ask_ahead(blk, ahead, crate::IQ3_S_BLOCK);
            let bs = core::slice::from_raw_parts(blk, crate::IQ3_S_BLOCK);
            let mut t = [_mm256_setzero_si256(); NV];
            for g in 0..8 {
                let (l, s) = crate::iq3s_group(bs, g);
                let lv = _mm256_loadu_si256(l.as_ptr().cast());
                // -1 where the weight is negative, else 1
                let sg = _mm256_or_si256(bits32(s), one);
                let sv = _mm256_set1_epi16(crate::iq3s_group_scale(bs, g) as i16);
                for (v, tv) in t.iter_mut().enumerate() {
                    let a = _mm256_loadu_si256((*x.add(v * nb + b)).qs.as_ptr().add(32 * g).cast());
                    let p = _mm256_maddubs_epi16(lv, _mm256_sign_epi8(a, sg));
                    *tv = wssd::<VNNI>(*tv, p, sv);
                }
            }
            let d = crate::f16_to_f32(core::ptr::read_unaligned(blk as *const u16));
            acc = _mm256_fmadd_ps(
                _mm256_mul_ps(_mm256_set1_ps(d), d8s::<NV>(x, nb, b)),
                _mm256_cvtepi32_ps(totals(&t)),
                acc,
            );
        }
        store_nv::<NV>(acc, y, ys);
    }
}

/// One row (w) of a grid IQ type T (IQ2_XXS, IQ2_XS, IQ2_S, IQ3_XXS, IQ1_M: crate::iqgrid) against NV vectors (x, nb
/// blocks each), into y[v * ys]. Each group of 32 is built once for all NV vectors (levels, sign bits and the scale
/// of each run of 16; IQ1_M's 8 x grid + shift directly), and each vector's int16 pair sums of level x (a with the
/// weight's sign) are multiplied by their run's scale and added pairwise into its int32 accumulator, iq3s_pass' steps
/// with a scale per half register; then acc = fma(d x d8, sum, acc), and the type's final factor at the end, as the
/// portable kernels do (the same bits: parity test).
#[inline(always)]
unsafe fn iqg_pass<const NV: usize, const VNNI: u8, const T: u32>(
    w: *const u8,
    x: *const BlockQ8K,
    nb: usize,
    y: *mut f32,
    ys: usize,
) {
    // SAFETY: the caller's w holds nb blocks of bb bytes, sliced as such and indexed with bounds checks, and x NV
    // vectors of nb blocks; y is writable at v * ys for v < NV
    unsafe {
        let bb = crate::iqg_block_bytes(T);
        let mut acc = _mm256_setzero_ps();
        let ahead = lookahead_blocks(NV);
        for b in 0..nb {
            let blk = w.add(b * bb);
            ask_ahead(blk, ahead, bb);
            let bs = core::slice::from_raw_parts(blk, bb);
            let mut t = [_mm256_setzero_si256(); NV];
            for g in 0..8 {
                // IQ1_M: |w| and the sign of w do the rest
                let [l, sg, sv] = if T == 29 { iq1m_group_reg(bs, g) } else { iqg_group_reg::<T>(bs, g) };
                for (v, tv) in t.iter_mut().enumerate() {
                    let a = _mm256_loadu_si256((*x.add(v * nb + b)).qs.as_ptr().add(32 * g).cast());
                    let p = _mm256_maddubs_epi16(l, _mm256_sign_epi8(a, sg));
                    *tv = wssd::<VNNI>(*tv, p, sv);
                }
            }
            let d = crate::f16_to_f32(crate::iqg_d::<T>(bs));
            acc = _mm256_fmadd_ps(
                _mm256_mul_ps(_mm256_set1_ps(d), d8s::<NV>(x, nb, b)),
                _mm256_cvtepi32_ps(totals(&t)),
                acc,
            );
        }
        store_nv::<NV>(_mm256_mul_ps(acc, _mm256_set1_ps(crate::iqg_final(T))), y, ys);
    }
}

/// Group g of an IQ row block (bs) as the passes above use it: [the 32 unsigned levels, the register whose signs go
/// onto the activations, the int16 scales (the low 128 bits for weights 0-15, the high for 16-31)]. The values are
/// the ones iq4xs_pass (T 23), iq3s_pass (T 21) and iqg_pass (the grid types and IQ1_M) make.
#[inline(always)]
unsafe fn iq_group_x86<const T: u32>(bs: &[u8], g: usize) -> [__m256i; 3] {
    // SAFETY: bs is one whole block of type T: of IQ4_XS's 136 bytes the 16 at 8 + 16 g are read, of Q3_K's 110 the
    // 32 at 0, 32 or 64 and the 12 at 96, with g at most 7; the transmute is 16 bytes to 16, and l the 32 bytes
    // loaded
    unsafe {
        let one = _mm256_set1_epi8(1);
        match T {
            23 => {
                let m15 = _mm_set1_epi8(15);
                let lv = _mm256_broadcastsi128_si256(_mm_loadu_si128(crate::IQ4_LEVELS.as_ptr().cast()));
                let b16 = _mm_loadu_si128(bs.as_ptr().add(8 + 16 * g).cast());
                let nib = _mm256_set_m128i(_mm_and_si128(_mm_srli_epi16::<4>(b16), m15), _mm_and_si128(b16, m15));
                let q = _mm256_shuffle_epi8(lv, nib);
                let sc = crate::iq4xs_scales(&bs[..8]);
                [_mm256_abs_epi8(q), q, _mm256_set1_epi16(sc[g] as i16)]
            }
            21 => {
                let (l, s) = crate::iq3s_group(bs, g);
                let sv = _mm256_set1_epi16(crate::iq3s_group_scale(bs, g) as i16);
                [_mm256_loadu_si256(l.as_ptr().cast()), _mm256_or_si256(bits32(s), one), sv]
            }
            29 => iq1m_group_reg(bs, g),
            11 => {
                // Q3_K's weights 32g..32g + 31 (q3k_pass' register g) as value - 4, and the scales of its two runs of
                // 16 (2g, 2g + 1)
                let q = _mm256_loadu_si256(bs.as_ptr().add(32 + 32 * (g / 4)).cast());
                let lo =
                    _mm256_and_si256(_mm256_srl_epi16(q, _mm_cvtsi32_si128(2 * (g % 4) as i32)), _mm256_set1_epi8(3));
                let hm = _mm256_loadu_si256(bs.as_ptr().cast());
                let hb = _mm256_and_si256(_mm256_srl_epi16(hm, _mm_cvtsi32_si128(g as i32)), one);
                let w = _mm256_sub_epi8(_mm256_or_si256(lo, _mm256_slli_epi16::<2>(hb)), _mm256_set1_epi8(4));
                let s: [i8; 16] = core::mem::transmute(q3k_scales_x(bs.as_ptr().add(96)));
                let sv = _mm256_set_m128i(_mm_set1_epi16(s[2 * g + 1] as i16), _mm_set1_epi16(s[2 * g] as i16));
                [_mm256_abs_epi8(w), w, sv]
            }
            _ => iqg_group_reg::<T>(bs, g),
        }
    }
}

/// One row (w, nb blocks) of an IQ type unpacked once into gs (8 groups a block, iq_group_x86) and ds (each block's
/// d), for a row that many passes of vectors go over: each pass then reads them instead of making them again.
#[inline(always)]
unsafe fn iq_unpack<const T: u32>(w: *const u8, nb: usize, gs: &mut Vec<[__m256i; 3]>, ds: &mut Vec<f32>) {
    // SAFETY: the caller's w holds nb blocks of bb bytes
    unsafe {
        let bb = match T {
            21 => crate::IQ3_S_BLOCK,
            23 => crate::IQ4_XS_BLOCK,
            _ => crate::iqg_block_bytes(T),
        };
        gs.clear();
        ds.clear();
        for b in 0..nb {
            let bs = core::slice::from_raw_parts(w.add(b * bb), bb);
            for g in 0..8 {
                gs.push(iq_group_x86::<T>(bs, g));
            }
            let d16 = if T == 21 || T == 23 { u16::from_le_bytes([bs[0], bs[1]]) } else { crate::iqg_d::<T>(bs) };
            ds.push(crate::f16_to_f32(d16));
        }
    }
}

/// iq4xs_pass / iq3s_pass / iqg_pass over a row unpacked by iq_unpack: the same steps on the same values, so the same
/// bits, with the final factor fin (1 for IQ4_XS and IQ3_S, which is exact).
#[inline(always)]
unsafe fn iqu_pass<const NV: usize, const VNNI: u8>(
    gs: &[[__m256i; 3]],
    ds: &[f32],
    x: *const BlockQ8K,
    nb: usize,
    y: *mut f32,
    ys: usize,
    fin: f32,
) {
    // SAFETY: gs holds 8 groups and ds one scale for each of the nb blocks (iq_unpack), x NV vectors of nb blocks,
    // and y is writable at v * ys for v < NV
    unsafe {
        let mut acc = _mm256_setzero_ps();
        for b in 0..nb {
            let mut t = [_mm256_setzero_si256(); NV];
            for g in 0..8 {
                let [l, sg, sv] = *gs.get_unchecked(8 * b + g);
                for (v, tv) in t.iter_mut().enumerate() {
                    let a = _mm256_loadu_si256((*x.add(v * nb + b)).qs.as_ptr().add(32 * g).cast());
                    let p = _mm256_maddubs_epi16(l, _mm256_sign_epi8(a, sg));
                    *tv = wssd::<VNNI>(*tv, p, sv);
                }
            }
            acc = _mm256_fmadd_ps(
                _mm256_mul_ps(_mm256_set1_ps(*ds.get_unchecked(b)), d8s::<NV>(x, nb, b)),
                _mm256_cvtepi32_ps(totals(&t)),
                acc,
            );
        }
        store_nv::<NV>(_mm256_mul_ps(acc, _mm256_set1_ps(fin)), y, ys);
    }
}

/// Rows of an IQ type (IQ4_XS, IQ3_S, the grid types, IQ1_M) against more than 8 vectors: each row unpacked once
/// (iq_unpack), then 8 vectors a pass over it (iqu_pass), with each_row's bits.
#[inline(always)]
unsafe fn iq_rows_unpacked<const T: u32, const VNNI: u8>(
    w: &[u8],
    row_bytes: usize,
    rows: usize,
    x: Q8s,
    nv: usize,
    y: *mut f32,
    ys: usize,
) {
    let nb = x.len() / nv;
    let fin = if T == 21 || T == 23 { 1.0 } else { crate::iqg_final(T) };
    let (mut gs, mut ds) = (Vec::with_capacity(8 * nb), Vec::with_capacity(nb));
    // SAFETY: matmul's lengths: row r is inside w and holds nb blocks, x nv vectors of nb; a pass takes at most the
    // nv - v0 left, and y is writable at v * ys + r (matmul's contract)
    unsafe {
        for r in 0..rows {
            iq_unpack::<T>(w.as_ptr().add(r * row_bytes), nb, &mut gs, &mut ds);
            let mut v0 = 0;
            while v0 < nv {
                let (xs, yr) = (x.k.as_ptr().add(v0 * nb), y.add(v0 * ys + r));
                match nv - v0 {
                    1 => iqu_pass::<1, VNNI>(&gs, &ds, xs, nb, yr, ys, fin),
                    2 => iqu_pass::<2, VNNI>(&gs, &ds, xs, nb, yr, ys, fin),
                    3 => iqu_pass::<3, VNNI>(&gs, &ds, xs, nb, yr, ys, fin),
                    4 => iqu_pass::<4, VNNI>(&gs, &ds, xs, nb, yr, ys, fin),
                    5 => iqu_pass::<5, VNNI>(&gs, &ds, xs, nb, yr, ys, fin),
                    6 => iqu_pass::<6, VNNI>(&gs, &ds, xs, nb, yr, ys, fin),
                    7 => iqu_pass::<7, VNNI>(&gs, &ds, xs, nb, yr, ys, fin),
                    _ => iqu_pass::<8, VNNI>(&gs, &ds, xs, nb, yr, ys, fin),
                }
                v0 += 8;
            }
        }
    }
}

/// s + the four byte products of each lane of u (unsigned) and a (signed), in VNNI form VNNI (1 or 2).
#[inline(always)]
unsafe fn dpacc<const VNNI: u8>(s: __m256i, u: __m256i, a: __m256i) -> __m256i {
    // SAFETY: register arithmetic; VNNI is a form the CPU has (iq_gemm8 picks it by vnni)
    unsafe { if VNNI == 2 { _mm256_dpbusd_epi32(s, u, a) } else { _mm256_dpbusd_avx_epi32(s, u, a) } }
}

/// Rows of an IQ type (IQ4_XS 23, IQ3_S 21, the grid types 16, 17, 18, 22 and IQ1_M 29) or Q3_K (11, its weights as
/// value - 4 under its sixteen scales) against many vectors, 8 rows
/// at a time with one row in each int32 lane: the scheme of x86::q45k_gemm8 on iq_group_x86's values. Each group of
/// the 8 rows is made once, its signed weights w moved to w + 128 (unsigned, |w| <= 127) and transposed. Then, for
/// each vector, vpdpbusd gives each row's sum of (w + 128) x a for each run of 16 in its lane, 128 x the run's
/// activation sum (bsums) is taken off, and the run's scale multiplies it (vpmulld): exactly the integer iqg_pass,
/// iq3s_pass, iq4xs_pass and q3k_pass form. The float steps are theirs, lane by lane: acc = fma(d_w x d8, sum, acc)
/// block by block, then the type's final factor. So the bits are each_row's (parity test). AVX2's maddubs would
/// saturate on w + 128, so this needs VNNI (vnni() > 0); rows must be a multiple of 8.
///
/// # Safety
/// AVX2, FMA, F16C and VNNI in either form; w holds rows * row_bytes (row_bytes >= nb x the block size) and x holds
/// nv x nb blocks; y is valid for writes at v * y_stride + r for v < nv and r < rows, with no other access to those
/// elements during the call.
pub unsafe fn iq_gemm8(
    ty: u32,
    w: &[u8],
    row_bytes: usize,
    rows: usize,
    x: &[BlockQ8K],
    nv: usize,
    y: *mut f32,
    ys: usize,
) {
    let nb = x.len() / nv.max(1);
    let bb = match ty {
        11 => crate::Q3_K_BLOCK,
        21 => crate::IQ3_S_BLOCK,
        23 => crate::IQ4_XS_BLOCK,
        16 | 17 | 18 | 22 | 29 => crate::iqg_block_bytes(ty),
        _ => panic!("iq_gemm8: type {ty}"),
    };
    assert!(nv > 0 && x.len() == nv * nb && rows.is_multiple_of(8) && row_bytes >= nb * bb);
    assert!(w.len() >= rows * row_bytes);
    macro_rules! go {
        ($t:literal) => {
            match vnni() {
                1 => iq_gemm8_vnni::<$t>(w, row_bytes, rows, x, nv, y, ys),
                2 => iq_gemm8_512::<$t>(w, row_bytes, rows, x, nv, y, ys),
                _ => panic!("iq_gemm8: the CPU has no VNNI"),
            }
        };
    }
    // SAFETY: the lengths are checked above, and each form is called only where vnni() says the CPU has it
    unsafe {
        match ty {
            11 => go!(11),
            16 => go!(16),
            17 => go!(17),
            18 => go!(18),
            21 => go!(21),
            22 => go!(22),
            23 => go!(23),
            _ => go!(29),
        }
    }
}

#[target_feature(enable = "avx2,fma,f16c,avxvnni")]
unsafe fn iq_gemm8_vnni<const T: u32>(
    w: &[u8],
    rb: usize,
    rows: usize,
    x: &[BlockQ8K],
    nv: usize,
    y: *mut f32,
    ys: usize,
) {
    // SAFETY: iq_gemm8's call, with the lengths it checked; the features enabled here are the ones VNNI form 1 uses
    unsafe { iq_gemm8_t::<T, 1>(w, rb, rows, x, nv, y, ys) }
}

#[target_feature(enable = "avx2,fma,f16c,avx512vnni,avx512vl")]
unsafe fn iq_gemm8_512<const T: u32>(
    w: &[u8],
    rb: usize,
    rows: usize,
    x: &[BlockQ8K],
    nv: usize,
    y: *mut f32,
    ys: usize,
) {
    // SAFETY: iq_gemm8's call, with the lengths it checked; the features enabled here are the ones VNNI form 2 uses
    unsafe { iq_gemm8_t::<T, 2>(w, rb, rows, x, nv, y, ys) }
}

#[inline(always)]
unsafe fn iq_gemm8_t<const T: u32, const VNNI: u8>(
    w: &[u8],
    row_bytes: usize,
    rows: usize,
    x: &[BlockQ8K],
    nv: usize,
    y: *mut f32,
    ys: usize,
) {
    let nb = x.len() / nv;
    let bb = match T {
        11 => crate::Q3_K_BLOCK,
        21 => crate::IQ3_S_BLOCK,
        23 => crate::IQ4_XS_BLOCK,
        _ => crate::iqg_block_bytes(T),
    };
    let fin = if T == 11 || T == 21 || T == 23 { 1.0 } else { crate::iqg_final(T) };
    // SAFETY: iq_gemm8's lengths: rows r0..r0 + 8 are inside w, each of at least nb blocks of bb bytes; lo, hi, d and
    // o are eight numbers each, and y is writable at v * ys + r (iq_gemm8's contract)
    unsafe {
        let flip = _mm256_set1_epi8(-128);
        // on the stack for up to 64 vectors, else on the heap
        let mut stack = core::mem::MaybeUninit::<[__m256; 64]>::uninit();
        let mut heap = Vec::new();
        let acc: &mut [__m256] = if nv <= 64 {
            crate::zeroed_prefix(&mut stack, nv)
        } else {
            heap.resize(nv, _mm256_setzero_ps());
            &mut heap
        };
        // lane r of wt[8g + j] holds weights 4j..4j+3 of group g of row r, plus 128; lane r of sc[2g] and sc[2g + 1]
        // holds that group's scale for weights 0-15 and 16-31
        let mut wt = [_mm256_setzero_si256(); 64];
        let mut sc = [_mm256_setzero_si256(); 16];
        for r0 in (0..rows).step_by(8) {
            acc.fill(_mm256_setzero_ps());
            for b in 0..nb {
                let bs: [&[u8]; 8] = core::array::from_fn(|i| {
                    core::slice::from_raw_parts(w.as_ptr().add((r0 + i) * row_bytes + b * bb), bb)
                });
                for g in 0..8 {
                    let mut u = [_mm256_setzero_si256(); 8];
                    let (mut lo, mut hi) = ([0i32; 8], [0i32; 8]);
                    for i in 0..8 {
                        let [l, sg, sv] = iq_group_x86::<T>(bs[i], g);
                        u[i] = _mm256_xor_si256(_mm256_sign_epi8(l, sg), flip);
                        lo[i] = _mm256_extract_epi16::<0>(sv) as i16 as i32;
                        hi[i] = _mm256_extract_epi16::<8>(sv) as i16 as i32;
                    }
                    wt[8 * g..8 * g + 8].copy_from_slice(&crate::x86_gemm::transpose8(&u));
                    sc[2 * g] = _mm256_loadu_si256(lo.as_ptr().cast());
                    sc[2 * g + 1] = _mm256_loadu_si256(hi.as_ptr().cast());
                }
                let d: [f32; 8] = core::array::from_fn(|i| {
                    let s = bs[i];
                    let d16 = match T {
                        11 => u16::from_le_bytes([s[108], s[109]]),
                        21 | 23 => u16::from_le_bytes([s[0], s[1]]),
                        _ => crate::iqg_d::<T>(s),
                    };
                    crate::f16_to_f32(d16)
                });
                let dw = _mm256_loadu_ps(d.as_ptr());
                let mut v = 0;
                while v + 4 <= nv {
                    iq_gemm8_vecs::<4, VNNI>(&wt, &sc, dw, x, v, nb, b, acc);
                    v += 4;
                }
                while v < nv {
                    iq_gemm8_vecs::<1, VNNI>(&wt, &sc, dw, x, v, nb, b, acc);
                    v += 1;
                }
            }
            let fv = _mm256_set1_ps(fin);
            for (v, a) in acc.iter().enumerate() {
                let mut o = [0.0f32; 8];
                _mm256_storeu_ps(o.as_mut_ptr(), _mm256_mul_ps(*a, fv));
                for (i, &val) in o.iter().enumerate() {
                    *y.add(v * ys + r0 + i) = val;
                }
            }
        }
    }
}

/// Block b of vectors v0..v0 + V against iq_gemm8's 8 transposed rows: the exact block sums, then the float step.
#[inline(always)]
#[allow(clippy::too_many_arguments)]
unsafe fn iq_gemm8_vecs<const V: usize, const VNNI: u8>(
    wt: &[__m256i; 64],
    sc: &[__m256i; 16],
    dw: __m256,
    x: &[BlockQ8K],
    v0: usize,
    nb: usize,
    b: usize,
    acc: &mut [__m256],
) {
    // SAFETY: iq_gemm8_t's call: v0 + V <= nv and b < nb, with x nv * nb blocks and acc nv registers; the 64 dwords
    // are qs' 256 bytes
    unsafe {
        let xb: [&BlockQ8K; V] = core::array::from_fn(|k| x.get_unchecked((v0 + k) * nb + b));
        let qa: [*const i32; V] = core::array::from_fn(|k| xb[k].qs.as_ptr() as *const i32);
        let mut isum = [_mm256_setzero_si256(); V];
        for g in 0..8 {
            for u in 0..V {
                let (mut s0, mut s1) = (_mm256_setzero_si256(), _mm256_setzero_si256());
                for j in 0..4 {
                    s0 = dpacc::<VNNI>(s0, wt[8 * g + j], _mm256_set1_epi32(qa[u].add(8 * g + j).read_unaligned()));
                    s1 = dpacc::<VNNI>(
                        s1,
                        wt[8 * g + 4 + j],
                        _mm256_set1_epi32(qa[u].add(8 * g + 4 + j).read_unaligned()),
                    );
                }
                // the +128 on every weight, taken off with each run's activation sum (exact)
                let (b0, b1) = (xb[u].bsums[2 * g] as i32, xb[u].bsums[2 * g + 1] as i32);
                let s0 = _mm256_sub_epi32(s0, _mm256_set1_epi32(128 * b0));
                let s1 = _mm256_sub_epi32(s1, _mm256_set1_epi32(128 * b1));
                isum[u] = _mm256_add_epi32(
                    isum[u],
                    _mm256_add_epi32(_mm256_mullo_epi32(s0, sc[2 * g]), _mm256_mullo_epi32(s1, sc[2 * g + 1])),
                );
            }
        }
        for u in 0..V {
            let a = acc.get_unchecked_mut(v0 + u);
            *a = _mm256_fmadd_ps(_mm256_mul_ps(dw, _mm256_set1_ps(xb[u].d)), _mm256_cvtepi32_ps(isum[u]), *a);
        }
    }
}

/// Rows of type ty against nv vectors: the K and IQ types (Q3_K, Q4_K, Q5_K, Q6_K, IQ4_XS, IQ3_S and the grid types
/// IQ2_XXS, IQ2_XS, IQ2_S, IQ3_XXS) up to 8 a pass, with the float steps done across the vectors (TORC_X86_WIDE=0
/// makes it 4), and the block-position types up to 4.
#[inline(always)]
unsafe fn each_row<const VNNI: u8>(
    ty: u32,
    w: &[u8],
    row_bytes: usize,
    rows: usize,
    x: Q8s,
    nv: usize,
    y: *mut f32,
    ys: usize,
) {
    let nb = x.len() / nv;
    // TORC_X86_WIDE=0: the K and IQ types take 4 vectors a pass
    static WIDE: std::sync::LazyLock<bool> = std::sync::LazyLock::new(|| !crate::switches::is("TORC_X86_WIDE", "0"));
    // TORC_X86_IQU=0: IQ2_XS, IQ3_XXS, IQ3_S and IQ1_M make each group again for every 8 vectors instead of unpacking
    // the row once. Those four cost the most to make; for IQ2_XXS, IQ2_S and IQ4_XS reading the unpacked groups back
    // is slower than making them again in registers.
    static IQU: std::sync::LazyLock<bool> = std::sync::LazyLock::new(|| !crate::switches::is("TORC_X86_IQU", "0"));
    if *WIDE && *IQU && nv > 8 {
        // SAFETY: matmul's call, with the lengths it checked and its contract for y
        unsafe {
            match ty {
                17 => return iq_rows_unpacked::<17, VNNI>(w, row_bytes, rows, x, nv, y, ys),
                18 => return iq_rows_unpacked::<18, VNNI>(w, row_bytes, rows, x, nv, y, ys),
                21 => return iq_rows_unpacked::<21, VNNI>(w, row_bytes, rows, x, nv, y, ys),
                29 => return iq_rows_unpacked::<29, VNNI>(w, row_bytes, rows, x, nv, y, ys),
                _ => {}
            }
        }
    }
    // SAFETY: matmul's lengths: row r is inside w, and x (its K-quants' blocks and its 32-groups alike) holds nv
    // vectors of nb; a pass takes at most the nv - v0 left, and y is writable at v * ys + r (matmul's contract)
    unsafe {
        for r in 0..rows {
            let wr = w.as_ptr().add(r * row_bytes);
            let mut v0 = 0;
            while *WIDE && matches!(ty, 11 | 12 | 13 | 14 | 16 | 17 | 18 | 21 | 22 | 23 | 29) && v0 < nv {
                let (xs, yr) = (x.k.as_ptr().add(v0 * nb), y.add(v0 * ys + r));
                macro_rules! go8 {
                    ($n:literal) => {
                        match ty {
                            11 => q3k_pass::<$n, VNNI>(wr, xs, nb, yr, ys),
                            23 => iq4xs_pass::<$n, VNNI>(wr, xs, nb, yr, ys),
                            21 => iq3s_pass::<$n, VNNI>(wr, xs, nb, yr, ys),
                            16 => iqg_pass::<$n, VNNI, 16>(wr, xs, nb, yr, ys),
                            17 => iqg_pass::<$n, VNNI, 17>(wr, xs, nb, yr, ys),
                            18 => iqg_pass::<$n, VNNI, 18>(wr, xs, nb, yr, ys),
                            22 => iqg_pass::<$n, VNNI, 22>(wr, xs, nb, yr, ys),
                            29 => iqg_pass::<$n, VNNI, 29>(wr, xs, nb, yr, ys),
                            12 => q45k_pass::<$n, VNNI, false>(wr, xs, nb, yr, ys),
                            13 => q45k_pass::<$n, VNNI, true>(wr, xs, nb, yr, ys),
                            _ => q6k_pass::<$n, VNNI>(wr, xs, nb, yr, ys),
                        }
                    };
                }
                match nv - v0 {
                    1 => go8!(1),
                    2 => go8!(2),
                    3 => go8!(3),
                    4 => go8!(4),
                    5 => go8!(5),
                    6 => go8!(6),
                    7 => go8!(7),
                    _ => go8!(8),
                }
                v0 += 8;
            }
            while v0 < nv {
                let (xs, xg, yr) = (x.k.as_ptr().add(v0 * nb), x.g.as_ptr().add(v0 * nb), y.add(v0 * ys + r));
                macro_rules! go {
                    ($n:literal) => {
                        match ty {
                            8 => lanes_pass::<$n, VNNI, 0>(wr, xg, nb, yr, ys),
                            3 => lanes_pass::<$n, VNNI, 1>(wr, xg, nb, yr, ys),
                            20 => lanes_pass::<$n, VNNI, 2>(wr, xg, nb, yr, ys),
                            7 => lanes_pass::<$n, VNNI, 3>(wr, xg, nb, yr, ys),
                            6 => lanes_pass::<$n, VNNI, 4>(wr, xg, nb, yr, ys),
                            39 => lanes_pass::<$n, VNNI, 5>(wr, xg, nb, yr, ys),
                            11 => q3k_pass::<$n, VNNI>(wr, xs, nb, yr, ys),
                            23 => iq4xs_pass::<$n, VNNI>(wr, xs, nb, yr, ys),
                            21 => iq3s_pass::<$n, VNNI>(wr, xs, nb, yr, ys),
                            16 => iqg_pass::<$n, VNNI, 16>(wr, xs, nb, yr, ys),
                            17 => iqg_pass::<$n, VNNI, 17>(wr, xs, nb, yr, ys),
                            18 => iqg_pass::<$n, VNNI, 18>(wr, xs, nb, yr, ys),
                            22 => iqg_pass::<$n, VNNI, 22>(wr, xs, nb, yr, ys),
                            29 => iqg_pass::<$n, VNNI, 29>(wr, xs, nb, yr, ys),
                            12 => q45k_pass::<$n, VNNI, false>(wr, xs, nb, yr, ys),
                            13 => q45k_pass::<$n, VNNI, true>(wr, xs, nb, yr, ys),
                            _ => q6k_pass::<$n, VNNI>(wr, xs, nb, yr, ys),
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

#[target_feature(enable = "avxvnni")]
unsafe fn rows_vnni(ty: u32, w: &[u8], row_bytes: usize, rows: usize, x: Q8s, nv: usize, y: *mut f32, ys: usize) {
    // SAFETY: matmul's call, with the lengths it checked; the features enabled here are the ones VNNI form 1 uses
    unsafe { each_row::<1>(ty, w, row_bytes, rows, x, nv, y, ys) }
}

#[target_feature(enable = "avx512vnni,avx512vl")]
unsafe fn rows_vnni512(ty: u32, w: &[u8], row_bytes: usize, rows: usize, x: Q8s, nv: usize, y: *mut f32, ys: usize) {
    // SAFETY: matmul's call, with the lengths it checked; the features enabled here are the ones VNNI form 2 uses
    unsafe { each_row::<2>(ty, w, row_bytes, rows, x, nv, y, ys) }
}

/// The VNNI form matmul uses: AVX-VNNI where the CPU has it, else AVX512-VNNI's on 256-bit registers where it has
/// that (with AVX512VL), else none (0, 1, 2 as for dot4). TORC_VNNI=0 turns both off; the integers are the same in
/// all three.
pub fn vnni() -> u8 {
    static V: std::sync::LazyLock<u8> = std::sync::LazyLock::new(|| {
        if crate::switches::is("TORC_VNNI", "0") {
            0
        } else if std::arch::is_x86_feature_detected!("avxvnni") {
            1
        } else if std::arch::is_x86_feature_detected!("avx512vnni") && std::arch::is_x86_feature_detected!("avx512vl") {
            2
        } else {
            0
        }
    });
    *V
}

/// Whether the engine sends this type to matmul (the grid IQ types unless TORC_IQG=0: crate::iqg_on).
pub fn covers(ty: u32) -> bool {
    matches!(ty, 3 | 6 | 7 | 8 | 11 | 12 | 13 | 14 | 20 | 21 | 23 | 39) || crate::iqg_on(ty)
}

/// Rows of Q8_0 (ty 8), Q4_1 (3), Q5_0 (6), Q5_1 (7), IQ4_NL (20), MXFP4 (39), Q6_K (14), Q3_K (11), Q4_K (12), Q5_K
/// (13), IQ4_XS (23), IQ3_S (21) or a grid type (IQ2_XXS 16, IQ2_XS 17, IQ3_XXS 18, IQ2_S 22), (weight row r beginning
/// at byte r * row_bytes of w) times nv vectors of x.len() /
/// nv blocks of 256, with vector v's outputs going to y[v * ys + r]. It uses VNNI where the CPU has it, in either form
/// (vnni(); TORC_VNNI=0 turns it off; the integers are the same either way).
///
/// # Safety
/// The CPU must have AVX2, FMA and F16C (the build's x86-64-v3), and y[v * ys + r] must be writable for v < nv and r <
/// rows.
pub unsafe fn matmul(ty: u32, w: &[u8], row_bytes: usize, rows: usize, x: Q8s, nv: usize, y: *mut f32, ys: usize) {
    let nb = x.len() / nv.max(1);
    let bpb = match ty {
        8 => 8 * Q8_0_BLOCK,
        3 => 8 * Q4_1_BLOCK,
        7 => 8 * Q5_1_BLOCK,
        6 => 8 * Q5_0_BLOCK,
        20 => 8 * IQ4NL_BLOCK,
        39 => 8 * crate::MXFP4_BLOCK,
        14 => Q6_K_BLOCK,
        12 => Q4_K_BLOCK,
        11 => crate::Q3_K_BLOCK,
        23 => crate::IQ4_XS_BLOCK,
        21 => crate::IQ3_S_BLOCK,
        16 | 17 | 18 | 22 | 29 => crate::iqg_block_bytes(ty),
        13 => Q5_K_BLOCK,
        _ => panic!("x86mm: type {ty}"),
    };
    assert!(nv >= 1 && x.len() == nv * nb && row_bytes >= nb * bpb && w.len() >= rows * row_bytes);
    // SAFETY: the lengths are checked above, each VNNI form is taken only where the CPU has it, and y is the caller's
    // contract
    unsafe {
        match vnni() {
            1 => rows_vnni(ty, w, row_bytes, rows, x, nv, y, ys),
            2 => rows_vnni512(ty, w, row_bytes, rows, x, nv, y, ys),
            _ => each_row::<0>(ty, w, row_bytes, rows, x, nv, y, ys),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The grid IQ types (IQ2_XXS, IQ2_XS, IQ3_XXS, IQ2_S) give exactly the portable kernels' bits, for 1 to 9 and 17
    /// vectors, through matmul (VNNI where this CPU has it) and through the AVX2 form.
    #[test]
    fn iqg_bit_identical() {
        if !(is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") && is_x86_feature_detected!("f16c")) {
            return;
        }
        let mut s = 0x9e37_79b9_7f4a_7c15u64;
        let mut next = move || {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            s
        };
        for ty in [16u32, 17, 18, 22, 29] {
            let bb = crate::iqg_block_bytes(ty);
            for nb in [1usize, 3] {
                for rows in [1usize, 5, 16] {
                    let w: Vec<u8> =
                        (0..rows * nb).flat_map(|_| crate::quant::iqgrid::iqg_test_block(ty, &mut next)).collect();
                    for nv in (1..=9usize).chain([17]) {
                        let x: Vec<f32> =
                            (0..nv * nb * 256).map(|_| (next() >> 40) as f32 / (1u64 << 23) as f32 - 1.0).collect();
                        let mut xq = crate::Q8::new(nv * nb);
                        crate::q8k::quantize(&x, xq.view_mut());
                        let stride = rows + 1;
                        let (mut a, mut b, mut c) =
                            (vec![0f32; nv * stride], vec![0f32; nv * stride], vec![0f32; nv * stride]);
                        let k = xq.view().k;
                        match ty {
                            16 => crate::iq2xxs_matmul_scalar(&w, nb * bb, rows, k, nv, &mut a, stride),
                            17 => crate::iq2xs_matmul_scalar(&w, nb * bb, rows, k, nv, &mut a, stride),
                            18 => crate::iq3xxs_matmul_scalar(&w, nb * bb, rows, k, nv, &mut a, stride),
                            22 => crate::iq2s_matmul_scalar(&w, nb * bb, rows, k, nv, &mut a, stride),
                            _ => crate::iq1m_matmul_scalar(&w, nb * bb, rows, k, nv, &mut a, stride),
                        }
                        // SAFETY: the buffers are made for these sizes above, and the CPU's features are checked at
                        // the top
                        unsafe {
                            matmul(ty, &w, nb * bb, rows, xq.view(), nv, b.as_mut_ptr(), stride);
                            each_row::<0>(ty, &w, nb * bb, rows, xq.view(), nv, c.as_mut_ptr(), stride);
                        }
                        let bits = |v: &[f32]| v.iter().map(|f| f.to_bits()).collect::<Vec<_>>();
                        assert_eq!(bits(&a), bits(&b), "type {ty} nb {nb} rows {rows} nv {nv}");
                        assert_eq!(bits(&a), bits(&c), "avx2: type {ty} nb {nb} rows {rows} nv {nv}");
                    }
                }
            }
        }
    }

    /// Q5_0 rows give exactly the bits of the same matrix stored as Q8_0 (each weight q - 16 under the block's scale),
    /// for 1 to 9 vectors: after the unpack Q5_0 follows Q8_0's path, and Q8_0 is parity-tested against the reference.
    #[test]
    fn q5_0_as_q8_0_bit_identical() {
        if !(is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") && is_x86_feature_detected!("f16c")) {
            return;
        }
        let mut s = 0x9e37_79b9_7f4a_7c15u64;
        let mut next = move || {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            s
        };
        for nb in [1usize, 3] {
            for rows in [1usize, 5, 16] {
                let mut w5 = vec![0u8; rows * nb * 8 * Q5_0_BLOCK];
                for blk in w5.chunks_exact_mut(Q5_0_BLOCK) {
                    let h = (next() as u16 & 0x83ff) | ((((next() % 20) + 4) as u16) << 10);
                    blk[..2].copy_from_slice(&h.to_le_bytes());
                    blk[2..].iter_mut().for_each(|b| *b = next() as u8);
                }
                let w8: Vec<u8> = w5
                    .chunks_exact(Q5_0_BLOCK)
                    .flat_map(|s| {
                        let qh = u32::from_le_bytes([s[2], s[3], s[4], s[5]]);
                        let mut o = [0u8; Q8_0_BLOCK];
                        o[..2].copy_from_slice(&s[..2]);
                        for j in 0..16 {
                            o[2 + j] = (((s[6 + j] & 15) | ((qh >> j) as u8 & 1) << 4) as i8 - 16) as u8;
                            o[18 + j] = (((s[6 + j] >> 4) | ((qh >> (j + 16)) as u8 & 1) << 4) as i8 - 16) as u8;
                        }
                        o
                    })
                    .collect();
                for nv in 1..=9usize {
                    let x: Vec<f32> =
                        (0..nv * nb * 256).map(|_| (next() >> 40) as f32 / (1u64 << 23) as f32 - 1.0).collect();
                    let mut xq = crate::Q8::new(nv * nb);
                    crate::q8k::quantize(&x, xq.view_mut());
                    let stride = rows + 1;
                    let (mut a, mut b) = (vec![0f32; nv * stride], vec![0f32; nv * stride]);
                    // SAFETY: the buffers are made for these sizes above, and the CPU's features are checked at the
                    // top
                    unsafe {
                        matmul(6, &w5, nb * 8 * Q5_0_BLOCK, rows, xq.view(), nv, a.as_mut_ptr(), stride);
                        matmul(8, &w8, nb * 8 * Q8_0_BLOCK, rows, xq.view(), nv, b.as_mut_ptr(), stride);
                    }
                    let bits = |v: &[f32]| v.iter().map(|f| f.to_bits()).collect::<Vec<_>>();
                    assert_eq!(bits(&a), bits(&b), "nb {nb} rows {rows} nv {nv}");
                }
            }
        }
    }
}
