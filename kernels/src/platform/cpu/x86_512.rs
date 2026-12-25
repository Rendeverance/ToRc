//! x86_512.rs - rows against many vectors on 512-bit registers, for the CPUs that have AVX512-VNNI and not AVX-VNNI
//! (AMD Zen 4; `on`). It is the scheme of x86::q6k_gemm8, x86::q45k_gemm8, x86mm::iq_gemm8 and x86_gemm with 16 rows a
//! pass, one row in each int32 lane:
//!
//! - The block of the 16 rows is transposed as it lies in the file, four rows a load (quads), and its fields are taken
//!   apart afterwards, sixteen rows an instruction. So a nibble type shuffles 128 bytes a row and block, not 256. The
//!   grid types' entries are copied from their table straight to their place among the rows, and their signs stay bits
//!   until they are used (grid_block).
//! - Up to eight vectors go over that block together. A weight register is loaded once for all of them, each vector's
//!   four activations are broadcast by the VPDPBUSD itself, and the integer sums stay in registers over the block.
//! - The offset that makes signed weights unsigned (128, Q6_K's 32, Q3_K's 4) comes off once a block, as offset x the
//!   sum of scale x activation sum (VPDPWSSD), and not once a group.
//! - The next 16 rows are asked for while the present ones are multiplied (Ahead).
//!
//! Integer sums are exact whatever instructions compute them. The float steps are the 256-bit kernels', lane by lane in
//! the same order, so the bits are theirs (parity test).

use crate::{BlockQ8K, Groups32};
use core::arch::x86_64::*;

/// Rows a pass, one in each int32 lane.
pub const ROWS: usize = 16;

/// Whether these kernels run: the CPU has AVX512-VNNI and the AVX-512 parts used here (F, BW, VL), and x86mm::vnni
/// chose that form, so a CPU with AVX-VNNI stays on the 256-bit kernels, and TORC_VNNI=0 turns both off.
pub fn on() -> bool {
    static ON: std::sync::LazyLock<bool> = std::sync::LazyLock::new(|| {
        crate::x86mm::vnni() == 2
            && std::arch::is_x86_feature_detected!("avx512f")
            && std::arch::is_x86_feature_detected!("avx512bw")
    });
    *ON
}

/// Dword q (0..4) of the 16 bytes at each of 16 pointers: lane r of out[q] is row r's.
#[inline(always)]
unsafe fn quads(p: impl Fn(usize) -> *const u8) -> [__m512i; 4] {
    // SAFETY: the caller's p(r) holds the 16 bytes read, for r < 16; AVX-512F is on in every caller
    unsafe {
        let l = |r: usize| _mm_loadu_si128(p(r).cast());
        let a = |i: usize| {
            let z = _mm512_inserti32x4::<1>(_mm512_castsi128_si512(l(i)), l(i + 4));
            _mm512_inserti32x4::<3>(_mm512_inserti32x4::<2>(z, l(i + 8)), l(i + 12))
        };
        let (a0, a1, a2, a3) = (a(0), a(1), a(2), a(3));
        let (t0, t1) = (_mm512_unpacklo_epi32(a0, a1), _mm512_unpackhi_epi32(a0, a1));
        let (t2, t3) = (_mm512_unpacklo_epi32(a2, a3), _mm512_unpackhi_epi32(a2, a3));
        [
            _mm512_unpacklo_epi64(t0, t2),
            _mm512_unpackhi_epi64(t0, t2),
            _mm512_unpacklo_epi64(t1, t3),
            _mm512_unpackhi_epi64(t1, t3),
        ]
    }
}

/// The fp16 numbers at p(r), r < 16, widened (exact).
#[inline(always)]
unsafe fn halves(p: impl Fn(usize) -> *const u8) -> __m512 {
    // SAFETY: the caller's p(r) holds the 2 bytes read, for r < 16
    unsafe {
        let h: [u16; 16] = std::array::from_fn(|r| p(r).cast::<u16>().read_unaligned());
        _mm512_cvtph_ps(_mm256_loadu_si256(h.as_ptr().cast()))
    }
}

/// The low (HI = false) or high fp16 of each dword of z, widened (exact).
#[inline(always)]
unsafe fn half_of<const HI: bool>(z: __m512i) -> __m512 {
    // SAFETY: register arithmetic, no memory touched
    unsafe { _mm512_cvtph_ps(_mm512_cvtepi32_epi16(if HI { _mm512_srli_epi32::<16>(z) } else { z })) }
}

/// The low and the high nibble of each byte.
#[inline(always)]
unsafe fn nibbles(z: __m512i) -> (__m512i, __m512i) {
    // SAFETY: register arithmetic, no memory touched
    unsafe {
        let low4 = _mm512_set1_epi8(15);
        (_mm512_and_si512(z, low4), _mm512_and_si512(_mm512_srli_epi16::<4>(z), low4))
    }
}

/// One block of 16 rows of a type with blocks of 256. Lane r of each register is row r's.
struct Panel {
    /// w[i]: weights 4i..4i + 3, as unsigned bytes
    w: [__m512i; 64],
    /// the scale of each 16 weights, or of each 32 (the first 8)
    sc: [__m512i; 16],
    /// pairs of int16 for the activation sums: scales 2p and 2p + 1, or for Q4_K and Q5_K the mins
    sp: [__m512i; 8],
    d: __m512,
    dmin: __m512,
}

/// Whether type t has one scale for each 32 weights (the others have one for each 16).
const fn wide_scale(t: u32) -> bool {
    matches!(t, 12 | 13 | 16 | 18 | 21 | 23)
}

/// log2 of the offset on type t's weights in the panel (Q4_K's and Q5_K's have none).
const fn offset_log2(t: u32) -> u32 {
    match t {
        11 => 2,
        14 => 5,
        _ => 7,
    }
}

/// A block's bytes for the types k_gemm16 takes, 0 for the others.
pub fn k_block_bytes(ty: u32) -> usize {
    match ty {
        11 => crate::Q3_K_BLOCK,
        12 => 144,
        13 => 176,
        14 => 210,
        21 => crate::IQ3_S_BLOCK,
        23 => crate::IQ4_XS_BLOCK,
        16 | 17 | 18 | 22 | 29 => crate::iqg_block_bytes(ty),
        _ => 0,
    }
}

/// The scales (int8, dword q of a row's 16 in s[q]) as the panel keeps them. With WIDE there are 8, one for each 32
/// weights, in s[0] and s[1]; the pairs come from s[2] and s[3] with MINS, else from the scales.
#[inline(always)]
unsafe fn put_scales<const WIDE: bool, const MINS: bool>(s: &[__m512i; 4], p: &mut Panel) {
    // SAFETY: register arithmetic; the indices stay inside the panel
    unsafe {
        let n = if WIDE { 2 } else { 4 };
        for q in 0..n {
            p.sc[4 * q] = _mm512_srai_epi32::<24>(_mm512_slli_epi32::<24>(s[q]));
            p.sc[4 * q + 1] = _mm512_srai_epi32::<24>(_mm512_slli_epi32::<16>(s[q]));
            p.sc[4 * q + 2] = _mm512_srai_epi32::<24>(_mm512_slli_epi32::<8>(s[q]));
            p.sc[4 * q + 3] = _mm512_srai_epi32::<24>(s[q]);
            // each byte into the high half of an int16, then down with its sign. In each 128-bit lane lo has the two
            // pairs of dword 0 and those of dword 1, hi those of dwords 2 and 3
            let z = s[if MINS { q + 2 } else { q }];
            let lo = _mm512_castsi512_ps(_mm512_srai_epi16::<8>(_mm512_unpacklo_epi8(z, z)));
            let hi = _mm512_castsi512_ps(_mm512_srai_epi16::<8>(_mm512_unpackhi_epi8(z, z)));
            p.sp[2 * q] = _mm512_castps_si512(_mm512_shuffle_ps::<0b10_00_10_00>(lo, hi));
            p.sp[2 * q + 1] = _mm512_castps_si512(_mm512_shuffle_ps::<0b11_01_11_01>(lo, hi));
        }
    }
}

/// One block of each of 16 rows (its first byte at at(r)) into the panel, for type T.
#[inline(always)]
unsafe fn unpack<const T: u32>(at: impl Fn(usize) -> *const u8, p: &mut Panel) {
    // SAFETY: at(r) is a whole block of type T for r < 16, and every read ends inside it (Q4_K 144 bytes, Q5_K 176,
    // Q6_K 210, Q3_K 110, IQ4_XS 136); IQ1_M's rows are read through slices
    unsafe {
        let offs = |o: usize| quads(|r| at(r).add(o));
        match T {
            12 | 13 => {
                let [d, a, b, c] = offs(0);
                p.d = half_of::<false>(d);
                p.dmin = half_of::<true>(d);
                // crate::q45k_scales on 16 rows
                let (low6, low4) = (_mm512_set1_epi8(0x3f), _mm512_set1_epi8(15));
                let hi2 = _mm512_set1_epi8(0x30);
                let top = |z| _mm512_and_si512(_mm512_srli_epi32::<2>(z), hi2);
                let s0 = _mm512_and_si512(a, low6);
                let s1 = _mm512_or_si512(_mm512_and_si512(c, low4), top(a));
                let m0 = _mm512_and_si512(b, low6);
                let m1 = _mm512_or_si512(_mm512_and_si512(_mm512_srli_epi32::<4>(c), low4), top(b));
                put_scales::<true, true>(&[s0, s1, m0, m1], p);
                let mut qh = [_mm512_setzero_si512(); 8];
                if T == 13 {
                    qh[..4].copy_from_slice(&offs(16));
                    qh[4..].copy_from_slice(&offs(32));
                }
                let qs = if T == 13 { 48 } else { 16 };
                let b16 = _mm512_set1_epi8(16);
                for j in 0..4 {
                    for h in 0..2 {
                        let z = offs(qs + 32 * j + 16 * h);
                        for q in 0..4 {
                            let (mut lo, mut hi) = nibbles(z[q]);
                            if T == 13 {
                                // the fifth bit of weight n of sub-block k is bit k of qh[n]
                                let f = qh[4 * h + q];
                                let m0 = _mm512_test_epi8_mask(f, _mm512_set1_epi8((1u8 << (2 * j)) as i8));
                                let m1 = _mm512_test_epi8_mask(f, _mm512_set1_epi8((2u8 << (2 * j)) as i8));
                                lo = _mm512_mask_add_epi8(lo, m0, lo, b16);
                                hi = _mm512_mask_add_epi8(hi, m1, hi, b16);
                            }
                            p.w[16 * j + 4 * h + q] = lo;
                            p.w[16 * j + 8 + 4 * h + q] = hi;
                        }
                    }
                }
            }
            14 => {
                p.d = halves(|r| at(r).add(208));
                put_scales::<false, false>(&offs(192), p);
                let (low4, hi2) = (_mm512_set1_epi8(15), _mm512_set1_epi8(0x30));
                let f = |four: __m512i, two: __m512i| {
                    _mm512_or_si512(_mm512_and_si512(four, low4), _mm512_and_si512(two, hi2))
                };
                for n in 0..2 {
                    for h in 0..2 {
                        let (l0, l1) = (offs(64 * n + 16 * h), offs(64 * n + 32 + 16 * h));
                        let qh = offs(128 + 32 * n + 16 * h);
                        for q in 0..4 {
                            let i = 32 * n + 4 * h + q;
                            p.w[i] = f(l0[q], _mm512_slli_epi16::<4>(qh[q]));
                            p.w[i + 8] = f(l1[q], _mm512_slli_epi16::<2>(qh[q]));
                            p.w[i + 16] = f(_mm512_srli_epi16::<4>(l0[q]), qh[q]);
                            p.w[i + 24] = f(_mm512_srli_epi16::<4>(l1[q]), _mm512_srli_epi16::<2>(qh[q]));
                        }
                    }
                }
            }
            11 => {
                p.d = halves(|r| at(r).add(108));
                let s: [[u8; 16]; ROWS] =
                    core::array::from_fn(|r| core::mem::transmute(crate::x86mm::q3k_scales_x(at(r).add(96))));
                put_scales::<false, false>(&quads(|r| s[r].as_ptr()), p);
                let (three, four) = (_mm512_set1_epi8(3), _mm512_set1_epi8(4));
                for h in 0..2 {
                    let hm = offs(16 * h);
                    for n in 0..2 {
                        let qs = offs(32 + 32 * n + 16 * h);
                        for q in 0..4 {
                            for j in 0..4 {
                                // group g = 4n + j: the two bits at 2j, and bit g of hmask as the 4
                                let g = 4 * n + j;
                                let z = _mm512_srl_epi16(qs[q], _mm_cvtsi32_si128(2 * j as i32));
                                let lo = _mm512_and_si512(z, three);
                                let m = _mm512_test_epi8_mask(hm[q], _mm512_set1_epi8((1u8 << g) as i8));
                                p.w[8 * g + 4 * h + q] = _mm512_mask_add_epi8(lo, m, lo, four);
                            }
                        }
                    }
                }
            }
            23 => {
                // crate::iq4xs_scales on 16 rows: d and the scales' high bits, then their nibbles
                let [d, lo, _, _] = offs(0);
                p.d = half_of::<false>(d);
                let mut s = [_mm512_setzero_si512(); 4];
                let sh = _mm512_srli_epi32::<16>(d);
                for g in 0..8 {
                    let n = _mm512_and_si512(_mm512_srl_epi32(lo, _mm_cvtsi32_si128(4 * g)), _mm512_set1_epi32(15));
                    let t = _mm512_and_si512(_mm512_srl_epi32(sh, _mm_cvtsi32_si128(2 * g)), _mm512_set1_epi32(3));
                    let v = _mm512_or_si512(n, _mm512_slli_epi32::<4>(t));
                    let to = &mut s[g as usize / 4];
                    *to = _mm512_or_si512(*to, _mm512_sll_epi32(v, _mm_cvtsi32_si128(8 * (g % 4))));
                }
                let b32 = _mm512_set1_epi8(32);
                (s[0], s[1]) = (_mm512_sub_epi8(s[0], b32), _mm512_sub_epi8(s[1], b32));
                put_scales::<true, false>(&s, p);
                let lv = _mm512_broadcast_i32x4(_mm_loadu_si128(crate::IQ4_LEVELS.as_ptr().cast()));
                let lv = _mm512_xor_si512(lv, _mm512_set1_epi8(-128));
                for g in 0..8 {
                    let z = offs(8 + 16 * g);
                    for q in 0..4 {
                        let (a, b) = nibbles(z[q]);
                        p.w[8 * g + q] = _mm512_shuffle_epi8(lv, a);
                        p.w[8 * g + 4 + q] = _mm512_shuffle_epi8(lv, b);
                    }
                }
            }
            29 => {
                let mut s = [[0i8; 16]; ROWS];
                let mut d = [0u16; ROWS];
                let mut w = [[0u8; 256]; ROWS];
                let flip = _mm256_set1_epi8(-128);
                for r in 0..ROWS {
                    let bs = core::slice::from_raw_parts(at(r), k_block_bytes(T));
                    d[r] = crate::iqg_d::<T>(bs);
                    for g in 0..8 {
                        let [l, sg, sv] = crate::x86mm::iq1m_group_reg(bs, g);
                        let u = _mm256_xor_si256(_mm256_sign_epi8(l, sg), flip);
                        _mm256_storeu_si256(w[r].as_mut_ptr().add(32 * g).cast(), u);
                        s[r][2 * g] = _mm256_extract_epi16::<0>(sv) as i8;
                        s[r][2 * g + 1] = _mm256_extract_epi16::<8>(sv) as i8;
                    }
                }
                p.d = _mm512_cvtph_ps(_mm256_loadu_si256(d.as_ptr().cast()));
                put_scales::<false, false>(&quads(|r| s[r].as_ptr().cast()), p);
                for h in 0..16 {
                    p.w[4 * h..4 * h + 4].copy_from_slice(&quads(|r| w[r].as_ptr().add(16 * h)));
                }
            }
            _ => grid_block::<T>(at, p),
        }
    }
}

/// The 32 bits of each lane from its four 7-bit codes (bits 0..7, 7..14, 14..21, 21..28): each code and, as its eighth
/// bit, its parity (ggml's KSIGNS_IQ2XS).
#[inline(always)]
unsafe fn sign_bits(codes: __m512i) -> __m512i {
    // SAFETY: register arithmetic, no memory touched
    unsafe {
        let b = |k: i32| _mm512_set1_epi32(0x7f << (8 * k));
        let lo = _mm512_or_si512(_mm512_and_si512(codes, b(0)), _mm512_and_si512(_mm512_slli_epi32::<1>(codes), b(1)));
        let hi = _mm512_or_si512(
            _mm512_and_si512(_mm512_slli_epi32::<2>(codes), b(2)),
            _mm512_and_si512(_mm512_slli_epi32::<3>(codes), b(3)),
        );
        let c = _mm512_or_si512(lo, hi);
        let n = _mm512_and_si512(_mm512_xor_si512(c, _mm512_srli_epi16::<4>(c)), _mm512_set1_epi8(15));
        // bit 7 where the nibble has an odd number of ones
        let odd = _mm_setr_epi8(0, -128, -128, 0, -128, 0, 0, -128, -128, 0, 0, -128, 0, -128, -128, 0);
        _mm512_or_si512(c, _mm512_shuffle_epi8(_mm512_broadcast_i32x4(odd), n))
    }
}

/// The eight 4-bit numbers n of each lane as bytes 2n + 1, the low four in .0.
#[inline(always)]
unsafe fn odd_scales(z: __m512i) -> (__m512i, __m512i) {
    // SAFETY: register arithmetic, no memory touched
    unsafe {
        let half = |t: __m512i| {
            let t = _mm512_and_si512(_mm512_or_si512(t, _mm512_slli_epi32::<8>(t)), _mm512_set1_epi32(0x00ff_00ff));
            let t = _mm512_and_si512(_mm512_or_si512(t, _mm512_slli_epi32::<4>(t)), _mm512_set1_epi8(15));
            _mm512_or_si512(_mm512_add_epi8(t, t), _mm512_set1_epi8(1))
        };
        (half(_mm512_and_si512(z, _mm512_set1_epi32(0xffff))), half(_mm512_srli_epi32::<16>(z)))
    }
}

/// The grid entries of row r's block blk copied to their places among the 16 rows: entry m of eight weights to
/// l[16 m + r], of four to w[16 m + r]. The indices are the block's own bytes, or idx where bits from elsewhere belong
/// to them.
///
/// # Safety
/// blk is a whole block of type T, idx for IQ3_S and IQ2_S are below the table's length, and l holds 32 x 16 u64 (the
/// types with entries of eight) or w 64 x 16 u32 (those with four).
#[inline(always)]
unsafe fn grid_row<const T: u32>(blk: *const u8, idx: &[u16; 64], r: usize, l: *mut u64, w: *mut u32) {
    use crate::quant::iq3xxs_grid::IQ3XXS_GRID;
    use crate::quant::{iq2s_grid::IQ2S_GRID, iq2xs_grid::IQ2XS_GRID, iq2xxs_grid::IQ2XXS_GRID, iq3s_grid::IQ3S_GRID};
    // SAFETY: this function's contract; a byte, or 9 bits of a u16, are below 256 and 512
    unsafe {
        match T {
            16 => {
                for m in 0..32 {
                    // four entries, then four bytes of signs and scale
                    let i = *blk.add(2 + m + m / 4 * 4) as usize;
                    *l.add(16 * m + r) = *IQ2XXS_GRID.get_unchecked(i);
                }
            }
            17 => {
                for m in 0..32 {
                    let i = blk.add(2 + 2 * m).cast::<u16>().read_unaligned() as usize & 511;
                    *l.add(16 * m + r) = *IQ2XS_GRID.get_unchecked(i);
                }
            }
            22 => {
                for (m, &i) in idx[..32].iter().enumerate() {
                    *l.add(16 * m + r) = *IQ2S_GRID.get_unchecked(i as usize);
                }
            }
            18 => {
                for m in 0..64 {
                    *w.add(16 * m + r) = *IQ3XXS_GRID.get_unchecked(*blk.add(2 + m) as usize);
                }
            }
            _ => {
                for (m, &i) in idx.iter().enumerate() {
                    *w.add(16 * m + r) = *IQ3S_GRID.get_unchecked(i as usize);
                }
            }
        }
    }
}

/// grid_row as a function of its own, compiled without the AVX-512 features: most of the grid types are unpacked
/// faster this way than inside grid_block.
///
/// # Safety
/// As grid_row.
#[inline(never)]
unsafe fn grid_row_apart<const T: u32>(blk: *const u8, idx: &[u16; 64], r: usize, l: *mut u64, w: *mut u32) {
    // SAFETY: this function's contract is grid_row's
    unsafe { grid_row::<T>(blk, idx, r, l, w) }
}

/// unpack for the grid types with one sign bit a weight (IQ2_XXS 16, IQ2_XS 17, IQ3_XXS 18, IQ3_S 21, IQ2_S 22). The
/// grid entries are copied from the table straight to their place among the 16 rows, and the signs stay bits until
/// they are used, 16 rows an instruction: each group's 32 are a lane of a register.
#[inline(always)]
unsafe fn grid_block<const T: u32>(at: impl Fn(usize) -> *const u8, p: &mut Panel) {
    // SAFETY: at(r) is a whole block of type T for r < 16, and every read ends inside it (IQ2_XXS 66 bytes, IQ2_XS
    // 74, IQ3_XXS 98, IQ3_S 110, IQ2_S 82). A grid index is a byte, or 9 or 10 bits, for a table of 256, 512 or 1024.
    // The panel's weights are 64 x 16 dwords, l is as long and written whole before it is read
    unsafe {
        let offs = |o: usize| quads(|r| at(r).add(o));
        p.d = halves(&at);
        let zero = _mm512_setzero_si512();
        // the grid's levels: four weights an entry into their dword, or eight into l, whose halves are parted below
        let mut l = core::mem::MaybeUninit::<[[u64; 16]; 32]>::uninit();
        let lp = l.as_mut_ptr().cast::<u64>();
        let wp = p.w.as_mut_ptr().cast::<u32>();
        for r in 0..ROWS {
            let blk = at(r);
            let idx: [u16; 64] = match T {
                22 => {
                    // entry 4g + k: byte 2 + 4g + k, and bits 2k, 2k + 1 of byte 66 + g above it
                    let h = _mm512_cvtepu8_epi64(_mm_loadl_epi64(blk.add(66).cast()));
                    let from = _mm_set_epi64x(0x8008_8008_8008_8008u64 as i64, 0x8000_8000_8000_8000u64 as i64);
                    let h = _mm512_shuffle_epi8(h, _mm512_broadcast_i32x4(from));
                    let h = _mm512_sllv_epi16(h, _mm512_set1_epi64(0x0002_0004_0006_0008));
                    let q = _mm512_cvtepu8_epi16(_mm256_loadu_si256(blk.add(2).cast()));
                    core::mem::transmute::<[__m512i; 2], [u16; 64]>([
                        _mm512_or_si512(q, _mm512_and_si512(h, _mm512_set1_epi16(0x300))),
                        _mm512_setzero_si512(),
                    ])
                }
                21 => {
                    // entry m: byte 2 + m, and bit m of the eight bytes at 66 above it
                    let h = blk.add(66).cast::<u64>().read_unaligned();
                    let half = |o: usize, h: u32| {
                        let q = _mm512_cvtepu8_epi16(_mm256_loadu_si256(blk.add(2 + o).cast()));
                        _mm512_mask_add_epi16(q, h, q, _mm512_set1_epi16(256))
                    };
                    core::mem::transmute::<[__m512i; 2], [u16; 64]>([half(0, h as u32), half(32, (h >> 32) as u32)])
                }
                _ => [0; 64],
            };
            if matches!(T, 16 | 22) {
                grid_row::<T>(blk, &idx, r, lp, wp);
            } else {
                grid_row_apart::<T>(blk, &idx, r, lp, wp);
            }
        }
        // each group's 32 sign bits, and the scales
        let mut sg = [zero; 8];
        let mut s = [zero; 4];
        match T {
            16 | 18 => {
                // four codes and the scale's 4 bits in one word a group
                let mut a = [zero; 8];
                if T == 16 {
                    for i in 0..4 {
                        let z = offs(2 + 16 * i);
                        (a[2 * i], a[2 * i + 1]) = (z[1], z[3]);
                    }
                } else {
                    a[..4].copy_from_slice(&offs(66));
                    a[4..].copy_from_slice(&offs(82));
                }
                for g in 0..8 {
                    sg[g] = sign_bits(a[g]);
                    let e = _mm512_srli_epi32::<28>(a[g]);
                    let e = _mm512_or_si512(_mm512_add_epi32(e, e), _mm512_set1_epi32(1));
                    let e = _mm512_sll_epi32(e, _mm_cvtsi32_si128(8 * (g as i32 % 4)));
                    s[g / 4] = _mm512_or_si512(s[g / 4], e);
                }
            }
            17 => {
                for i in 0..4 {
                    // two entries a dword, each with its code in bits 9..16
                    let z = offs(2 + 16 * i);
                    let two = |z: __m512i| {
                        let a = _mm512_and_si512(_mm512_srli_epi32::<9>(z), _mm512_set1_epi32(0x7f));
                        _mm512_or_si512(a, _mm512_slli_epi32::<7>(_mm512_srli_epi32::<25>(z)))
                    };
                    for j in 0..2 {
                        let codes = _mm512_or_si512(two(z[2 * j]), _mm512_slli_epi32::<14>(two(z[2 * j + 1])));
                        sg[2 * i + j] = sign_bits(codes);
                    }
                }
                let z = offs(58);
                (s[0], s[1]) = odd_scales(z[2]);
                (s[2], s[3]) = odd_scales(z[3]);
            }
            22 => {
                sg[..4].copy_from_slice(&offs(34));
                sg[4..].copy_from_slice(&offs(50));
                let z = offs(66);
                (s[0], s[1]) = odd_scales(z[2]);
                (s[2], s[3]) = odd_scales(z[3]);
            }
            _ => {
                sg[..4].copy_from_slice(&offs(74));
                sg[4..].copy_from_slice(&offs(90));
                (s[0], s[1]) = odd_scales(offs(94)[3]);
            }
        }
        if wide_scale(T) {
            put_scales::<true, false>(&s, p);
        } else {
            put_scales::<false, false>(&s, p);
        }
        // the levels with their signs, plus 128: 128 + l, or 128 - l where the weight's bit is set
        let b128 = _mm512_set1_epi8(-128);
        let first = _mm512_broadcast_i32x4(_mm_setr_epi32(0, 0x0404_0404, 0x0808_0808, 0x0c0c_0c0c));
        let even = _mm512_setr_epi32(0, 2, 4, 6, 8, 10, 12, 14, 16, 18, 20, 22, 24, 26, 28, 30);
        let odd = _mm512_or_si512(even, _mm512_set1_epi32(1));
        let bit = [_mm512_set1_epi32(0x0804_0201), _mm512_set1_epi32(0x8040_2010u32 as i32)];
        for m in 0..32 {
            let w = if matches!(T, 18 | 21) {
                [p.w[2 * m], p.w[2 * m + 1]]
            } else {
                let a = _mm512_loadu_si512(lp.add(16 * m).cast());
                let b = _mm512_loadu_si512(lp.add(16 * m + 8).cast());
                [_mm512_permutex2var_epi32(a, even, b), _mm512_permutex2var_epi32(a, odd, b)]
            };
            // the byte with these eight weights' bits over the whole lane
            let z = _mm512_shuffle_epi8(sg[m / 4], _mm512_add_epi8(first, _mm512_set1_epi8(m as i8 % 4)));
            for j in 0..2 {
                let neg = _mm512_test_epi8_mask(z, bit[j]);
                p.w[2 * m + j] = _mm512_mask_sub_epi8(_mm512_add_epi8(w[j], b128), neg, b128, w[j]);
            }
        }
    }
}

/// The panel against one block of each of V vectors (at x, each `step` blocks after the last): the exact block sums,
/// then the float step on acc[v] (and with MINS on accm[v]). had is all ones, or 0 for a row's
/// first block, whose sums start from zero whatever acc holds.
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vnni")]
unsafe fn k_vecs<const V: usize, const WIDE: bool, const MINS: bool>(
    p: &Panel,
    x: *const BlockQ8K,
    step: usize,
    off_log2: u32,
    had: __mmask16,
    acc: *mut __m512,
    accm: *mut __m512,
) {
    // SAFETY: the caller's x holds a block at v * step for v < V, and acc (and accm with MINS) V registers; the 64
    // dwords are qs' 256 bytes, and the 8 pairs bsums' sixteen i16
    unsafe {
        let xb: [*const BlockQ8K; V] = core::array::from_fn(|v| x.add(v * step));
        let qa: [*const i32; V] = core::array::from_fn(|v| (&raw const (*xb[v]).qs).cast());
        let mut isum = [_mm512_setzero_si512(); V];
        let n = if WIDE { 8 } else { 4 };
        for g in 0..64 / n {
            let mut s = [_mm512_setzero_si512(); V];
            for j in 0..n {
                let w = p.w[n * g + j];
                for v in 0..V {
                    s[v] = _mm512_dpbusd_epi32(s[v], w, _mm512_set1_epi32(qa[v].add(n * g + j).read_unaligned()));
                }
            }
            let sc = p.sc[g];
            for v in 0..V {
                isum[v] = _mm512_add_epi32(isum[v], _mm512_mullo_epi32(s[v], sc));
            }
        }
        for v in 0..V {
            let bs = &(*xb[v]).bsums;
            let mut o = _mm512_setzero_si512();
            if WIDE {
                // the sums of each 32 activations (two of 16), in pairs
                let s32: [i16; 8] = core::array::from_fn(|k| bs[2 * k].wrapping_add(bs[2 * k + 1]));
                let s32 = core::mem::transmute::<[i16; 8], [i32; 4]>(s32);
                for (sp, s) in p.sp.iter().zip(s32) {
                    o = _mm512_dpwssd_epi32(o, *sp, _mm512_set1_epi32(s));
                }
            } else {
                for (q, sp) in p.sp.iter().enumerate() {
                    let s = bs.as_ptr().cast::<i32>().add(q).read_unaligned();
                    o = _mm512_dpwssd_epi32(o, *sp, _mm512_set1_epi32(s));
                }
            }
            let xd = _mm512_set1_ps((*xb[v]).d);
            let step = |a: *mut __m512, d: __m512, i: __m512i| {
                let was = _mm512_maskz_load_ps(had, a.cast());
                *a = _mm512_fmadd_ps(_mm512_mul_ps(d, xd), _mm512_cvtepi32_ps(i), was);
            };
            if MINS {
                step(acc.add(v), p.d, isum[v]);
                step(accm.add(v), p.dmin, o);
            } else {
                step(
                    acc.add(v),
                    p.d,
                    _mm512_sub_epi32(isum[v], _mm512_sll_epi32(o, _mm_cvtsi32_si128(off_log2 as i32))),
                );
            }
        }
    }
}

/// How many of the `left` vectors the next pass takes: 8, or for the last 9 to 15 two even halves, since a pass of one
/// or two vectors loads each weight register for little work.
fn pass(left: usize) -> usize {
    match left {
        0..=8 => left,
        9..=15 => left.div_ceil(2),
        _ => 8,
    }
}

/// The passes `pass` makes of nv vectors.
fn passes(nv: usize) -> usize {
    nv.div_ceil(8)
}

/// Asks for the rows' bytes before they are multiplied: the first 16 rows at once, then the next 16 while the present
/// ones are multiplied, an even share before each pass. They go to the second cache, since 16 long rows would push the
/// panel and the vectors out of the first. The processor's own prefetchers follow 16 rows at once badly.
struct Ahead {
    at: *const u8,
    end: *const u8,
    share: usize,
}

impl Ahead {
    /// For the rows in w, with n passes over each 16.
    fn new(w: &[u8], row_bytes: usize, n: usize) -> Ahead {
        let mut a = Ahead { at: w.as_ptr(), end: w.as_ptr_range().end, share: ROWS * row_bytes };
        a.ask();
        a.share = a.share.div_ceil(n);
        a
    }

    #[inline(always)]
    fn ask(&mut self) {
        let to = self.at.wrapping_add(self.share).min(self.end);
        while self.at < to {
            // SAFETY: a prefetch never faults and changes nothing the program reads
            unsafe { _mm_prefetch::<_MM_HINT_T1>(self.at.cast()) };
            self.at = self.at.wrapping_add(64);
        }
    }
}

/// Rows (a multiple of 16) of a type with blocks of 256 (Q3_K 11, Q4_K 12, Q5_K 13, Q6_K 14, IQ2_XXS 16, IQ2_XS 17,
/// IQ3_XXS 18, IQ3_S 21, IQ2_S 22, IQ4_XS 23, IQ1_M 29) against nv vectors: y[v * ys + r] gets the bits of
/// x86::q45k_gemm8, x86::q6k_gemm8 and x86mm::iq_gemm8.
///
/// # Safety
/// on() is true; y is valid for writes at v * ys + r for v < nv and r < rows, with no other access to those elements
/// during the call.
pub unsafe fn k_gemm16(
    ty: u32,
    w: &[u8],
    row_bytes: usize,
    rows: usize,
    x: &[BlockQ8K],
    nv: usize,
    y: *mut f32,
    ys: usize,
) {
    let (nb, bb) = (x.len() / nv.max(1), k_block_bytes(ty));
    assert!(bb > 0, "k_gemm16: type {ty}");
    assert!(nv > 0 && x.len() == nv * nb && rows.is_multiple_of(ROWS) && row_bytes >= nb * bb);
    assert!(w.len() >= rows * row_bytes);
    // SAFETY: the lengths are checked above; the CPU's features and y are the caller's promise
    unsafe {
        match ty {
            11 => k_run::<11>(w, row_bytes, rows, x, nv, y, ys),
            12 => k_run::<12>(w, row_bytes, rows, x, nv, y, ys),
            13 => k_run::<13>(w, row_bytes, rows, x, nv, y, ys),
            14 => k_run::<14>(w, row_bytes, rows, x, nv, y, ys),
            16 => k_run::<16>(w, row_bytes, rows, x, nv, y, ys),
            17 => k_run::<17>(w, row_bytes, rows, x, nv, y, ys),
            18 => k_run::<18>(w, row_bytes, rows, x, nv, y, ys),
            21 => k_run::<21>(w, row_bytes, rows, x, nv, y, ys),
            22 => k_run::<22>(w, row_bytes, rows, x, nv, y, ys),
            23 => k_run::<23>(w, row_bytes, rows, x, nv, y, ys),
            _ => k_run::<29>(w, row_bytes, rows, x, nv, y, ys),
        }
    }
}

#[target_feature(enable = "avx2,fma,f16c,avx512f,avx512bw,avx512vl,avx512vnni")]
unsafe fn k_run<const T: u32>(
    w: &[u8],
    row_bytes: usize,
    rows: usize,
    x: &[BlockQ8K],
    nv: usize,
    y: *mut f32,
    ys: usize,
) {
    let (nb, bb) = (x.len() / nv, k_block_bytes(T));
    let mins = matches!(T, 12 | 13);
    let fin = if matches!(T, 16 | 17 | 18 | 22 | 29) { crate::iqg_final(T) } else { 1.0 };
    // SAFETY: k_gemm16's lengths: rows r0..r0 + 16 are inside w, each of nb blocks of bb bytes; a pass takes at most
    // the vectors left, and all holds 2 * nv registers; the panel's zero bytes are valid registers; y is writable at
    // v * ys + r (k_gemm16's contract)
    unsafe {
        // acc[v] and then accm[v]: on the stack for up to 64 vectors, else on the heap
        let mut stack = core::mem::MaybeUninit::<[__m512; 128]>::uninit();
        let mut heap = Vec::new();
        let all: &mut [__m512] = if nv <= 64 {
            crate::zeroed_prefix(&mut stack, 2 * nv)
        } else {
            heap.resize(2 * nv, _mm512_setzero_ps());
            &mut heap
        };
        let mut p = core::mem::zeroed::<Panel>();
        let fv = _mm512_set1_ps(fin);
        let mut ahead = Ahead::new(w, row_bytes, (nb * passes(nv)).max(1));
        for r0 in (0..rows).step_by(ROWS) {
            let (acc, accm) = all.split_at_mut(nv);
            for b in 0..nb {
                let had = if b == 0 { 0 } else { !0 };
                unpack::<T>(|r| w.as_ptr().add((r0 + r) * row_bytes + b * bb), &mut p);
                let mut v = 0;
                while v < nv {
                    ahead.ask();
                    let n = pass(nv - v);
                    let (xv, a, m) = (x.as_ptr().add(v * nb + b), acc.as_mut_ptr().add(v), accm.as_mut_ptr().add(v));
                    macro_rules! go {
                        ($n:literal) => {
                            if mins {
                                k_vecs::<$n, true, true>(&p, xv, nb, 0, had, a, m)
                            } else if wide_scale(T) {
                                k_vecs::<$n, true, false>(&p, xv, nb, offset_log2(T), had, a, m)
                            } else {
                                k_vecs::<$n, false, false>(&p, xv, nb, offset_log2(T), had, a, m)
                            }
                        };
                    }
                    match n {
                        1 => go!(1),
                        2 => go!(2),
                        3 => go!(3),
                        4 => go!(4),
                        5 => go!(5),
                        6 => go!(6),
                        7 => go!(7),
                        _ => go!(8),
                    }
                    v += n;
                }
            }
            for v in 0..nv {
                let r = if mins { _mm512_sub_ps(acc[v], accm[v]) } else { _mm512_mul_ps(acc[v], fv) };
                _mm512_storeu_ps(y.add(v * ys + r0), r);
            }
        }
    }
}

/// One block of 32 weights of 16 rows: w[i] lane r = weights 4i..4i + 3 of row r (unsigned bytes), its scales, and its
/// mins (Q4_1, Q5_1).
struct PosBlock {
    w: [__m512i; 8],
    d: __m512,
    m: __m512,
}

/// A block's bytes for the types pos_gemm16 takes, 0 for the others.
pub const fn pos_block_bytes(ty: u32) -> usize {
    match ty {
        2 | 20 => 18,
        3 => 20,
        6 => 22,
        7 => 24,
        8 => 34,
        39 => crate::MXFP4_BLOCK,
        _ => 0,
    }
}

/// Rows (a multiple of 16) of a type with blocks of 32 (Q4_0 2, Q4_1 3, Q5_0 6, Q5_1 7, Q8_0 8, IQ4_NL 20, MXFP4 39)
/// against nv vectors: y[v * ys + r] gets x86_gemm's bits.
///
/// # Safety
/// As [`k_gemm16`].
pub unsafe fn pos_gemm16(
    ty: u32,
    w: &[u8],
    row_bytes: usize,
    rows: usize,
    x: &[Groups32],
    nv: usize,
    y: *mut f32,
    ys: usize,
) {
    let (nb, bb) = (x.len() / nv.max(1), pos_block_bytes(ty));
    assert!(bb > 0, "pos_gemm16: type {ty}");
    assert!(nv > 0 && x.len() == nv * nb && rows.is_multiple_of(ROWS) && row_bytes >= nb * 8 * bb);
    assert!(w.len() >= rows * row_bytes);
    // SAFETY: the lengths are checked above; the CPU's features and y are the caller's promise
    unsafe {
        match ty {
            2 => pos_run::<2>(w, row_bytes, rows, x, nv, y, ys),
            3 => pos_run::<3>(w, row_bytes, rows, x, nv, y, ys),
            6 => pos_run::<6>(w, row_bytes, rows, x, nv, y, ys),
            7 => pos_run::<7>(w, row_bytes, rows, x, nv, y, ys),
            8 => pos_run::<8>(w, row_bytes, rows, x, nv, y, ys),
            20 => pos_run::<20>(w, row_bytes, rows, x, nv, y, ys),
            _ => pos_run::<39>(w, row_bytes, rows, x, nv, y, ys),
        }
    }
}

#[target_feature(enable = "avx2,fma,f16c,avx512f,avx512bw,avx512vl,avx512vnni")]
unsafe fn pos_run<const T: u32>(
    w: &[u8],
    row_bytes: usize,
    rows: usize,
    x: &[Groups32],
    nv: usize,
    y: *mut f32,
    ys: usize,
) {
    let (nb, bb) = (x.len() / nv, pos_block_bytes(T));
    let mins = matches!(T, 3 | 7);
    // the offset on the unsigned weights (none for the types with a min)
    let off = match T {
        2 => 8,
        8 | 20 => 128,
        6 => 16,
        39 => 12,
        _ => 0,
    };
    // SAFETY: pos_gemm16's lengths: rows r0..r0 + 16 are inside w, each of nb * 8 blocks of bb bytes; a pass takes at
    // most the vectors left, acc holds 8 registers for each vector and ms 8 for each block, and the panel's zero bytes
    // are valid registers; y is writable at v * ys + r (pos_gemm16's contract)
    unsafe {
        let mut stack = core::mem::MaybeUninit::<[__m512; 512 + 128]>::uninit();
        let mut heap = Vec::new();
        // each vector's sums, one for each of the 8 block positions, and each block's mins
        let n = 8 * nv + if mins { 8 * nb } else { 0 };
        let all: &mut [__m512] = if n <= 512 + 128 {
            crate::zeroed_prefix(&mut stack, n)
        } else {
            heap.resize(n, _mm512_setzero_ps());
            &mut heap
        };
        let (acc, ms) = all.split_at_mut(8 * nv);
        let mut p = core::mem::zeroed::<[PosBlock; 8]>();
        let mut ahead = Ahead::new(w, row_bytes, (nb * passes(nv)).max(1));
        for r0 in (0..rows).step_by(ROWS) {
            for b in 0..nb {
                let had = if b == 0 { 0 } else { !0 };
                for (k, pb) in p.iter_mut().enumerate() {
                    pos_unpack::<T>(|r| w.as_ptr().add((r0 + r) * row_bytes + (8 * b + k) * bb), pb);
                    if mins {
                        ms[8 * b + k] = pb.m;
                    }
                }
                let mut v = 0;
                while v < nv {
                    ahead.ask();
                    let n = pass(nv - v);
                    let (xv, a) = (x.as_ptr().add(v * nb + b), acc.as_mut_ptr().add(8 * v));
                    macro_rules! go {
                        ($n:literal) => {
                            pos_vecs::<$n>(&p, xv, nb, off, had, a)
                        };
                    }
                    match n {
                        1 => go!(1),
                        2 => go!(2),
                        3 => go!(3),
                        4 => go!(4),
                        5 => go!(5),
                        6 => go!(6),
                        7 => go!(7),
                        _ => go!(8),
                    }
                    v += n;
                }
            }
            // a pass of n vectors keeps its sums in the order it uses them: position by position, n at a time
            let mut v = 0;
            while v < nv {
                let n = pass(nv - v);
                let a = &acc[8 * v..8 * (v + n)];
                for i in 0..n {
                    let mut r = fold(core::array::from_fn(|k| a[k * n + i]));
                    if mins {
                        r = _mm512_add_ps(r, fold(min_chains(ms, &x[(v + i) * nb..(v + i + 1) * nb])));
                    }
                    _mm512_storeu_ps(y.add((v + i) * ys + r0), r);
                }
                v += n;
            }
        }
    }
}

/// The sums of the eight block positions put together as the reference does: ((0 + 4) + (2 + 6)) + ((1 + 5) + (3 + 7)).
#[inline(always)]
unsafe fn fold(p: [__m512; 8]) -> __m512 {
    // SAFETY: register arithmetic, no memory touched
    unsafe {
        _mm512_add_ps(
            _mm512_add_ps(_mm512_add_ps(p[0], p[4]), _mm512_add_ps(p[2], p[6])),
            _mm512_add_ps(_mm512_add_ps(p[1], p[5]), _mm512_add_ps(p[3], p[7])),
        )
    }
}

/// The mins' chains of the 16 rows for one vector x: for each block position m_w x d_x times the activations' sum,
/// blocks in order. m[8 b + k] has the 16 mins of block b's position k.
#[inline(always)]
unsafe fn min_chains(m: &[__m512], x: &[Groups32]) -> [__m512; 8] {
    // SAFETY: register arithmetic, and eight numbers read from each block's d and sums
    unsafe {
        let mut e = [_mm512_setzero_ps(); 8];
        for (m, xb) in m.chunks_exact(8).zip(x) {
            let sums = _mm256_cvtepi32_ps(_mm256_cvtepi16_epi32(_mm_loadu_si128(xb.sums.as_ptr().cast())));
            let sums: [f32; 8] = core::mem::transmute(sums);
            for k in 0..8 {
                let d = _mm512_mul_ps(m[k], _mm512_set1_ps(xb.d[k]));
                e[k] = _mm512_fmadd_ps(d, _mm512_set1_ps(sums[k]), e[k]);
            }
        }
        e
    }
}

/// The block at at(r) of each of 16 rows, for type T.
#[inline(always)]
unsafe fn pos_unpack<const T: u32>(at: impl Fn(usize) -> *const u8, pb: &mut PosBlock) {
    // SAFETY: at(r) is a whole block of type T for r < 16, and every read ends inside it; the level tables are 16
    // bytes
    unsafe {
        if T == 39 {
            let e: [f32; 16] = core::array::from_fn(|r| crate::e8m0_half(*at(r)));
            pb.d = _mm512_loadu_ps(e.as_ptr());
        } else if matches!(T, 3 | 7) {
            let h: [i32; 16] = core::array::from_fn(|r| at(r).cast::<i32>().read_unaligned());
            let h = _mm512_loadu_si512(h.as_ptr().cast());
            pb.d = half_of::<false>(h);
            pb.m = half_of::<true>(h);
        } else {
            pb.d = halves(&at);
        }
        if T == 8 {
            let flip = _mm512_set1_epi8(-128);
            for h in 0..2 {
                let z = quads(|r| at(r).add(2 + 16 * h));
                for q in 0..4 {
                    pb.w[4 * h + q] = _mm512_xor_si512(z[q], flip);
                }
            }
            return;
        }
        let z = quads(|r| at(r).add(pos_block_bytes(T) - 16));
        // IQ4_NL's levels plus 128, or MXFP4's doubled ones plus 12, by nibble
        let lv: *const i8 = if T == 39 { crate::MXFP4_LEVELS.as_ptr() } else { crate::IQ4_LEVELS.as_ptr() };
        let lv = _mm512_broadcast_i32x4(_mm_loadu_si128(lv.cast()));
        let lv = _mm512_add_epi8(lv, _mm512_set1_epi8(if T == 39 { 12 } else { -128 }));
        for q in 0..4 {
            let (lo, hi) = nibbles(z[q]);
            (pb.w[q], pb.w[4 + q]) = match T {
                20 | 39 => (_mm512_shuffle_epi8(lv, lo), _mm512_shuffle_epi8(lv, hi)),
                _ => (lo, hi),
            };
        }
        if matches!(T, 6 | 7) {
            // the fifth bits: weight j's is bit j of the u32 before the nibbles
            let f: [i32; 16] =
                core::array::from_fn(|r| at(r).add(pos_block_bytes(T) - 20).cast::<i32>().read_unaligned());
            let f = _mm512_loadu_si512(f.as_ptr().cast());
            let b16 = _mm512_set1_epi8(16);
            for (i, w) in pb.w.iter_mut().enumerate() {
                // weights 4i..4i + 3: byte i / 2 of the lane over all four of its bytes, and each keeps its own bit
                let first = _mm512_set4_epi32(0x0c0c_0c0c, 0x0808_0808, 0x0404_0404, 0);
                let from = _mm512_add_epi32(first, _mm512_set1_epi8(i as i8 / 2));
                let bit = _mm512_set1_epi32((0x0804_0201u32 << (4 * (i % 2))) as i32);
                let m = _mm512_test_epi8_mask(_mm512_shuffle_epi8(f, from), bit);
                *w = _mm512_mask_add_epi8(*w, m, *w, b16);
            }
        }
    }
}

/// A block of 256 of the 16 rows against one of each of V vectors (at x, each `step` blocks after the last): x86_gemm's
/// micro, with up to eight vectors a pass and 16 rows a register. acc[k * V + v] is vector v's sum for position k; had
/// is all ones, or 0 for a row's first block, whose sums start from zero whatever acc holds.
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vnni")]
unsafe fn pos_vecs<const V: usize>(
    p: &[PosBlock; 8],
    x: *const Groups32,
    step: usize,
    off: i32,
    had: __mmask16,
    acc: *mut __m512,
) {
    // SAFETY: the caller's x holds a block at v * step for v < V, and acc 8 registers a vector; the 8
    // dwords from byte 32 k are inside qs' 256
    unsafe {
        let xb: [*const Groups32; V] = core::array::from_fn(|v| x.add(v * step));
        for (k, pb) in p.iter().enumerate() {
            let q: [*const i32; V] = core::array::from_fn(|v| (&raw const (*xb[v]).qs).cast::<i32>().add(8 * k));
            let mut s = [_mm512_setzero_si512(); V];
            for (j, &w) in pb.w.iter().enumerate() {
                for v in 0..V {
                    s[v] = _mm512_dpbusd_epi32(s[v], w, _mm512_set1_epi32(q[v].add(j).read_unaligned()));
                }
            }
            for v in 0..V {
                let i = if off == 0 {
                    s[v]
                } else {
                    _mm512_sub_epi32(s[v], _mm512_set1_epi32((*xb[v]).sums[k] as i32 * off))
                };
                let d = _mm512_mul_ps(pb.d, _mm512_set1_ps((*xb[v]).d[k]));
                let a = acc.add(k * V + v);
                *a = _mm512_fmadd_ps(d, _mm512_cvtepi32_ps(i), _mm512_maskz_load_ps(had, a.cast()));
            }
        }
    }
}
