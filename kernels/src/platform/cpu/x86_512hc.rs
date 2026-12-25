//! x86_512hc.rs - Qwen4's float products on 512-bit registers, for the CPUs x86_512::on names (AVX512-VNNI without
//! AVX-VNNI, such as AMD's Zen 4): the products summed in f64 (the router, the n-gram projections, the
//! DeltaNet's betas and alphas), and the hyper-connection mixers' products and their inputs' planes.
//!
//! Every number goes through the same float operations in the same order as in the kernels these stand in for; only
//! more rows (or tokens) go side by side, each in its own lanes, so the bits are theirs (parity tests).

use crate::mix::{BlockX, IQ4_NL, KVALUES_IQ4NL, Q8_0, block_bytes};
use core::arch::x86_64::*;

/// Rows a pass of dbl_rows, one in each f64 lane of two registers.
pub const ROWS: usize = 16;

/// Tokens a pass of dbl_tokens, the same way.
pub const TOKENS: usize = 16;

/// The bytes of one weight of the types dbl_rows and dbl_tokens take (ggml's numbers): F32 0, F16 1, BF16 30.
pub const fn weight_bytes(ty: u32) -> usize {
    match ty {
        0 => 4,
        1 | 30 => 2,
        _ => 0,
    }
}

/// How far ahead in its own row a row's bytes are asked for: the processor follows 16 rows at once badly.
const AHEAD: usize = 512;

/// Columns 0..8 of 16 rows (row r at p + r * rb), widened to f32 (exact): out[c] lane r is row r's.
#[inline]
#[target_feature(enable = "avx2,fma,f16c,avx512f,avx512bw,avx512vl")]
unsafe fn columns<const T: u32>(p: *const u8, rb: usize) -> [__m512; 8] {
    // SAFETY: the caller's rows hold 8 weights each at p + r * rb, r < 16; the rest is register arithmetic
    unsafe {
        if T == 0 {
            // four rows by four columns in each 128-bit lane: columns 0-3 and 4-7 of row r, then those of row r + 4
            let l = |r: usize| {
                let a = _mm256_loadu_ps(p.add(r * rb).cast());
                let b = _mm256_loadu_ps(p.add((r + 4) * rb).cast());
                _mm512_castpd_ps(_mm512_insertf64x4::<1>(
                    _mm512_castps_pd(_mm512_castps256_ps512(a)),
                    _mm256_castps_pd(b),
                ))
            };
            let four = |r: usize| {
                let (a, b, c, d) = (l(r), l(r + 1), l(r + 2), l(r + 3));
                let (t0, t1) = (_mm512_unpacklo_ps(a, b), _mm512_unpackhi_ps(a, b));
                let (t2, t3) = (_mm512_unpacklo_ps(c, d), _mm512_unpackhi_ps(c, d));
                let (t0, t1, t2, t3) =
                    (_mm512_castps_pd(t0), _mm512_castps_pd(t1), _mm512_castps_pd(t2), _mm512_castps_pd(t3));
                [
                    _mm512_castpd_ps(_mm512_unpacklo_pd(t0, t2)),
                    _mm512_castpd_ps(_mm512_unpackhi_pd(t0, t2)),
                    _mm512_castpd_ps(_mm512_unpacklo_pd(t1, t3)),
                    _mm512_castpd_ps(_mm512_unpackhi_pd(t1, t3)),
                ]
            };
            let (a, b) = (four(0), four(8));
            core::array::from_fn(|c| {
                if c < 4 {
                    _mm512_shuffle_f32x4::<0b10_00_10_00>(a[c], b[c])
                } else {
                    _mm512_shuffle_f32x4::<0b11_01_11_01>(a[c - 4], b[c - 4])
                }
            })
        } else {
            // row r's eight in the low half and row r + 8's in the high one
            let l = |r: usize| {
                let a = _mm_loadu_si128(p.add(r * rb).cast());
                _mm256_inserti128_si256::<1>(_mm256_castsi128_si256(a), _mm_loadu_si128(p.add((r + 8) * rb).cast()))
            };
            let four = |r: usize| {
                let (a, b, c, d) = (l(r), l(r + 1), l(r + 2), l(r + 3));
                let (t0, t1) = (_mm256_unpacklo_epi16(a, b), _mm256_unpackhi_epi16(a, b));
                let (t2, t3) = (_mm256_unpacklo_epi16(c, d), _mm256_unpackhi_epi16(c, d));
                [
                    _mm256_unpacklo_epi32(t0, t2),
                    _mm256_unpackhi_epi32(t0, t2),
                    _mm256_unpacklo_epi32(t1, t3),
                    _mm256_unpackhi_epi32(t1, t3),
                ]
            };
            let (a, b) = (four(0), four(4));
            core::array::from_fn(|c| {
                let h = if c % 2 == 0 {
                    _mm256_unpacklo_epi64(a[c / 2], b[c / 2])
                } else {
                    _mm256_unpackhi_epi64(a[c / 2], b[c / 2])
                };
                if T == 1 {
                    _mm512_cvtph_ps(h)
                } else {
                    _mm512_castsi512_ps(_mm512_slli_epi32::<16>(_mm512_cvtepu16_epi32(h)))
                }
            })
        }
    }
}

/// The f32 products p added to the sums of their lanes, in f64.
#[inline(always)]
unsafe fn add_dbl(s: &mut [__m512d; 2], p: __m512) {
    // SAFETY: register arithmetic, no memory touched
    unsafe {
        let hi = _mm256_castpd_ps(_mm512_extractf64x4_pd::<1>(_mm512_castps_pd(p)));
        s[0] = _mm512_add_pd(s[0], _mm512_cvtps_pd(_mm512_castps512_ps256(p)));
        s[1] = _mm512_add_pd(s[1], _mm512_cvtps_pd(hi));
    }
}

/// The weight at p, widened to f32.
#[inline(always)]
unsafe fn weight<const T: u32>(p: *const u8) -> f32 {
    // SAFETY: the caller's p holds one weight of type T
    unsafe {
        match T {
            0 => p.cast::<f32>().read_unaligned(),
            1 => crate::f16_to_f32(p.cast::<u16>().read_unaligned()),
            _ => f32::from_bits((p.cast::<u16>().read_unaligned() as u32) << 16),
        }
    }
}

/// Rows of a float matrix (type ty: F32 0, F16 1 or BF16 30; row r from byte r * row_bytes of w, x.len() columns)
/// against one vector: y[r] = the products weight x input, each rounded to f32, summed in f64 in column order, as f32.
/// y.len() must be a multiple of 16.
///
/// # Safety
/// x86_512::on() is true.
pub unsafe fn dbl_rows(ty: u32, w: &[u8], row_bytes: usize, x: &[f32], y: &mut [f32]) {
    let wb = weight_bytes(ty);
    assert!(wb > 0, "dbl_rows: type {ty}");
    assert!(y.len().is_multiple_of(ROWS) && row_bytes >= x.len() * wb && w.len() >= y.len() * row_bytes);
    // SAFETY: the lengths are checked above, the features are the caller's promise
    unsafe {
        match ty {
            0 => dbl_rows_t::<0>(w.as_ptr(), row_bytes, x, y),
            1 => dbl_rows_t::<1>(w.as_ptr(), row_bytes, x, y),
            _ => dbl_rows_t::<30>(w.as_ptr(), row_bytes, x, y),
        }
    }
}

#[target_feature(enable = "avx2,fma,f16c,avx512f,avx512bw,avx512vl")]
unsafe fn dbl_rows_t<const T: u32>(w: *const u8, rb: usize, x: &[f32], y: &mut [f32]) {
    let (cols, wb) = (x.len(), weight_bytes(T));
    let main = cols / 8 * 8;
    for (g, out) in y.chunks_exact_mut(ROWS).enumerate() {
        // SAFETY: w holds y.len() rows of cols weights (dbl_rows), and every read is of 8 whole weights below main or
        // of one below cols; a prefetch never faults
        unsafe {
            let w = w.add(g * ROWS * rb);
            for r in 0..ROWS {
                for o in (0..AHEAD.min(cols * wb)).step_by(64) {
                    _mm_prefetch::<_MM_HINT_T0>(w.wrapping_add(r * rb + o).cast());
                }
            }
            let mut s = [_mm512_setzero_pd(); 2];
            for c in (0..main).step_by(8) {
                let p = w.add(c * wb);
                if (c * wb).is_multiple_of(64) {
                    for r in 0..ROWS {
                        _mm_prefetch::<_MM_HINT_T0>(p.wrapping_add(r * rb + AHEAD).cast());
                    }
                }
                for (i, &wv) in columns::<T>(p, rb).iter().enumerate() {
                    add_dbl(&mut s, _mm512_mul_ps(wv, _mm512_set1_ps(*x.get_unchecked(c + i))));
                }
            }
            if main == cols {
                _mm256_storeu_ps(out.as_mut_ptr(), _mm512_cvtpd_ps(s[0]));
                _mm256_storeu_ps(out.as_mut_ptr().add(8), _mm512_cvtpd_ps(s[1]));
                continue;
            }
            let sums: [f64; ROWS] = core::mem::transmute::<[__m512d; 2], [f64; ROWS]>(s);
            for (r, (o, mut t)) in out.iter_mut().zip(sums).enumerate() {
                for (c, &xv) in x.iter().enumerate().skip(main) {
                    t += (weight::<T>(w.add(r * rb + c * wb)) * xv) as f64;
                }
                *o = t as f32;
            }
        }
    }
}

/// dbl_rows for four rows of a BF16 matrix x.len() wide (a mixer's inject): one f64 lane each.
///
/// # Safety
/// x86_512::on() is true.
#[target_feature(enable = "avx2")]
pub unsafe fn bf16_rows4(w: &[u16], x: &[f32], y: &mut [f32; 4]) {
    let cols = x.len();
    assert!(w.len() >= 4 * cols);
    let main = cols / 8 * 8;
    // SAFETY: w holds four rows of cols weights, and every read is of 8 whole weights below main or of one below cols
    unsafe {
        let mut s = _mm256_setzero_pd();
        for c in (0..main).step_by(8) {
            let l = |r: usize| _mm_loadu_si128(w.as_ptr().add(r * cols + c).cast());
            let (a, b, e, f) = (l(0), l(1), l(2), l(3));
            // a column's four weights in each half of a register
            let (t0, t1) = (_mm_unpacklo_epi16(a, b), _mm_unpackhi_epi16(a, b));
            let (t2, t3) = (_mm_unpacklo_epi16(e, f), _mm_unpackhi_epi16(e, f));
            let two = [
                _mm_unpacklo_epi32(t0, t2),
                _mm_unpackhi_epi32(t0, t2),
                _mm_unpacklo_epi32(t1, t3),
                _mm_unpackhi_epi32(t1, t3),
            ];
            for (i, &h) in two.iter().enumerate() {
                for (j, h) in [h, _mm_unpackhi_epi64(h, h)].into_iter().enumerate() {
                    let wv = _mm_castsi128_ps(_mm_unpacklo_epi16(_mm_setzero_si128(), h));
                    let p = _mm_mul_ps(wv, _mm_set1_ps(*x.get_unchecked(c + 2 * i + j)));
                    s = _mm256_add_pd(s, _mm256_cvtps_pd(p));
                }
            }
        }
        let mut sums = [0.0f64; 4];
        _mm256_storeu_pd(sums.as_mut_ptr(), s);
        for (r, (o, mut t)) in y.iter_mut().zip(sums).enumerate() {
            for (c, &xv) in x.iter().enumerate().skip(main) {
                t += (f32::from_bits((w[r * cols + c] as u32) << 16) * xv) as f64;
            }
            *o = t as f32;
        }
    }
}

/// n (at most 16) vectors of cols numbers, one after the other in x, laid out for dbl_tokens: o[16 c + t] is vector t's
/// number c, and 0 for t >= n.
pub fn interleave(x: &[f32], cols: usize, n: usize, o: &mut [f32]) {
    assert!(n <= TOKENS && x.len() >= n * cols && o.len() >= cols * TOKENS);
    for (c, o) in o.chunks_exact_mut(TOKENS).take(cols).enumerate() {
        for (t, v) in o.iter_mut().enumerate() {
            *v = if t < n { x[t * cols + c] } else { 0.0 };
        }
    }
}

/// Up to 4 rows (y.len()) of a float matrix, as dbl_rows, against 16 vectors laid out by `interleave`: y[r][t] is
/// dbl_rows' number for row r and vector t.
///
/// # Safety
/// x86_512::on() is true.
pub unsafe fn dbl_tokens(ty: u32, w: &[u8], row_bytes: usize, cols: usize, xi: &[f32], y: &mut [[f32; TOKENS]]) {
    let wb = weight_bytes(ty);
    assert!(wb > 0, "dbl_tokens: type {ty}");
    assert!(row_bytes >= cols * wb && w.len() >= y.len() * row_bytes && xi.len() >= cols * TOKENS);
    assert!(y.len() <= 4);
    // SAFETY: the lengths are checked above, the features are the caller's promise
    unsafe {
        macro_rules! go {
            ($t:literal) => {
                match y.len() {
                    0 => {}
                    1 => dbl_tokens_t::<$t, 1>(w.as_ptr(), row_bytes, cols, xi, y),
                    2 => dbl_tokens_t::<$t, 2>(w.as_ptr(), row_bytes, cols, xi, y),
                    3 => dbl_tokens_t::<$t, 3>(w.as_ptr(), row_bytes, cols, xi, y),
                    _ => dbl_tokens_t::<$t, 4>(w.as_ptr(), row_bytes, cols, xi, y),
                }
            };
        }
        match ty {
            0 => go!(0),
            1 => go!(1),
            _ => go!(30),
        }
    }
}

#[target_feature(enable = "avx2,fma,f16c,avx512f,avx512bw,avx512vl")]
unsafe fn dbl_tokens_t<const T: u32, const R: usize>(
    w: *const u8,
    rb: usize,
    cols: usize,
    xi: &[f32],
    y: &mut [[f32; TOKENS]],
) {
    const PIECE: usize = 64;
    let wb = weight_bytes(T);
    // SAFETY: dbl_tokens checked that w holds R rows of cols weights and xi cols x 16 numbers; the buffer takes
    // PIECE of each row
    unsafe {
        let mut s = [[_mm512_setzero_pd(); 2]; R];
        let mut wf = [[0.0f32; PIECE]; R];
        for c0 in (0..cols).step_by(PIECE) {
            let n = PIECE.min(cols - c0);
            for (r, wf) in wf.iter_mut().enumerate() {
                let p = w.add(r * rb + c0 * wb);
                if n == PIECE {
                    for i in (0..PIECE).step_by(16) {
                        let q = p.add(i * wb);
                        let v = match T {
                            0 => _mm512_loadu_ps(q.cast()),
                            1 => _mm512_cvtph_ps(_mm256_loadu_si256(q.cast())),
                            _ => _mm512_castsi512_ps(_mm512_slli_epi32::<16>(_mm512_cvtepu16_epi32(
                                _mm256_loadu_si256(q.cast()),
                            ))),
                        };
                        _mm512_storeu_ps(wf.as_mut_ptr().add(i), v);
                    }
                } else {
                    for (i, v) in wf.iter_mut().enumerate().take(n) {
                        *v = weight::<T>(p.add(i * wb));
                    }
                }
            }
            for i in 0..n {
                let xv = _mm512_loadu_ps(xi.as_ptr().add((c0 + i) * TOKENS));
                for r in 0..R {
                    add_dbl(&mut s[r], _mm512_mul_ps(xv, _mm512_set1_ps(*wf[r].get_unchecked(i))));
                }
            }
        }
        for (s, y) in s.iter().zip(y) {
            _mm256_storeu_ps(y.as_mut_ptr(), _mm512_cvtpd_ps(s[0]));
            _mm256_storeu_ps(y.as_mut_ptr().add(8), _mm512_cvtpd_ps(s[1]));
        }
    }
}

/// The most rows a pass of bf16_x8 takes.
pub const BF16_ROWS: usize = 12;

/// Up to 12 rows (y.len()) of a BF16 matrix, cols wide, against eight vectors laid out side by side in f64 (xd[8 c + t]
/// is vector t's number c): y[r][t] is the sum in column order by fused f64 multiply-adds.
///
/// # Safety
/// x86_512::on() is true.
pub unsafe fn bf16_x8(w: &[u16], cols: usize, xd: &[f64], y: &mut [[f32; 8]]) {
    assert!(w.len() >= y.len() * cols && xd.len() >= cols * 8);
    macro_rules! go {
        ($($r:literal)*) => {
            match y.len() {
                0 => {}
                // SAFETY: the lengths are checked above, the features are the caller's promise
                $($r => unsafe { bf16_x8_t::<$r>(w.as_ptr(), cols, xd, y) },)*
                n => panic!("bf16_x8: {n} rows"),
            }
        };
    }
    go!(1 2 3 4 5 6 7 8 9 10 11 12)
}

#[target_feature(enable = "avx2,fma,avx512f,avx512bw,avx512vl")]
unsafe fn bf16_x8_t<const R: usize>(w: *const u16, cols: usize, xd: &[f64], y: &mut [[f32; 8]]) {
    const PIECE: usize = 64;
    // SAFETY: bf16_x8 checked that w holds R rows of cols weights and xd cols x 8 numbers; the buffer takes PIECE of
    // each row
    unsafe {
        let mut s = [_mm512_setzero_pd(); R];
        let mut wd = [[0.0f64; PIECE]; R];
        for c0 in (0..cols).step_by(PIECE) {
            let n = PIECE.min(cols - c0);
            for (r, wd) in wd.iter_mut().enumerate() {
                let p = w.add(r * cols + c0);
                let main = n / 8 * 8;
                for i in (0..main).step_by(8) {
                    let h = _mm256_slli_epi32::<16>(_mm256_cvtepu16_epi32(_mm_loadu_si128(p.add(i).cast())));
                    _mm512_storeu_pd(wd.as_mut_ptr().add(i), _mm512_cvtps_pd(_mm256_castsi256_ps(h)));
                }
                for (i, v) in wd.iter_mut().enumerate().take(n).skip(main) {
                    *v = weight::<30>(p.add(i).cast()) as f64;
                }
            }
            for i in 0..n {
                let xv = _mm512_loadu_pd(xd.as_ptr().add((c0 + i) * 8));
                for r in 0..R {
                    s[r] = _mm512_fmadd_pd(xv, _mm512_set1_pd(*wd[r].get_unchecked(i)), s[r]);
                }
            }
        }
        for (s, y) in s.iter().zip(y) {
            _mm256_storeu_ps(y.as_mut_ptr(), _mm512_cvtpd_ps(*s));
        }
    }
}

/// mix::quantize's planes, eight numbers a register: the same f64 steps on each number.
///
/// # Safety
/// x86_512::on() is true.
#[target_feature(enable = "avx2,fma,avx512f,avx512bw,avx512vl")]
pub unsafe fn planes(x: &[f32], out: &mut [BlockX]) {
    assert!(x.len().is_multiple_of(32) && out.len() >= x.len() / 32);
    // SAFETY: each chunk holds the 32 numbers read, and each plane the 32 bytes written, eight at a time
    unsafe {
        const EVEN: i32 = _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC;
        let k256 = _mm512_set1_pd(256.0);
        let one = _mm512_set1_pd(1.0);
        let top = _mm512_set1_pd(127.0);
        for (xb, o) in x.chunks_exact(32).zip(out.iter_mut()) {
            let a = |i: usize| _mm512_abs_ps(_mm512_loadu_ps(xb.as_ptr().add(i)));
            // a NaN is passed over, as f32::max does: VMAXPS gives its second operand then
            let m = _mm512_max_ps(a(16), _mm512_max_ps(a(0), _mm512_setzero_ps()));
            let amax = _mm512_reduce_max_ps(m);
            if !(amax > 0.0) || !amax.is_finite() {
                *o = BlockX { c: if amax.is_finite() { 0.0 } else { f32::NAN }, ..Default::default() };
                continue;
            }
            let inv = _mm512_set1_pd(127.0 / amax as f64);
            for i in (0..32).step_by(8) {
                let v = _mm512_mul_pd(_mm512_cvtps_pd(_mm256_loadu_ps(xb.as_ptr().add(i))), inv);
                let mut q1 = _mm512_roundscale_pd::<EVEN>(v);
                let t = _mm512_mul_pd(_mm512_sub_pd(v, q1), k256);
                let mut q2 = _mm512_roundscale_pd::<EVEN>(t);
                let mut q3 = _mm512_roundscale_pd::<EVEN>(_mm512_mul_pd(_mm512_sub_pd(t, q2), k256));
                // a plane at +128 is carried into the one above
                let c = _mm512_cmp_pd_mask::<_CMP_GT_OQ>(q3, top);
                q3 = _mm512_mask_sub_pd(q3, c, q3, k256);
                q2 = _mm512_mask_add_pd(q2, c, q2, one);
                let c = _mm512_cmp_pd_mask::<_CMP_GT_OQ>(q2, top) & _mm512_cmp_pd_mask::<_CMP_LT_OQ>(q1, top);
                q2 = _mm512_mask_sub_pd(q2, c, q2, k256);
                q1 = _mm512_mask_add_pd(q1, c, q1, one);
                // the scalar form's clamps change nothing here (|v| <= 127, and a remainder is at most half a step),
                // and a NaN becomes 0 in both
                let put = |q: __m512d, p: &mut [i8; 32]| {
                    let b = _mm256_cvtepi32_epi8(_mm512_cvtpd_epi32(q));
                    _mm_storel_epi64(p.as_mut_ptr().add(i).cast(), b);
                };
                put(q1, &mut o.q1);
                put(q2, &mut o.q2);
                put(q3, &mut o.q3);
            }
            o.c = (amax as f64 / 127.0 / 65536.0) as f32;
        }
    }
}

/// i32 values per input block in `mix_offsets`' layout.
pub const OFFSETS: usize = 8;

/// What the 128 added to the weights adds to each input block's lane sums, negated: -128 x mix::x86::lane_sums. o holds
/// x.len() * OFFSETS values.
///
/// # Safety
/// x86_512::on() is true.
#[target_feature(enable = "avx2,avx512f,avx512bw,avx512vl,avx512vnni")]
pub unsafe fn mix_offsets(x: &[BlockX], o: &mut [i32]) {
    assert!(o.len() >= x.len() * OFFSETS);
    // SAFETY: a plane is 32 bytes, and each block's 8 values are written as two registers of 4
    unsafe {
        let ones = _mm256_set1_epi8(1);
        for (xb, ob) in x.iter().zip(o.chunks_exact_mut(OFFSETS)) {
            let s = |q: &[i8; 32]| {
                let d = _mm256_dpbusd_epi32(_mm256_setzero_si256(), ones, _mm256_loadu_si256(q.as_ptr().cast()));
                _mm_add_epi32(_mm256_castsi256_si128(d), _mm256_extracti128_si256::<1>(d))
            };
            let neg = |v: __m128i| _mm_sub_epi32(_mm_setzero_si128(), _mm_slli_epi32::<7>(v));
            let c = _mm_add_epi32(_mm_slli_epi32::<8>(s(&xb.q2)), s(&xb.q3));
            _mm_storeu_si128(ob.as_mut_ptr().cast(), neg(s(&xb.q1)));
            _mm_storeu_si128(ob.as_mut_ptr().add(4).cast(), neg(c));
        }
    }
}

/// Rows of a mixer's matrix a pass of mix_rows, each with its four lanes in a quarter of a register.
pub const MIX_ROWS: usize = 4;

/// The most (four rows, vector) pairs mix_rows carries between pieces.
const PAIRS: usize = 256;

/// mix::x86::rows on 512-bit registers: rows r0..r1 (r1 - r0 a multiple of 4; row r at w[r * rb..]) of a mixer's matrix
/// against nv vectors of nb blocks (off = mix_offsets of the same blocks), into y[j * ys + r], each with mix::dot's
/// bits. A block's weights go in as w + 128, its first and second 16 in a register each for four rows, so each row's
/// four lane sums come out of VPDPBUSD where the float steps want them. With kb > 0 the blocks go kb at a time.
///
/// # Safety
/// x86_512::on() is true; y is valid for those writes, with nothing else touching them in the meantime.
#[allow(clippy::too_many_arguments)]
pub unsafe fn mix_rows(
    ty: u32,
    w: &[u8],
    rb: usize,
    r0: usize,
    r1: usize,
    x: &[BlockX],
    off: &[i32],
    nb: usize,
    nv: usize,
    y: *mut f32,
    ys: usize,
    kb: usize,
) {
    let bs = block_bytes(ty).expect("mixer type");
    assert!(r0 <= r1 && (r1 - r0).is_multiple_of(MIX_ROWS) && (1..=PAIRS).contains(&nv) && nb > 0);
    assert!(rb >= bs * nb && w.len() >= rb * r1 && x.len() >= nb * nv && off.len() >= nb * nv * OFFSETS);
    // SAFETY: the lengths are checked above; the features and y are the caller's promise
    unsafe {
        match ty {
            Q8_0 => mix_rows_t::<Q8_0>(w, rb, r0, r1, x, off, nb, nv, y, ys, kb),
            _ => mix_rows_t::<IQ4_NL>(w, rb, r0, r1, x, off, nb, nv, y, ys, kb),
        }
    }
}

#[target_feature(enable = "avx2,fma,f16c,avx512f,avx512bw,avx512vl,avx512vnni")]
#[allow(clippy::too_many_arguments)]
unsafe fn mix_rows_t<const T: u32>(
    w: &[u8],
    rb: usize,
    r0: usize,
    r1: usize,
    x: &[BlockX],
    off: &[i32],
    nb: usize,
    nv: usize,
    y: *mut f32,
    ys: usize,
    kb: usize,
) {
    let bs = if T == Q8_0 { 34 } else { 18 };
    let groups = (r1 - r0) / MIX_ROWS;
    let piece = if kb > 0 && groups * nv <= PAIRS { kb.min(nb) } else { nb };
    // without pieces, four rows at a time
    let step = if piece < nb { groups.max(1) } else { 1 };
    // SAFETY: mix_rows' lengths: block b of rows r0..r1 is inside w, block b of vector j inside x and off, and at most
    // PAIRS sums are used; y is writable at j * ys + r (mix_rows' contract)
    unsafe {
        let flip = _mm512_set1_epi8(-128);
        let lv = _mm_loadu_si128(KVALUES_IQ4NL.as_ptr().cast());
        let lv = _mm512_xor_si512(_mm512_broadcast_i32x4(lv), flip);
        let low4 = _mm512_set1_epi8(15);
        let k65536 = _mm512_set1_ps(65536.0);
        let each = _mm512_setr_epi32(0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3);
        let first = _mm512_setr_epi32(0, 4, 8, 12, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0);
        let mut buf = core::mem::MaybeUninit::<[__m512; PAIRS]>::uninit();
        for g0 in (0..groups).step_by(step) {
            let g1 = (g0 + step).min(groups);
            let accs = crate::zeroed_prefix(&mut buf, (g1 - g0) * nv);
            for b0 in (0..nb).step_by(piece) {
                let b1 = (b0 + piece).min(nb);
                for (g, accs) in (g0..g1).zip(accs.chunks_exact_mut(nv)) {
                    let wp = w.as_ptr().add((r0 + g * MIX_ROWS) * rb);
                    for b in b0..b1 {
                        let p = |r: usize| wp.add(r * rb + b * bs);
                        let h = |r: usize| (p(r).cast::<u16>().read_unaligned() as u64) << (16 * r);
                        let d = _mm_cvtph_ps(_mm_cvtsi64_si128((h(0) | h(1) | h(2) | h(3)) as i64));
                        let d = _mm512_permutexvar_ps(each, _mm512_castps128_ps512(d));
                        let (lo, hi) = if T == Q8_0 {
                            let l = |r: usize| _mm256_loadu_si256(p(r).add(2).cast());
                            let two = |r: usize| _mm512_inserti64x4::<1>(_mm512_castsi256_si512(l(r)), l(r + 1));
                            let (ab, cd) = (_mm512_xor_si512(two(0), flip), _mm512_xor_si512(two(2), flip));
                            (
                                _mm512_shuffle_i32x4::<0b10_00_10_00>(ab, cd),
                                _mm512_shuffle_i32x4::<0b11_01_11_01>(ab, cd),
                            )
                        } else {
                            let l = |r: usize| _mm_loadu_si128(p(r).add(2).cast());
                            let z = _mm512_inserti32x4::<1>(_mm512_castsi128_si512(l(0)), l(1));
                            let z = _mm512_inserti32x4::<3>(_mm512_inserti32x4::<2>(z, l(2)), l(3));
                            (
                                _mm512_shuffle_epi8(lv, _mm512_and_si512(z, low4)),
                                _mm512_shuffle_epi8(lv, _mm512_and_si512(_mm512_srli_epi16::<4>(z), low4)),
                            )
                        };
                        for (j, a) in accs.iter_mut().enumerate() {
                            let xb = &*x.as_ptr().add(j * nb + b);
                            let four = |q: *const i8| _mm512_broadcast_i32x4(_mm_loadu_si128(q.cast()));
                            let dp = |s: __m512i, q: &[i8; 32]| {
                                let s = _mm512_dpbusd_epi32(s, lo, four(q.as_ptr()));
                                _mm512_dpbusd_epi32(s, hi, four(q.as_ptr().add(16)))
                            };
                            let op = off.as_ptr().add((j * nb + b) * OFFSETS);
                            let i1 = dp(four(op.cast()), &xb.q1);
                            let i2 = dp(_mm512_setzero_si512(), &xb.q2);
                            let ic = dp(_mm512_add_epi32(_mm512_slli_epi32::<8>(i2), four(op.add(4).cast())), &xb.q3);
                            let sc = _mm512_mul_ps(d, _mm512_set1_ps(xb.c));
                            let sc1 = _mm512_mul_ps(sc, k65536);
                            *a = _mm512_fmadd_ps(_mm512_cvtepi32_ps(i1), sc1, *a);
                            *a = _mm512_fmadd_ps(_mm512_cvtepi32_ps(ic), sc, *a);
                        }
                    }
                }
            }
            for (g, accs) in (g0..g1).zip(accs.chunks_exact(nv)) {
                for (j, &a) in accs.iter().enumerate() {
                    // (0 + 1) + (2 + 3) in each quarter
                    let s = _mm512_add_ps(a, _mm512_movehdup_ps(a));
                    let s = _mm512_add_ps(s, _mm512_shuffle_ps::<0b10_10_10_10>(s, s));
                    let s = _mm512_castps512_ps128(_mm512_permutexvar_ps(first, s));
                    _mm_storeu_ps(y.add(j * ys + r0 + g * MIX_ROWS), s);
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::mix;

    fn rng(mut s: u64) -> impl FnMut() -> u64 {
        move || {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            s
        }
    }

    /// A number in -1..1 from u.
    fn unit(u: u64) -> f32 {
        (u >> 40) as f32 / (1u64 << 23) as f32 - 1.0
    }

    /// dbl_rows, bf16_rows4 and dbl_tokens give the sums a loop over the columns gives: each type, whole and odd
    /// widths, one pass and two of rows, rows further apart than they are wide.
    #[test]
    fn x86_512_dbl_sums() {
        if !crate::x86_512::on() {
            return;
        }
        let mut next = rng(0x5eed_2026_1223);
        for ty in [0u32, 1, 30] {
            let wb = weight_bytes(ty);
            for (rows, cols) in [(16usize, 2048usize), (48, 256), (32, 8192), (16, 7), (32, 77), (16, 64), (16, 130)] {
                let rb = cols * wb + 6 * wb;
                let mut w = vec![0u8; rows * rb];
                for v in w.chunks_exact_mut(wb) {
                    let f = unit(next()) * 0.1;
                    match ty {
                        0 => v.copy_from_slice(&f.to_le_bytes()),
                        1 => v.copy_from_slice(&crate::ops::fp32_to_fp16(f).to_le_bytes()),
                        _ => v.copy_from_slice(&f.to_le_bytes()[2..]),
                    }
                }
                let nt = 13;
                let x: Vec<f32> = (0..nt * cols).map(|_| unit(next()) * 3.0).collect();
                let want = |r: usize, t: usize| {
                    let mut s = 0.0f64;
                    for c in 0..cols {
                        let p = w[r * rb + c * wb..].as_ptr();
                        // SAFETY: the weight at column c of row r, inside w
                        let v = unsafe {
                            match ty {
                                0 => weight::<0>(p),
                                1 => weight::<1>(p),
                                _ => weight::<30>(p),
                            }
                        };
                        s += (v * x[t * cols + c]) as f64;
                    }
                    s as f32
                };
                let mut y = vec![0.0f32; rows];
                // SAFETY: on() above
                unsafe { dbl_rows(ty, &w, rb, &x[..cols], &mut y) };
                for (r, y) in y.iter().enumerate() {
                    assert_eq!(y.to_bits(), want(r, 0).to_bits(), "type {ty}, {rows} x {cols}: row {r}");
                }
                if ty == 30 {
                    let four: Vec<u16> = (0..4 * cols)
                        .map(|i| {
                            let at = i / cols * rb + i % cols * 2;
                            u16::from_le_bytes([w[at], w[at + 1]])
                        })
                        .collect();
                    let mut y = [0.0f32; 4];
                    // SAFETY: on() above
                    unsafe { bf16_rows4(&four, &x[..cols], &mut y) };
                    for (r, y) in y.iter().enumerate() {
                        assert_eq!(y.to_bits(), want(r, 0).to_bits(), "four rows, {cols} wide: row {r}");
                    }
                }
                let mut xi = vec![f32::NAN; cols * TOKENS];
                interleave(&x, cols, nt, &mut xi);
                for n in 1..=4 {
                    let mut y = [[f32::NAN; TOKENS]; 4];
                    // SAFETY: on() above
                    unsafe { dbl_tokens(ty, &w[2 * rb..], rb, cols, &xi, &mut y[..n]) };
                    for (r, y) in y.iter().enumerate().take(n) {
                        for (t, y) in y.iter().enumerate().take(nt) {
                            assert_eq!(y.to_bits(), want(2 + r, t).to_bits(), "type {ty}, {cols} wide: row {r} of {n}");
                        }
                    }
                }
            }
        }
    }

    /// bf16_x8 gives each (row, vector) the fused sum over the columns, for every row count.
    #[test]
    fn x86_512_bf16_x8() {
        if !crate::x86_512::on() {
            return;
        }
        let mut next = rng(0x1b57_2026_1223);
        for cols in [256usize, 2048, 71, 5] {
            let w: Vec<u16> = (0..BF16_ROWS * cols).map(|_| ((unit(next()) * 0.1).to_bits() >> 16) as u16).collect();
            let xd: Vec<f64> = (0..8 * cols).map(|_| unit(next()) as f64).collect();
            for n in 1..=BF16_ROWS {
                let mut y = [[f32::NAN; 8]; BF16_ROWS];
                // SAFETY: on() above
                unsafe { bf16_x8(&w, cols, &xd, &mut y[..n]) };
                for (r, y) in y.iter().enumerate().take(n) {
                    for (t, y) in y.iter().enumerate() {
                        let mut s = 0.0f64;
                        for c in 0..cols {
                            s = (f32::from_bits((w[r * cols + c] as u32) << 16) as f64).mul_add(xd[8 * c + t], s);
                        }
                        assert_eq!(y.to_bits(), (s as f32).to_bits(), "{cols} wide: row {r} of {n}, vector {t}");
                    }
                }
            }
        }
    }

    /// planes gives mix::quantize_scalar's blocks: random numbers, blocks of zeros, one large number among small ones,
    /// numbers on the steps and half steps where planes carry, an infinity and a NaN.
    #[test]
    fn x86_512_planes() {
        if !crate::x86_512::on() {
            return;
        }
        let mut next = rng(0x0b10_2026_1223);
        let mut x: Vec<f32> = (0..32 * 4000).map(|i| unit(next()) * [1.0, 3e-3, 40.0, 1e-20][i / 32 % 4]).collect();
        x[..32].fill(0.0);
        x[40] = 1e6;
        x[70] = f32::INFINITY;
        x[100] = f32::NAN;
        for (i, v) in x[128..32 * 1000].iter_mut().enumerate() {
            // whole, half and nearly half steps of each plane under a largest value of 127
            let (a, b) = (next() % 255, next() % 512);
            *v = if i % 32 == 0 { 127.0 } else { a as f32 - 127.0 + b as f32 / 512.0 };
            if i % 3 == 0 {
                *v = f32::from_bits(v.to_bits() ^ 1).clamp(-127.0, 127.0);
            }
        }
        let (mut a, mut b) = (vec![BlockX::default(); x.len() / 32], vec![BlockX::default(); x.len() / 32]);
        mix::quantize_scalar(&x, &mut a);
        // SAFETY: on() above
        unsafe { planes(&x, &mut b) };
        for (i, (a, b)) in a.iter().zip(&b).enumerate() {
            assert_eq!((a.c.to_bits(), a.q1, a.q2, a.q3), (b.c.to_bits(), b.q1, b.q2, b.q3), "block {i}");
        }
    }

    /// mix_rows gives every (row, vector) mix::dot_scalar's bits, and mix_offsets -128 x lane_sums: both types, the
    /// mixers' shapes and odd ones, whole rows and pieces, planes and weights at their limits.
    #[test]
    fn x86_512_mix_rows() {
        if !crate::x86_512::on() {
            return;
        }
        let mut next = rng(0x3141_2026_1223);
        for ty in [Q8_0, IQ4_NL] {
            let bs = block_bytes(ty).unwrap();
            for (nb, rows, nv, kb) in [
                (256usize, 8usize, 1usize, 0usize),
                (8, 64, 1, 0),
                (256, 16, 16, 16),
                (8, 64, 16, 16),
                (257, 4, 3, 16),
                (37, 12, 5, 8),
                (1, 4, 2, 0),
                (40, 100, 16, 16),
            ] {
                for trial in 0..4 {
                    let rb = nb * bs + 6;
                    let mut w: Vec<u8> = (0..(rows + 1) * rb).map(|_| (next() >> 33) as u8).collect();
                    for blk in w.chunks_exact_mut(rb).flat_map(|r| r[..nb * bs].chunks_exact_mut(bs)) {
                        let d = crate::ops::fp32_to_fp16(0.001 + 0.03 * unit(next()).abs());
                        blk[..2].copy_from_slice(&d.to_le_bytes());
                        if trial < 2 {
                            blk[2..].fill([0x80, 0x7f][trial]);
                        }
                    }
                    let mut x = vec![BlockX::default(); nb * nv];
                    for xb in x.iter_mut() {
                        xb.c = [0.0, 1e-30, 1e-6, 1e-6][trial] * unit(next()).abs();
                        for i in 0..32 {
                            let mut q = || if trial == 0 { -128 } else { (next() >> 33) as i8 };
                            (xb.q1[i], xb.q2[i], xb.q3[i]) = (q().max(-127), q(), q());
                        }
                    }
                    let mut off = vec![0i32; x.len() * OFFSETS];
                    // SAFETY: on() above
                    unsafe { mix_offsets(&x, &mut off) };
                    let mut sums = vec![0i32; x.len() * mix::x86::SUMS];
                    mix::x86::lane_sums(&x, &mut sums);
                    assert!(off.iter().zip(&sums).all(|(o, s)| *o == -128 * s));
                    let ys = rows + 2;
                    let mut y = vec![f32::NAN; nv * ys];
                    // SAFETY: on() above; y holds nv x ys
                    unsafe { mix_rows(ty, &w, rb, 1, rows + 1, &x, &off, nb, nv, y.as_mut_ptr(), ys, kb) };
                    for j in 0..nv {
                        for r in 0..ys {
                            let got = y[j * ys + r];
                            if !(1..=rows).contains(&r) {
                                assert!(got.is_nan(), "a write past the rows");
                                continue;
                            }
                            let want = mix::dot_scalar(ty, &w[r * rb..r * rb + nb * bs], &x[j * nb..(j + 1) * nb]);
                            assert_eq!(got.to_bits(), want.to_bits(), "type {ty}, {nb} blocks: row {r} vector {j}");
                        }
                    }
                }
            }
        }
    }
}
