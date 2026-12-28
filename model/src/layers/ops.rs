//! ops.rs - element-wise operations, each in a fixed order of operations. Nothing here is fused unless it is written as
//! a fused step. expf, sqrtf, powf, cosf and sinf come from the C runtime (llvm-mingw's UCRT), so they round the same
//! as in any other build that uses it.

/// RMS norm. The squares are summed in f64, in order; then scale = 1 / sqrtf((float)(ss / n) + eps) and out = x *
/// scale * w.
pub fn rms_norm(out: &mut [f32], x: &[f32], w: &[f32], eps: f32) {
    let n = x.len();
    let mut ss = 0.0f64;
    for &v in x {
        ss += v as f64 * v as f64;
    }
    let scale = 1.0f32 / ((ss / n as f64) as f32 + eps).sqrt();
    for i in 0..n {
        out[i] = x[i] * scale * w[i];
    }
}

/// RMS norm in place: the same steps as rms_norm.
pub fn rms_norm_inplace(x: &mut [f32], w: &[f32], eps: f32) {
    let n = x.len();
    let mut ss = 0.0f64;
    for &v in x.iter() {
        ss += v as f64 * v as f64;
    }
    let scale = 1.0f32 / ((ss / n as f64) as f32 + eps).sqrt();
    for i in 0..n {
        x[i] = x[i] * scale * w[i];
    }
}

pub fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

/// o[i] = sigmoid(x[i]), with sigmoid's bits. On ARM four at a time where the system's exp is the one exp4 computes
/// (exp4_is_exp): a Qwen4 token takes 650,000 of these in its mixers' gates alone.
pub fn sigmoids(x: &[f32], o: &mut [f32]) {
    assert_eq!(x.len(), o.len());
    #[allow(unused_mut)]
    let mut done = 0;
    #[cfg(target_arch = "aarch64")]
    if *exp4_is_exp() {
        use std::arch::aarch64::*;
        for (x, o) in x.chunks_exact(4).zip(o.chunks_exact_mut(4)) {
            // SAFETY: NEON is baseline on aarch64, and the slices are four long
            unsafe {
                let v = vnegq_f32(vld1q_f32(x.as_ptr()));
                // (false for a NaN too)
                if vminvq_u32(vcleq_f32(vabsq_f32(v), vdupq_n_f32(EXP4_MOST))) != 0 {
                    let one = vdupq_n_f32(1.0);
                    vst1q_f32(o.as_mut_ptr(), vdivq_f32(one, vaddq_f32(one, exp4(v))));
                } else {
                    o.iter_mut().zip(x).for_each(|(o, &x)| *o = sigmoid(x));
                }
            }
        }
        done = x.len() / 4 * 4;
    }
    o[done..].iter_mut().zip(&x[done..]).for_each(|(o, &x)| *o = sigmoid(x));
}

/// y[i] *= sigmoid(z[i]).
pub fn gate(y: &mut [f32], z: &[f32]) {
    assert_eq!(y.len(), z.len());
    let mut s = [0.0f32; 128];
    for (y, z) in y.chunks_mut(s.len()).zip(z.chunks(s.len())) {
        let s = &mut s[..z.len()];
        sigmoids(z, s);
        y.iter_mut().zip(s).for_each(|(y, s)| *y *= *s);
    }
}

/// The largest magnitude exp4 takes.
#[cfg(target_arch = "aarch64")]
const EXP4_MOST: f32 = 87.0;

/// 2^(i / 32) for i in 0..32, less i in the bits exp4 adds back with the exponent.
#[cfg(target_arch = "aarch64")]
static EXP4_TABLE: std::sync::LazyLock<[u64; 32]> = std::sync::LazyLock::new(|| {
    std::array::from_fn(|i| (i as f64 / 32.0).exp2().to_bits().wrapping_sub((i as u64) << 47))
});

/// e^x for four floats of at most EXP4_MOST, the way ARM's optimized-routines, and after them the C libraries, compute
/// a float's: in f64, with 32 table entries and a cubic, rounded once at the end.
///
/// # Safety
/// None beyond its arguments (unsafe for the intrinsics it calls).
#[cfg(target_arch = "aarch64")]
#[inline(always)]
unsafe fn exp4(x: std::arch::aarch64::float32x4_t) -> std::arch::aarch64::float32x4_t {
    use std::arch::aarch64::*;
    const N: f64 = 32.0;
    const C: [f64; 3] = [
        f64::from_bits(0x3fac_6af8_4b91_2394) / N / N / N,
        f64::from_bits(0x3fce_bfce_50fa_c4f3) / N / N,
        f64::from_bits(0x3fe6_2e42_ff0c_52d6) / N,
    ];
    let table = &*EXP4_TABLE;
    // SAFETY: NEON is baseline on aarch64, and every table index is masked to its 32 entries
    unsafe {
        let half = |x: float64x2_t| {
            let z = vmulq_n_f64(x, std::f64::consts::LOG2_E * N);
            let k = vrndnq_f64(z);
            let r = vsubq_f64(z, k);
            let k = vcvtq_s64_f64(k);
            let at = |i: i64| vld1_u64(table.as_ptr().add(i as usize & 31));
            let t = vcombine_u64(at(vgetq_lane_s64::<0>(k)), at(vgetq_lane_s64::<1>(k)));
            let s = vreinterpretq_f64_u64(vaddq_u64(t, vreinterpretq_u64_s64(vshlq_n_s64::<47>(k))));
            let p = vfmaq_n_f64(vdupq_n_f64(C[1]), r, C[0]);
            let y = vfmaq_n_f64(vdupq_n_f64(1.0), r, C[2]);
            vmulq_f64(vfmaq_f64(y, p, vmulq_f64(r, r)), s)
        };
        let (lo, hi) = (half(vcvt_f64_f32(vget_low_f32(x))), half(vcvt_high_f64_f32(x)));
        vcvt_high_f32_f64(vcvt_f32_f64(lo), hi)
    }
}

/// Whether exp4 gives the bits of this system's f32::exp: found out once, over some 270,000 floats spread through its
/// range. (On Windows on ARM all 2,237,399,042 floats up to 87 were compared once: none differs.) Where it does not,
/// sigmoids goes one at a time.
#[cfg(target_arch = "aarch64")]
fn exp4_is_exp() -> &'static bool {
    static SAME: std::sync::LazyLock<bool> = std::sync::LazyLock::new(|| {
        use std::arch::aarch64::*;
        (0..EXP4_MOST.to_bits()).step_by(4 * 4099).all(|b| {
            let x: [f32; 4] = std::array::from_fn(|i| {
                let v = f32::from_bits(b + 4099 * i as u32).min(EXP4_MOST);
                if (b >> 3) % 2 == i as u32 % 2 { v } else { -v }
            });
            let mut e = [0.0f32; 4];
            // SAFETY: four floats in range each way
            unsafe { vst1q_f32(e.as_mut_ptr(), exp4(vld1q_f32(x.as_ptr()))) };
            e.iter().zip(&x).all(|(e, x)| e.to_bits() == x.exp().to_bits())
        })
    });
    &SAME
}

/// TORC_TRACE: one line about a hidden state after a layer (its root mean square, largest magnitude and first three
/// values), enough to see where two runs part.
pub fn trace_state(layer: usize, v: &[f32]) {
    let ms = v.iter().map(|&a| a as f64 * a as f64).sum::<f64>() / v.len().max(1) as f64;
    let top = v.iter().fold(0.0f32, |m, a| m.max(a.abs()));
    let head: Vec<String> = v.iter().take(3).map(|a| format!("{a:+.6}")).collect();
    eprintln!("trace layer {layer}: rms {:.6} max {top:.4} head {}", ms.sqrt(), head.join(" "));
    // TORC_DUMP=dir: the state itself as dir/<layer>.f32 (the last call per layer wins), to compare with a reference
    if let Some(dir) = crate::switches::get("TORC_DUMP") {
        let b: Vec<u8> = v.iter().flat_map(|a| a.to_le_bytes()).collect();
        let _ = std::fs::write(format!("{dir}/{layer}.f32"), b);
    }
}

/// NeoX-style rotary embedding on the first n dimensions, rotating the pairs (i, i + n/2).
pub fn rope_neox(v: &mut [f32], n: usize, cs: &[f32], sn: &[f32]) {
    let half = n / 2;
    for i in 0..half {
        let (a, b) = (v[i], v[i + half]);
        v[i] = a * cs[i] - b * sn[i];
        v[i + half] = a * sn[i] + b * cs[i];
    }
}

/// Rotary embedding on adjacent pairs (2i, 2i + 1) of the first n dimensions (llama.cpp's "norm" type: ernie4_5-moe),
/// with the same table as rope_neox.
pub fn rope_pairs(v: &mut [f32], n: usize, cs: &[f32], sn: &[f32]) {
    for i in 0..n / 2 {
        let (a, b) = (v[2 * i], v[2 * i + 1]);
        v[2 * i] = a * cs[i] - b * sn[i];
        v[2 * i + 1] = a * sn[i] + b * cs[i];
    }
}

/// The RoPE table for one position: theta_i = pos * powf(base, -2i / n_rot).
pub fn rope_row(cs: &mut [f32], sn: &mut [f32], pos: u32, n_rot: u32, base: f32) {
    for i in 0..(n_rot / 2) as usize {
        let theta = pos as f32 * base.powf(-2.0 * i as f32 / n_rot as f32);
        cs[i] = theta.cos();
        sn[i] = theta.sin();
    }
}

/// The RoPE table for a token whose position has four planes (temporal, height, width, spare): pair `i` of the n_rot/2
/// pairs takes the plane its section names, so sections {11, 11, 10, 0} puts pairs 0..11 on plane 0, 11..22 on plane 1
/// and 22..32 on plane 2. This is Qwen2 VL's layout (llama.cpp's MROPE); every model with a picture here so far is
/// trained with the other one, rope_row_interleaved. Every other expression is rope_row's, so four equal planes give
/// the same bits, and a text run over this path and a text run over rope_row cannot differ.
pub fn rope_row_sections(cs: &mut [f32], sn: &mut [f32], pos: [u32; 4], n_rot: u32, base: f32, sections: &[u32; 4]) {
    // where each plane's pairs end: pair i is on the first plane whose edge is above i
    let mut edge = [0u32; 4];
    let mut acc = 0u32;
    for (e, &s) in edge.iter_mut().zip(sections) {
        acc += s;
        *e = acc;
    }
    for i in 0..(n_rot / 2) as usize {
        let p = if (i as u32) < edge[0] {
            0
        } else if (i as u32) < edge[1] {
            1
        } else if (i as u32) < edge[2] {
            2
        } else {
            3
        };
        let theta = pos[p] as f32 * base.powf(-2.0 * i as f32 / n_rot as f32);
        cs[i] = theta.cos();
        sn[i] = theta.sin();
    }
}

/// The plane of pair `i` when the sections are interleaved: pairs go temporal, height, width in turn, each until its
/// section has run out, and what is left over is the spare plane's.
fn interleaved_plane(i: u32, sections: &[u32; 4]) -> usize {
    let p = (i % 3) as usize;
    if i < 3 * sections[p] { p } else { 3 }
}

/// Whether interleaving gives every pair one of the three planes a picture sets, none the spare one.
pub fn interleaves(sections: &[u32; 4], n_rot: u32) -> bool {
    (0..n_rot / 2).all(|i| interleaved_plane(i, sections) < 3)
}

/// rope_row_sections for a model trained with the sections interleaved over the pairs (t, h, w, t, h, w, ..) instead of
/// laid one after another: llama.cpp's IMROPE. Here too four equal planes give rope_row's bits. What the pairs left
/// over take is the caller's fourth position (attn::rope_table).
pub fn rope_row_interleaved(cs: &mut [f32], sn: &mut [f32], pos: [u32; 4], n_rot: u32, base: f32, sections: &[u32; 4]) {
    for i in 0..(n_rot / 2) as usize {
        let p = interleaved_plane(i as u32, sections);
        let theta = pos[p] as f32 * base.powf(-2.0 * i as f32 / n_rot as f32);
        cs[i] = theta.cos();
        sn[i] = theta.sin();
    }
}

/// The order a top-K is taken in: value descending (by total_cmp), and equal values by the lower id. It is a total
/// order on (id, value) pairs, so the first k form one set however they are found.
pub fn by_rank(a: &(u32, f32), b: &(u32, f32)) -> std::cmp::Ordering {
    b.1.total_cmp(&a.1).then(a.0.cmp(&b.0))
}

/// Up to this k, top_k finds its set in one scan of the row; above it, it selects from every pair.
pub const TOP_K_SCAN: usize = 64;

/// The k highest-ranked values of l under by_rank, as (index, value) pairs in rank order. Up to TOP_K_SCAN this is a
/// single pass: a value is only kept if it ranks above the current k-th, and because indices rise as the scan goes, an
/// equal value never displaces one already kept. Almost every value costs one comparison. Above TOP_K_SCAN, every pair
/// is selected and sorted instead. Both paths give the same set in the same order (test top_k_is_the_select).
pub fn top_k(l: &[f32], k: usize) -> Vec<(u32, f32)> {
    let k = k.min(l.len());
    if k == 0 {
        return Vec::new();
    }
    if k > TOP_K_SCAN {
        let mut c: Vec<(u32, f32)> = l.iter().enumerate().map(|(i, &v)| (i as u32, v)).collect();
        if k < c.len() {
            c.select_nth_unstable_by(k - 1, by_rank);
            c.truncate(k);
        }
        c.sort_by(by_rank);
        return c;
    }
    let mut best: Vec<(u32, f32)> = Vec::with_capacity(k + 1);
    for (i, &v) in l.iter().enumerate() {
        if best.len() == k && v.total_cmp(&best[k - 1].1) != std::cmp::Ordering::Greater {
            continue;
        }
        let e = (i as u32, v);
        let at = best.partition_point(|x| by_rank(x, &e) == std::cmp::Ordering::Less);
        best.insert(at, e);
        best.truncate(k);
    }
    best
}

/// The index of the first largest value - exactly what a plain scan from f32::MIN gives when it keeps each value that
/// is greater: a NaN is never kept, ties go to the lower index, -0 and +0 count as equal, and a row with nothing above
/// f32::MIN gives 0. On ARM64 it finds the largest value first (FMAXNM, sixteen at a time) and then the first index
/// holding it, which is the same index.
pub fn argmax(l: &[f32]) -> usize {
    #[cfg(target_arch = "aarch64")]
    {
        use std::arch::aarch64::*;
        let n16 = l.len() / 16 * 16;
        // SAFETY: every index read is below n16, which is at most l.len().
        let mut m = unsafe {
            let p = l.as_ptr();
            let mut a = [vdupq_n_f32(f32::MIN); 4];
            let mut i = 0;
            while i < n16 {
                for (k, ak) in a.iter_mut().enumerate() {
                    *ak = vmaxnmq_f32(*ak, vld1q_f32(p.add(i + 4 * k)));
                }
                i += 16;
            }
            vmaxnmvq_f32(vmaxnmq_f32(vmaxnmq_f32(a[0], a[1]), vmaxnmq_f32(a[2], a[3])))
        };
        for &v in &l[n16..] {
            if v > m {
                m = v;
            }
        }
        // nothing above f32::MIN (or an empty row): the plain scan would return 0
        if m <= f32::MIN {
            return 0;
        }
        return l.iter().position(|&v| v == m).unwrap_or(0);
    }
    #[allow(unreachable_code)]
    l.iter().enumerate().fold((0usize, f32::MIN), |b, (i, &v)| if v > b.1 { (i, v) } else { b }).0
}

#[cfg(test)]
mod tests {
    use super::*;

    /// sigmoids and gate have sigmoid's bits, whatever the length, past exp4's range and for what is not a number.
    #[test]
    fn sigmoids_same_bits() {
        let mut x: Vec<f32> = (0..200_000).map(|i| (i as f32 - 100_000.0) * 1.1e-3).collect();
        x.extend([0.0, -0.0, 1e-30, -1e-30, 87.0, -87.0, 87.1, -87.1, 104.0, -104.0, 1e9, -1e9]);
        x.extend([f32::INFINITY, f32::NEG_INFINITY, f32::NAN, f32::MIN_POSITIVE, 3.0]);
        let mut o = vec![0.0f32; x.len()];
        sigmoids(&x, &mut o);
        let same = |a: f32, b: f32| a.to_bits() == b.to_bits() || a.is_nan() && b.is_nan();
        assert!(o.iter().zip(&x).all(|(&o, &x)| same(o, sigmoid(x))));
        let mut y: Vec<f32> = x.iter().map(|x| x * 0.37 + 1.0).collect();
        let want: Vec<f32> = y.iter().zip(&x).map(|(&y, &x)| y * sigmoid(x)).collect();
        gate(&mut y, &x);
        assert!(y.iter().zip(&want).all(|(&a, &b)| same(a, b)));
    }

    /// Equal planes over the section path give rope_row's table bit for bit, and {11, 11, 10, 0} puts every pair on the
    /// plane its section names: pairs 0..11 the first, 11..22 the second, 22..32 the third.
    #[test]
    fn a_sectioned_rope_agrees_with_plain_rope_when_the_planes_are_equal() {
        let (n_rot, base) = (64u32, 1e7f32);
        let (mut a, mut b, mut sa, mut sb) = (vec![0.0f32; 32], vec![0.0f32; 32], vec![0.0f32; 32], vec![0.0f32; 32]);
        for pos in [0u32, 1, 7, 4096, 131072] {
            rope_row(&mut a, &mut sa, pos, n_rot, base);
            rope_row_sections(&mut b, &mut sb, [pos; 4], n_rot, base, &[11, 11, 10, 0]);
            assert_eq!(a, b, "cos at position {pos}");
            assert_eq!(sa, sb, "sin at position {pos}");
        }
        rope_row_sections(&mut b, &mut sb, [5, 9, 13, 0], n_rot, base, &[11, 11, 10, 0]);
        let want = (0..11usize).map(|i| (i, 5u32)).chain((11..22).map(|i| (i, 9))).chain((22..32).map(|i| (i, 13)));
        for (i, plane) in want {
            let theta = plane as f32 * base.powf(-2.0 * i as f32 / n_rot as f32);
            assert_eq!(b[i], theta.cos(), "pair {i} takes the wrong plane");
            assert_eq!(sb[i], theta.sin(), "pair {i} takes the wrong plane");
        }
    }

    /// The interleaved layout: equal planes give rope_row's bits, and with {11, 11, 10, 0} pair i takes plane i % 3 (32
    /// pairs: 11 temporal, 11 height, 10 width, none spare). Sections that run out early leave the spare plane pairs.
    #[test]
    fn an_interleaved_rope_deals_the_pairs_out_in_turn() {
        let (n_rot, base, sec) = (64u32, 1e7f32, [11u32, 11, 10, 0]);
        let (mut a, mut b, mut sa, mut sb) = (vec![0.0f32; 32], vec![0.0f32; 32], vec![0.0f32; 32], vec![0.0f32; 32]);
        for pos in [0u32, 1, 7, 4096, 131072] {
            rope_row(&mut a, &mut sa, pos, n_rot, base);
            rope_row_interleaved(&mut b, &mut sb, [pos; 4], n_rot, base, &sec);
            assert_eq!(a, b, "cos at position {pos}");
            assert_eq!(sa, sb, "sin at position {pos}");
        }
        let pos = [5u32, 9, 13, 0];
        rope_row_interleaved(&mut b, &mut sb, pos, n_rot, base, &sec);
        for i in 0..32usize {
            let theta = pos[i % 3] as f32 * base.powf(-2.0 * i as f32 / n_rot as f32);
            assert_eq!((b[i], sb[i]), (theta.cos(), theta.sin()), "pair {i} takes the wrong plane");
        }
        assert!(interleaves(&sec, n_rot));
        assert!(!interleaves(&[0; 4], n_rot));
        let spare: Vec<u32> = (0..64).filter(|&i| interleaved_plane(i, &[24, 20, 20, 0]) == 3).collect();
        assert_eq!(spare, [61, 62]);
    }

    /// llama.cpp's rule for pair `i`, branch for branch (ggml-cpu/ops.cpp, ggml_mrope_cache_init with is_imrope); 3 is
    /// its fourth position, theta_e.
    fn llama_cpp_plane(i: u32, s: &[u32; 4]) -> usize {
        let sector = i % s.iter().sum::<u32>();
        if sector % 3 == 1 && sector < 3 * s[1] {
            1
        } else if sector % 3 == 2 && sector < 3 * s[2] {
            2
        } else if sector.is_multiple_of(3) && sector < 3 * s[0] {
            0
        } else {
            3
        }
    }

    /// The plane of every pair, by llama.cpp's rule and written out (t: temporal, h: height, w: width, -: the spare),
    /// for the sections the models that read pictures declare. Each pair keeps its own frequency whatever its plane.
    fn pairs_are(sections: [u32; 4], n_rot: u32, want: &str) {
        let (pos, base) = ([5u32, 9, 13, 0], 1e7f32);
        let half = (n_rot / 2) as usize;
        assert_eq!(want.len(), half);
        let (mut cs, mut sn) = (vec![0.0f32; half], vec![0.0f32; half]);
        rope_row_interleaved(&mut cs, &mut sn, pos, n_rot, base, &sections);
        let (mut c, mut s) = (vec![0.0f32; half], vec![0.0f32; half]);
        for (i, name) in want.chars().enumerate() {
            let plane = "thw-".find(name).unwrap();
            assert_eq!(llama_cpp_plane(i as u32, &sections), plane, "pair {i}: not what llama.cpp gives");
            rope_row(&mut c, &mut s, pos[plane], n_rot, base);
            assert_eq!((cs[i], sn[i]), (c[i], s[i]), "pair {i} takes the wrong plane");
        }
    }

    /// Qwen3.5, Qwen3.6 and Qwen4: 32 pairs, dealt out in turn to the end.
    #[test]
    fn qwen35_pairs_are_llama_cpps() {
        pairs_are([11, 11, 10, 0], 64, "thwthwthwthwthwthwthwthwthwthwth");
    }

    /// Qwen3 VL: 64 pairs. Height and width run out after 20 each, so pairs 61 and 62 are the spare plane's.
    #[test]
    fn qwen3vl_pairs_are_llama_cpps() {
        pairs_are([24, 20, 20, 0], 128, &("thw".repeat(20) + "t--t"));
    }

    /// top_k against selecting from every pair and sorting: the same pairs in the same order, with k on both sides of
    /// the scan's limit, rows full of ties and signed zeros, short rows and a full vocabulary.
    #[test]
    fn top_k_is_the_select() {
        let full = |l: &[f32], k: usize| {
            let mut c: Vec<(u32, f32)> = l.iter().enumerate().map(|(i, &v)| (i as u32, v)).collect();
            let k = k.min(c.len());
            if k > 0 && k < c.len() {
                c.select_nth_unstable_by(k - 1, by_rank);
            }
            c.truncate(k);
            c.sort_by(by_rank);
            c
        };
        let mut s = 0x3c6e_f372_fe94_f82bu64;
        let mut rnd = || {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            ((s >> 40) as f32 / (1u64 << 24) as f32) * 20.0 - 10.0
        };
        let rows: Vec<Vec<f32>> = vec![
            (0..10).map(|_| rnd()).collect(),
            (0..1000).map(|_| (rnd() / 3.0).round()).collect(),
            (0..1000).map(|i| if i % 2 == 0 { -0.0 } else { 0.0 }).collect(),
            (0..248_320).map(|_| rnd()).collect(),
            (0..248_320).map(|_| (rnd() * 2.0).round()).collect(),
        ];
        for (r, l) in rows.iter().enumerate() {
            for k in [0usize, 1, 2, 3, 20, 63, 64, 65, 300, 2000] {
                let (a, b) = (top_k(l, k), full(l, k));
                assert!(
                    a.len() == b.len() && a.iter().zip(&b).all(|(x, y)| x.0 == y.0 && x.1.to_bits() == y.1.to_bits()),
                    "row {r} k {k}"
                );
            }
        }
    }

    /// argmax against the plain scan: random rows, rows with ties, signed zeros, -inf, NaN and nothing above f32::MIN,
    /// every length from 0 to 69 and a full vocabulary.
    #[test]
    fn argmax_is_the_scan() {
        let scan =
            |l: &[f32]| l.iter().enumerate().fold((0usize, f32::MIN), |b, (i, &v)| if v > b.1 { (i, v) } else { b }).0;
        let mut s = 0x2b7e_1516_28ae_d2a6u64;
        let mut rnd = || {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            ((s >> 40) as f32 / (1u64 << 24) as f32) * 20.0 - 10.0
        };
        let mut rows: Vec<Vec<f32>> = Vec::new();
        for n in 0..70usize {
            rows.push((0..n).map(|_| rnd()).collect());
            rows.push((0..n).map(|_| (rnd() / 4.0).round()).collect());
            rows.push(
                (0..n)
                    .map(|i| {
                        if i % 3 == 0 {
                            -0.0
                        } else if i % 3 == 1 {
                            0.0
                        } else {
                            -1.0 - rnd().abs()
                        }
                    })
                    .collect(),
            );
            rows.push((0..n).map(|i| if i % 5 == 0 { f32::NAN } else { rnd() }).collect());
            rows.push(vec![f32::NEG_INFINITY; n]);
            rows.push(vec![f32::MIN; n]);
        }
        rows.push((0..248_320).map(|_| rnd()).collect());
        let mut big: Vec<f32> = (0..248_320).map(|_| (rnd() / 2.0).round()).collect();
        big[200_000] = 1e9;
        big[1000] = 1e9;
        rows.push(big);
        for (r, l) in rows.iter().enumerate() {
            assert_eq!(argmax(l), scan(l), "row {r} (len {})", l.len());
        }
    }

    #[test]
    fn rms_norm_unit_weights_gives_unit_rms() {
        let x: Vec<f32> = (0..256).map(|i| (i as f32 - 128.0) / 7.0).collect();
        let mut y = vec![0.0; 256];
        rms_norm(&mut y, &x, &vec![1.0; 256], 1e-6);
        let rms = (y.iter().map(|v| (*v as f64).powi(2)).sum::<f64>() / 256.0).sqrt();
        assert!((rms - 1.0).abs() < 1e-5);
    }
}
