// SPDX-License-Identifier: MIT
//! enc.rs - f32 rows into the block formats: ggml's own quantisers without an importance matrix (ggml-quants.c:
//! quantize_row_q4_K_ref, _q5_K_ref, _q6_K_ref and quantize_iq4_nl; MIT, Copyright (c) 2023-2026 The ggml authors),
//! operation for operation, and Q8_0 with its reference rounding. For a matrix requantised at load (TORC_RECIPE).

use crate::q8k::f32_to_f16;
use crate::{QK, f16_to_f32};

/// ggml's nearest_int: ties to even, through the mantissa of 1.5 x 2^23 + v.
fn nearest_int(v: f32) -> i32 {
    ((v + 12_582_912.0).to_bits() & 0x007f_ffff) as i32 - 0x0040_0000
}

/// make_qkx2_quants on up to 32 numbers: the codes 0..=nmax into l, and the scale and the (negated) minimum of the fit
/// with the least weighted square error over nstep + 1 trial scales.
fn fit_min(nmax: i32, x: &[f32], w: &[f32], l: &mut [u8], rmin: f32, nstep: i32) -> (f32, f32) {
    let n = x.len();
    let (mut min, mut max) = (x[0], x[0]);
    let mut sum_w = w[0];
    let mut sum_x = sum_w * x[0];
    for i in 1..n {
        min = if x[i] < min { x[i] } else { min };
        max = if x[i] > max { x[i] } else { max };
        sum_w += w[i];
        sum_x += w[i] * x[i];
    }
    if min > 0.0 {
        min = 0.0;
    }
    if max == min {
        l.fill(0);
        return (0.0, -min);
    }
    let iscale = nmax as f32 / (max - min);
    let mut scale = 1.0 / iscale;
    let mut best = 0.0f32;
    for i in 0..n {
        l[i] = nearest_int(iscale * (x[i] - min)).clamp(0, nmax) as u8;
        let diff = scale * l[i] as f32 + min - x[i];
        best += w[i] * (diff * diff);
    }
    let mut aux = [0u8; 32];
    for is in 0..=nstep {
        // (each trial's codes are taken from the best minimum so far, as ggml's are)
        let iscale = (rmin + 0.1 * is as f32 + nmax as f32) / (max - min);
        let (mut sl, mut sl2, mut sxl) = (0.0f32, 0.0f32, 0.0f32);
        for i in 0..n {
            let c = nearest_int(iscale * (x[i] - min)).clamp(0, nmax);
            aux[i] = c as u8;
            let c = c as f32;
            sl += w[i] * c;
            sl2 += w[i] * c * c;
            sxl += w[i] * c * x[i];
        }
        let d = sum_w * sl2 - sl * sl;
        if d > 0.0 {
            let mut ts = (sum_w * sxl - sum_x * sl) / d;
            let mut tm = (sl2 * sum_x - sl * sxl) / d;
            if tm > 0.0 {
                tm = 0.0;
                ts = sxl / sl2;
            }
            let mut e = 0.0f32;
            for i in 0..n {
                let diff = ts * aux[i] as f32 + tm - x[i];
                e += w[i] * (diff * diff);
            }
            if e < best {
                l.copy_from_slice(&aux[..n]);
                (best, scale, min) = (e, ts, tm);
            }
        }
    }
    (scale, -min)
}

/// One Q4_K (five: Q5_K) block from 256 numbers.
fn q45k(five: bool, x: &[f32], o: &mut [u8]) {
    let (nmax, rmin, nstep) = if five { (31, -0.5, 15) } else { (15, -1.0, 20) };
    let mut l = [0u8; QK];
    let (mut scales, mut mins) = ([0.0f32; 8], [0.0f32; 8]);
    let (mut max_scale, mut max_min) = (0.0f32, 0.0f32);
    for j in 0..8 {
        let xb = &x[32 * j..32 * j + 32];
        let sum_x2 = xb.iter().fold(0.0f32, |a, v| a + v * v);
        let av = (sum_x2 / 32.0).sqrt();
        let w: [f32; 32] = std::array::from_fn(|i| av + xb[i].abs());
        (scales[j], mins[j]) = fit_min(nmax, xb, &w, &mut l[32 * j..32 * j + 32], rmin, nstep);
        max_scale = max_scale.max(scales[j]);
        max_min = max_min.max(mins[j]);
    }
    let inv_scale = if max_scale > 0.0 { 63.0 / max_scale } else { 0.0 };
    let inv_min = if max_min > 0.0 { 63.0 / max_min } else { 0.0 };
    o.fill(0);
    let (d, dmin) = (f32_to_f16(max_scale / 63.0), f32_to_f16(max_min / 63.0));
    o[..2].copy_from_slice(&d.to_le_bytes());
    o[2..4].copy_from_slice(&dmin.to_le_bytes());
    for j in 0..8 {
        let ls = (nearest_int(inv_scale * scales[j]) as u8).min(63);
        let lm = (nearest_int(inv_min * mins[j]) as u8).min(63);
        let sc = &mut o[4..16];
        if j < 4 {
            sc[j] = ls;
            sc[j + 4] = lm;
        } else {
            sc[j + 4] = (ls & 0xF) | ((lm & 0xF) << 4);
            sc[j - 4] |= (ls >> 4) << 6;
            sc[j] |= (lm >> 4) << 6;
        }
        let d = f16_to_f32(d) * ls as f32;
        if d != 0.0 {
            let dm = f16_to_f32(dmin) * lm as f32;
            for i in 32 * j..32 * j + 32 {
                l[i] = nearest_int((x[i] + dm) / d).clamp(0, nmax) as u8;
            }
        }
    }
    let ql = if five { 48 } else { 16 };
    for g in 0..4 {
        for i in 0..32 {
            let (a, b) = (l[64 * g + i], l[64 * g + 32 + i]);
            o[ql + 32 * g + i] = (a & 15) | ((b & 15) << 4);
            if five {
                o[16 + i] |= ((a >> 4) << (2 * g)) | ((b >> 4) << (2 * g + 1));
            }
        }
    }
}

/// make_qx_quants with weights x^2 on 16 numbers, codes -32..=31: the scale (Q6_K takes the codes again from it).
fn fit_sym(x: &[f32]) -> f32 {
    let (mut max, mut amax) = (0.0f32, 0.0f32);
    for &v in x {
        if v.abs() > amax {
            (amax, max) = (v.abs(), v);
        }
    }
    if amax < 1e-15 {
        return 0.0;
    }
    let sums = |iscale: f32| {
        let (mut slx, mut sl2) = (0.0f32, 0.0f32);
        for &v in x {
            let l = nearest_int(iscale * v).clamp(-32, 31) as f32;
            let w = v * v;
            slx += w * v * l;
            sl2 += w * l * l;
        }
        (slx, sl2)
    };
    let (slx, sl2) = sums(-32.0 / max);
    let mut scale = if sl2 != 0.0 { slx / sl2 } else { 0.0 };
    let mut best = scale * slx;
    for is in (-9..=9).filter(|&i| i != 0) {
        let (slx, sl2) = sums(-(32.0 + 0.1 * is as f32) / max);
        if sl2 > 0.0 && slx * slx > best * sl2 {
            scale = slx / sl2;
            best = scale * slx;
        }
    }
    scale
}

/// One Q6_K block from 256 numbers.
fn q6k(x: &[f32], o: &mut [u8]) {
    let scales: [f32; 16] = std::array::from_fn(|i| fit_sym(&x[16 * i..16 * i + 16]));
    let (mut max, mut amax) = (0.0f32, 0.0f32);
    for &s in &scales {
        if s.abs() > amax {
            (amax, max) = (s.abs(), s);
        }
    }
    o.fill(0);
    if amax < 1e-15 {
        return;
    }
    let iscale = -128.0 / max;
    let d = f32_to_f16(1.0 / iscale);
    o[208..210].copy_from_slice(&d.to_le_bytes());
    let mut l = [0u8; QK];
    for j in 0..16 {
        let s = nearest_int(iscale * scales[j]).min(127) as i8;
        o[192 + j] = s as u8;
        let d = f16_to_f32(d) * s as f32;
        for i in 16 * j..16 * j + 16 {
            // (a sub-block whose scale rounds to 0 is 0 whatever its codes)
            l[i] = if d == 0.0 { 32 } else { (nearest_int(x[i] / d).clamp(-32, 31) + 32) as u8 };
        }
    }
    for n in 0..2 {
        for i in 0..32 {
            let q: [u8; 4] = std::array::from_fn(|k| l[128 * n + 32 * k + i]);
            o[64 * n + i] = (q[0] & 15) | ((q[2] & 15) << 4);
            o[64 * n + 32 + i] = (q[1] & 15) | ((q[3] & 15) << 4);
            o[128 + 32 * n + i] = (q[0] >> 4) | ((q[1] >> 4) << 2) | ((q[2] >> 4) << 4) | ((q[3] >> 4) << 6);
        }
    }
}

/// One IQ4_NL block from 32 numbers (quantize_iq4_nl's 7 trial scales a side, weights x^2).
fn iq4nl(x: &[f32], o: &mut [u8]) {
    let lv: [f32; 16] = crate::mix::KVALUES_IQ4NL.map(|v| v as f32);
    let mid: [f32; 15] = std::array::from_fn(|k| 0.5 * (lv[k] + lv[k + 1]));
    let index = |v: f32| mid.iter().filter(|&&m| v >= m).count();
    let (mut max, mut amax) = (0.0f32, 0.0f32);
    for &v in x {
        if v.abs() > amax {
            (amax, max) = (v.abs(), v);
        }
    }
    let mut scale = 0.0f32;
    if amax >= 1e-15 {
        let sums = |id: f32| {
            let (mut sqx, mut sq2) = (0.0f32, 0.0f32);
            for &v in x {
                let (w, q) = (v * v, lv[index(id * v)]);
                sqx += w * q * v;
                sq2 += w * q * q;
            }
            (sqx, sq2)
        };
        let (sqx, sq2) = sums(1.0 / (-max / lv[0]));
        scale = if sq2 > 0.0 { sqx / sq2 } else { 0.0 };
        let mut best = scale * sqx;
        for t in -7..=7 {
            let (sqx, sq2) = sums((t as f32 + lv[0]) / max);
            if sq2 > 0.0 && sqx * sqx > best * sq2 {
                scale = sqx / sq2;
                best = scale * sqx;
            }
        }
    }
    let id = if scale != 0.0 { 1.0 / scale } else { 0.0 };
    o[..2].copy_from_slice(&f32_to_f16(scale).to_le_bytes());
    for j in 0..16 {
        o[2 + j] = (index(id * x[j]) | (index(id * x[j + 16]) << 4)) as u8;
    }
}

/// One Q8_0 block from 32 numbers.
fn q8_0(x: &[f32], o: &mut [u8]) {
    let d = x.iter().fold(0.0f32, |a, v| a.max(v.abs())) / 127.0;
    let id = if d != 0.0 { 1.0 / d } else { 0.0 };
    o[..2].copy_from_slice(&f32_to_f16(d).to_le_bytes());
    for (o, v) in o[2..].iter_mut().zip(x) {
        *o = (v * id).round() as i32 as i8 as u8;
    }
}

/// Whether encode writes this type.
pub fn takes(ty: u32) -> bool {
    matches!(ty, 8 | 12 | 13 | 14 | 20)
}

/// The numbers x as blocks of ggml type `ty` (Q8_0, Q4_K, Q5_K, Q6_K or IQ4_NL; x whole blocks long).
pub fn encode(ty: u32, x: &[f32], out: &mut [u8]) {
    let (bs, qk) = crate::dequant::block_geometry(ty).filter(|_| takes(ty)).expect("a type encode writes");
    assert!(x.len().is_multiple_of(qk) && out.len() == x.len() / qk * bs);
    for (x, o) in x.chunks_exact(qk).zip(out.chunks_exact_mut(bs)) {
        match ty {
            8 => q8_0(x, o),
            14 => q6k(x, o),
            20 => iq4nl(x, o),
            _ => q45k(ty == 13, x, o),
        }
    }
}

#[cfg(test)]
mod tests {
    /// On numbers spread like weights, with some outliers and offsets, more bits always come closer, and each type's
    /// relative rms error is what its bits allow.
    #[test]
    fn more_bits_come_closer() {
        let mut s = 0x9e37_79b9_7f4a_7c15u64;
        let mut u = || {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            (s >> 40) as f32 / (1u64 << 24) as f32
        };
        let x: Vec<f32> = (0..256 * 64)
            .map(|i| (u() - u()) * u() * if i % 97 == 0 { 0.3 } else { 0.05 } + if i % 512 < 32 { 0.02 } else { 0.0 })
            .collect();
        let rms = (x.iter().map(|v| (v * v) as f64).sum::<f64>() / x.len() as f64).sqrt();
        let err = |ty: u32| {
            let (bs, qk) = crate::dequant::block_geometry(ty).unwrap();
            let mut b = vec![0u8; x.len() / qk * bs];
            super::encode(ty, &x, &mut b);
            let mut y = vec![0f32; x.len()];
            crate::ops::dequantize(ty, &b, &mut y);
            (x.iter().zip(&y).map(|(a, b)| ((a - b) * (a - b)) as f64).sum::<f64>() / x.len() as f64).sqrt() / rms
        };
        let e = [8, 14, 13, 12, 20].map(err);
        eprintln!("relative rms error, Q8_0 Q6_K Q5_K Q4_K IQ4_NL: {e:.5?}");
        assert!(e[0] < e[1] && e[1] < e[2] && e[2] < e[3], "{e:?}");
        assert!(e[0] < 0.02 && e[3] < 0.15 && e[4] < 0.2, "{e:?}");
    }

    /// A block of zeros comes back as zeros in every type.
    #[test]
    fn zeros_stay_zeros() {
        for ty in [8u32, 12, 13, 14, 20] {
            let (bs, qk) = crate::dequant::block_geometry(ty).unwrap();
            let mut b = vec![0xffu8; 256 / qk * bs];
            super::encode(ty, &[0.0; 256], &mut b);
            let mut y = vec![1f32; 256];
            crate::ops::dequantize(ty, &b, &mut y);
            assert!(y.iter().all(|&v| v == 0.0), "type {ty}");
        }
    }
}
