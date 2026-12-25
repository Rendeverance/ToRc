// Dev harness: the routed experts' many-token SMMLA kernels at the expert shapes of Qwen4-35B-A3B: down (2048 rows x
// 512 columns, 2 blocks a row) and gate / up (512 rows x 2048 columns, 8 blocks a row), in the grid types the GSQ-RCO
// file mixes from layer to layer (gemm_iqg), as the laid-out K-quants (gemm_q45k_lay, gemm_q6_lay, gemm_q3_lay) and IQ3
// nibble copies, as IQ4_NL (as it stands by SMMLA and by its dot rows, and laid out) and as laid-out Q4_0 and Q8_0
// (gemm_q4x4, gemm_x4), for a range of token counts. Not part of the shipped surface.
//
//     cargo run --release -p torc-kernels --example iqgbench [seconds a rate] [threads] [tokens,tokens,..] [name part]
//
// The work is dealt as the expert step deals it: tasks of 16 rows from a shared counter, over many matrices that do not
// fit the caches ("RAM") or 4 of them over and over ("cache"). Each thread is pinned to its core and has touched its
// own output and made an untimed pass before the clock starts, and the timed passes run on without a join between them,
// so starting threads, first page touches and joins are not in the figure. "p16" gives the kernel at most 16 pairs of
// vectors (32 tokens) a call.
//
// The weights are random bytes with a small f16 scale in each block (any bytes are valid grid indices, signs and
// scales); the vectors are random rows quantised to Q8_K as the model does. Prints GMAC/s (rows x cols x tokens).

#[cfg(target_arch = "aarch64")]
mod bench {
    use kernels::neon::{self, Packed, PackedK, PackedQ6};
    use std::sync::Barrier;
    use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
    use std::time::Instant;

    /// rows of a task, as the expert step cuts them
    const RC: usize = 16;

    /// Which kernel reads the matrices: the type's own (IQ4_NL: from 4 vectors by SMMLA, 1-3 by its dot rows), its dot
    /// rows at any count, or the one over the 4-row layout.
    #[derive(Clone, Copy, PartialEq)]
    pub enum How {
        Own,
        Dot,
        Laid,
    }

    /// The matrices of one type and shape, one after another.
    pub struct Mats {
        pub name: String,
        pub how: How,
        pub ty: u32,
        pub rows: usize,
        pub nb: usize,
        /// bytes of 4 rows (laid out: of a quad)
        pub quad: usize,
        /// how many matrices w holds
        pub nm: usize,
        pub w: Vec<u8>,
    }

    /// The vectors, and packed for each kernel.
    pub struct Vecs {
        pub nv: usize,
        pub q: kernels::Q8,
        pub g: Vec<Packed>,
        pub q6: Vec<PackedQ6>,
        pub k: Vec<PackedK>,
    }

    fn pin(core: usize) {
        #[cfg(windows)]
        {
            unsafe extern "system" {
                fn SetThreadAffinityMask(h: *mut core::ffi::c_void, mask: usize) -> usize;
                fn GetCurrentThread() -> *mut core::ffi::c_void;
            }
            // SAFETY: the calling thread's own affinity
            let old = unsafe { SetThreadAffinityMask(GetCurrentThread(), 1usize << core) };
            assert!(old != 0, "cannot pin a thread to core {core}");
        }
        #[cfg(not(windows))]
        let _ = core;
    }

    /// Rows r0..r0 + RC of matrix m against the vectors, at most `cap` pairs a call, into y (nv x rows).
    fn task(ms: &Mats, vs: &Vecs, m: usize, r0: usize, cap: usize, y: &mut [f32]) {
        let (rows, nb, nv) = (ms.rows, ms.nb, vs.nv);
        assert!(m < ms.nm && r0 + RC <= rows && y.len() >= nv * rows);
        let at = (m * rows + r0) / 4 * ms.quad;
        let w = &ms.w[at..at + RC / 4 * ms.quad];
        for v0 in (0..nv).step_by(2 * cap) {
            let n = (nv - v0).min(2 * cap);
            // SAFETY: I8MM was checked in main; w holds RC rows, the packed entries from pair v0 / 2 hold n vectors of
            // nb blocks, and y has rows r0..r0 + RC of vectors v0..v0 + n
            unsafe {
                let out = y.as_mut_ptr().add(v0 * rows + r0);
                let k6 = &vs.q6[v0 / 2 * nb..];
                if ms.how == How::Own && matches!(ms.ty, 12 | 13) {
                    neon::gemm_q45k(ms.ty == 13, w, ms.quad / 4, RC, &vs.k[v0 / 2 * nb..], n, nb, out, rows);
                } else if ms.how == How::Own && ms.ty == 14 {
                    neon::gemm_q6k(w, ms.quad / 4, RC, k6, n, nb, out, rows);
                } else if matches!(ms.ty, 12 | 13) {
                    neon::gemm_q45k_lay(ms.ty == 13, w, RC, &vs.k[v0 / 2 * nb..], n, nb, out, rows);
                } else if ms.ty == 14 {
                    neon::gemm_q6_lay(w, RC, k6, n, nb, out, rows);
                } else if ms.ty == 11 {
                    neon::gemm_q3_lay(w, RC, k6, n, nb, out, rows);
                } else if ms.ty == 21 && ms.how == How::Laid {
                    neon::gemm_iq3s_lay(w, RC, k6, n, nb, out, rows);
                } else if ms.ty == 18 && ms.how == How::Laid {
                    neon::gemm_iq3xxs_lay(w, RC, k6, n, nb, out, rows);
                } else if ms.ty == 2 {
                    neon::gemm_q4x4(w, RC, &vs.g[v0 / 2 * nb * 8..], n, nb, out, rows);
                } else if ms.how == How::Own && matches!(ms.ty, 3 | 7 | 8 | 39) {
                    let (rb, pk) = (ms.quad / 4, &vs.g[v0 / 2 * nb * 8..]);
                    match ms.ty {
                        3 => neon::gemm_mmla_packed::<neon::Q41>(w, rb, RC, pk, n, nb, out, rows),
                        7 => neon::gemm_mmla_packed::<neon::Q51>(w, rb, RC, pk, n, nb, out, rows),
                        8 => neon::gemm_mmla_packed::<neon::Q80>(w, rb, RC, pk, n, nb, out, rows),
                        _ => neon::gemm_mmla_packed::<neon::MXFP4>(w, rb, RC, pk, n, nb, out, rows),
                    }
                } else if ms.ty == 8 {
                    neon::gemm_x4::<neon::Q8x4>(w, RC, &vs.g[v0 / 2 * nb * 8..], n, nb, out, rows);
                } else if ms.ty == 20 {
                    let (x, pk) = (&vs.q.g[v0 * nb..(v0 + n) * nb], &vs.g[v0 / 2 * nb * 8..]);
                    let rb = ms.quad / 4;
                    match ms.how {
                        How::Laid if n < 4 => neon::x4_matmul::<neon::IQ4NLx4>(w, RC, x, n, out, rows),
                        How::Laid => neon::gemm_x4::<neon::IQ4NLx4>(w, RC, pk, n, nb, out, rows),
                        // one vector as the model takes it: 2 rows a pass
                        _ if n == 1 => neon::iq4nl_dot_rows(w, rb, RC, x, std::slice::from_raw_parts_mut(out, RC)),
                        How::Own if n >= 4 => neon::gemm_mmla_packed::<neon::IQ4NL>(w, rb, RC, pk, n, nb, out, rows),
                        _ => neon::iq4nl_matmul(w, rb, RC, x, n, out, rows),
                    }
                } else {
                    neon::gemm_iqg(ms.ty, w, ms.quad / 4, RC, k6, n, nb, out, rows);
                }
            }
        }
    }

    /// GMAC/s of `threads` pinned threads over the first `mats` matrices, for about `secs`.
    pub fn rate(ms: &Mats, vs: &Vecs, mats: usize, threads: usize, cap: usize, secs: f64) -> f64 {
        let tasks = ms.nm * ms.rows / RC;
        // the passes to make, the shared task counter, and the start and the last finish in ns since t0
        let passes = AtomicUsize::new(1);
        let next = AtomicUsize::new(0);
        let (start, end) = (AtomicU64::new(0), AtomicU64::new(0));
        let gate = Barrier::new(threads);
        let t0 = Instant::now();
        let ns = || t0.elapsed().as_nanos() as u64;
        std::thread::scope(|s| {
            for th in 0..threads {
                let (passes, next, start, end, gate, ns) = (&passes, &next, &start, &end, &gate, &ns);
                s.spawn(move || {
                    pin(th);
                    let mut y = vec![1.0f32; vs.nv * ms.rows];
                    // round 0 warms up and sets the number of passes, round 1 is the timed one
                    for round in 0..2 {
                        if gate.wait().is_leader() {
                            next.store(0, Ordering::SeqCst);
                            end.store(0, Ordering::SeqCst);
                            start.store(ns(), Ordering::SeqCst);
                        }
                        gate.wait();
                        let total = passes.load(Ordering::SeqCst) * tasks;
                        loop {
                            let t = next.fetch_add(1, Ordering::Relaxed);
                            if t >= total {
                                break;
                            }
                            let r = t % (ms.rows / RC);
                            task(ms, vs, t / (ms.rows / RC) % mats, r * RC, cap, &mut y);
                        }
                        end.fetch_max(ns(), Ordering::SeqCst);
                        if gate.wait().is_leader() && round == 0 {
                            let one = (end.load(Ordering::SeqCst) - start.load(Ordering::SeqCst)) as f64 / 1e9;
                            passes.store((secs / one).ceil().max(1.0) as usize, Ordering::SeqCst);
                        }
                        gate.wait();
                    }
                    std::hint::black_box(&y);
                });
            }
        });
        let took = (end.load(Ordering::SeqCst) - start.load(Ordering::SeqCst)) as f64 / 1e9;
        let macs = (passes.load(Ordering::SeqCst) * ms.nm * ms.rows * ms.nb * 256 * vs.nv) as f64;
        macs / took / 1e9
    }

    /// Whether the capped calls give the uncapped call's bits, over one matrix.
    pub fn same_bits(ms: &Mats, vs: &Vecs, cap: usize) -> bool {
        let one = |cap: usize| {
            let mut y = vec![0.0f32; vs.nv * ms.rows];
            for r0 in (0..ms.rows).step_by(RC) {
                task(ms, vs, 0, r0, cap, &mut y);
            }
            y.into_iter().map(f32::to_bits).collect::<Vec<u32>>()
        };
        one(cap) == one(usize::MAX / 4)
    }
}

#[cfg(target_arch = "aarch64")]
fn main() {
    use bench::{How, Mats, Vecs, rate, same_bits};
    use kernels::neon;
    if !std::arch::is_aarch64_feature_detected!("i8mm") {
        eprintln!("iqgbench: this CPU has no I8MM");
        return;
    }
    let arg = |i: usize| std::env::args().nth(i);
    let secs: f64 = arg(1).and_then(|s| s.parse().ok()).unwrap_or(1.0);
    let threads: usize = arg(2).and_then(|s| s.parse().ok()).unwrap_or(8);
    let toks: Vec<usize> = arg(3)
        .map(|s| s.split(',').filter_map(|v| v.parse().ok()).collect())
        .unwrap_or_else(|| vec![8, 16, 32, 64, 128, 256]);
    // only the rows whose name has this in it
    let only = arg(4).unwrap_or_default();
    let mut s = 0x2545_F491_4F6C_DD1Du64;
    let mut next = move || {
        s ^= s << 13;
        s ^= s >> 7;
        s ^= s << 17;
        s
    };
    // well past the last cache of the machines this runs on
    const RAM: usize = 128 << 20;
    // (name, ggml type), each at both expert shapes: (name, rows, blocks a row)
    let types = [
        ("IQ3_S", 21u32),
        ("IQ2_S", 22),
        ("IQ2_XXS", 16),
        ("IQ2_XS", 17),
        ("IQ3_XXS", 18),
        ("IQ4_XS", 23),
        ("IQ3_S laid", 21),
        ("IQ3_XXS laid", 18),
        ("Q4_K", 12),
        ("Q5_K", 13),
        ("Q6_K", 14),
        ("Q4_K laid", 12),
        ("Q5_K laid", 13),
        ("Q6_K laid", 14),
        ("Q3_K laid", 11),
        ("IQ4_NL", 20),
        ("IQ4_NL dot", 20),
        ("IQ4_NL laid", 20),
        ("Q4_0 laid", 2),
        ("Q8_0", 8),
        ("Q4_1", 3),
        ("Q5_1", 7),
        ("MXFP4", 39),
        ("Q8_0 laid", 8),
    ];
    let shapes = [("gate/up", 512usize, 8usize), ("down", 2048, 2)];
    let all = shapes.iter().flat_map(|s| types.iter().map(move |t| (format!("{} {}", s.0, t.0), t.1, s.1, s.2)));
    for (name, ty, rows, nb) in all.filter(|s| s.0.contains(&only)) {
        let (bb, bw) = kernels::dequant::block_geometry(ty).expect("a type with blocks");
        let rb = nb * 256 / bw * bb;
        let how = if name.ends_with("laid") {
            How::Laid
        } else if name.ends_with("dot") {
            How::Dot
        } else {
            How::Own
        };
        let quad = match ty {
            12 | 13 if how == How::Laid => nb * neon::q45k_lay_bytes(ty == 13),
            14 if how == How::Laid => nb * neon::Q6_LAY_BYTES,
            11 => nb * neon::Q3_LAY_BYTES,
            8 if how == How::Laid => nb * 8 * neon::Q8_LAY_GROUP,
            18 | 21 if how == How::Laid => 4 * nb * neon::IQ3S_LAY_BLOCK,
            _ => 4 * rb,
        };
        let nm = RAM.div_ceil(rows / 4 * quad);
        let mut w = vec![0u8; nm * rows / 4 * quad];
        // 4 rows of their own at a time (as different experts are), laid out where the type is
        let mut src = vec![0u8; 4 * rb];
        for out in w.chunks_exact_mut(quad) {
            for c in src.chunks_mut(8) {
                c.copy_from_slice(&next().to_le_bytes()[..c.len()]);
            }
            for blk in src.chunks_exact_mut(bb) {
                let d = match ty {
                    14 => 208,
                    11 => 108,
                    _ => 0,
                };
                blk[d..d + 2].copy_from_slice(&0x1c00u16.to_le_bytes()); // f16 0.0039: a typical block scale
                if ty == 39 {
                    blk[0] = 119; // the same as an E8M0 byte
                }
                if matches!(ty, 3 | 7 | 12 | 13) {
                    blk[2..4].copy_from_slice(&0x1800u16.to_le_bytes());
                }
            }
            match ty {
                12 | 13 if how == How::Laid => neon::q45k_lay4(ty == 13, &src, rb, nb, out),
                14 if how == How::Laid => neon::q6_lay4(&src, rb, nb, out),
                11 => neon::q3k_lay4(&src, rb, nb, out),
                8 if how == How::Laid => neon::q8_0_lay4(&src, rb, nb, out),
                21 if how == How::Laid => neon::iq3s_lay4(&src, rb, nb, out),
                18 if how == How::Laid => neon::iq3xxs_lay4(&src, rb, nb, out),
                2 | 20 if how == How::Laid => neon::q4_0_repack4(&src, rb, nb, out),
                _ => out.copy_from_slice(&src),
            }
        }
        let ms = Mats { name, how, ty, rows, nb, quad, nm, w };
        for &nv in &toks {
            let cols = nb * 256;
            let mut q = kernels::Q8::new(nv * nb);
            for v in 0..nv {
                let x: Vec<f32> = (0..cols).map(|_| (next() >> 40) as f32 / (1u64 << 24) as f32 * 2.0 - 1.0).collect();
                kernels::ops::q8k_quantize(&x, q.sub_mut(v * nb..(v + 1) * nb));
            }
            let mut vs = Vecs {
                nv,
                g: vec![neon::Packed::default(); neon::pack_len(nv, nb)],
                q6: vec![neon::PackedQ6::default(); neon::pack_q6_len(nv, nb)],
                k: vec![neon::PackedK::default(); neon::pack_k_len(nv, nb)],
                q,
            };
            neon::mmla_pack(&vs.q.g, nv, &mut vs.g);
            neon::pack_q6(&vs.q.k, nv, &mut vs.q6);
            neon::pack_k(&vs.q.k, nv, &mut vs.k);
            let all = usize::MAX / 4;
            let cache = 4.min(ms.nm);
            print!(
                "{:20} {nv:4} tokens: one core RAM {:6.1} cache {:6.1} | {threads} cores RAM {:6.1} cache {:6.1}",
                ms.name,
                rate(&ms, &vs, ms.nm, 1, all, secs),
                rate(&ms, &vs, cache, 1, all, secs),
                rate(&ms, &vs, ms.nm, threads, all, secs),
                rate(&ms, &vs, cache, threads, all, secs),
            );
            if nv > 32 {
                print!(" | p16 {threads} cores RAM {:6.1}", rate(&ms, &vs, ms.nm, threads, 16, secs));
                print!(" (same bits {})", same_bits(&ms, &vs, 16));
            }
            println!(" GMAC/s");
        }
    }
}

#[cfg(not(target_arch = "aarch64"))]
fn main() {
    eprintln!("iqgbench: aarch64 only");
}
