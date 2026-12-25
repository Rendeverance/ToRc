// Dev harness: the many-token kernels of x86-64 with VNNI at the expert shapes of Qwen3.6-35B-A3B: gate / up (512 rows
// x 2048 columns, 8 blocks a row) and down (2048 x 512, 2 blocks a row), for every weight type the experts come in.
// iqgbench.rs is the same for ARM. Not part of the shipped surface.
//
//     cargo run --release -p torc-kernels --example x86bench [seconds a rate] [threads] [tokens,tokens,..] [name part]
//         [kernels, of row,lanes8,lanes16] [ram | cache]
//
// row is x86mm::matmul (a row at a time), lanes8 the kernels with 8 rows in the lanes (x86_gemm, q45k_gemm8, q6k_gemm8,
// iq_gemm8), lanes16 those with 16 (x86_512). A task is 64 rows against all the tokens, as the expert step deals them,
// taken from a counter all threads share, over many matrices that do not fit the caches (ram) or four of them over and
// over (cache). With 8 threads each has a core to itself. The kernels take turns, a b b a, twice over; the figure is
// the median rate in GMAC/s (rows x columns x tokens) and the lowest and highest are behind it.
//
// The weights are random bytes with a small scale in each block (any bytes are valid grid indices, signs and scales).

#[cfg(all(target_arch = "x86_64", target_feature = "avx2", target_feature = "fma", target_feature = "f16c"))]
mod bench {
    use kernels::{x86, x86_512, x86_gemm, x86mm};
    use std::sync::Barrier;
    use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
    use std::time::{Duration, Instant};

    /// rows of a task, as the expert step cuts them (moe.rs ROWS)
    const RC: usize = 64;

    #[derive(Clone, Copy, PartialEq, Debug)]
    pub enum How {
        Row,
        Lanes8,
        Lanes16,
    }

    pub struct Mats {
        pub ty: u32,
        pub rows: usize,
        pub nb: usize,
        /// a row's bytes
        pub rb: usize,
        /// how many matrices w holds
        pub nm: usize,
        pub w: Vec<u8>,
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

    /// Rows r0..r0 + RC of matrix m against the nv vectors q, into y (nv x RC).
    fn task(how: How, ms: &Mats, q: &kernels::Q8, nv: usize, m: usize, r0: usize, y: &mut [f32]) {
        assert!(m < ms.nm && r0 + RC <= ms.rows && y.len() >= nv * RC);
        let at = (m * ms.rows + r0) * ms.rb;
        let w = &ms.w[at..at + RC * ms.rb];
        let (rb, x, y) = (ms.rb, q.view(), y.as_mut_ptr());
        // SAFETY: main asks for the kernels the CPU has; w holds RC rows and y nv x RC
        unsafe {
            match (how, ms.ty) {
                (How::Row, 2) => x86::q4_0_dot_multi(w, rb, RC, x.g, nv, y, RC),
                (How::Row, t) => x86mm::matmul(t, w, rb, RC, x, nv, y, RC),
                (How::Lanes16, t) if x86_512::pos_block_bytes(t) > 0 => {
                    x86_512::pos_gemm16(t, w, rb, RC, x.g, nv, y, RC)
                }
                (How::Lanes16, t) => x86_512::k_gemm16(t, w, rb, RC, x.k, nv, y, RC),
                (_, 2) => x86_gemm::gemm_q4_0(w, rb, RC, x.g, nv, y, RC),
                (_, 3) => x86_gemm::gemm_q4_1(w, rb, RC, x.g, nv, y, RC),
                (_, 6) => x86_gemm::gemm_q5_0(w, rb, RC, x.g, nv, y, RC),
                (_, 7) => x86_gemm::gemm_q5_1(w, rb, RC, x.g, nv, y, RC),
                (_, 8) => x86_gemm::gemm_q8_0(w, rb, RC, x.g, nv, y, RC),
                (_, 20) => x86_gemm::gemm_iq4_nl(w, rb, RC, x.g, nv, y, RC),
                (_, 39) => x86_gemm::gemm_mxfp4(w, rb, RC, x.g, nv, y, RC),
                (_, 12 | 13) => x86::q45k_gemm8(ms.ty == 13, w, rb, RC, x.k, nv, y, RC),
                (_, 14) => x86::q6k_gemm8(w, rb, RC, x.k, nv, y, RC),
                (_, t) => x86mm::iq_gemm8(t, w, rb, RC, x.k, nv, y, RC),
            }
        }
    }

    /// GMAC/s of `threads` pinned threads over the first `mats` matrices for `secs`, after a tenth of that untimed.
    pub fn rate(how: How, ms: &Mats, q: &kernels::Q8, nv: usize, mats: usize, threads: usize, secs: f64) -> f64 {
        let (next, done) = (AtomicUsize::new(0), AtomicU64::new(0));
        let gate = Barrier::new(threads);
        let per = ms.rows / RC;
        std::thread::scope(|s| {
            for th in 0..threads {
                let (next, done, gate) = (&next, &done, &gate);
                s.spawn(move || {
                    pin(if threads <= 8 { 2 * th } else { th });
                    let mut y = vec![1.0f32; nv * RC];
                    gate.wait();
                    let t0 = Instant::now();
                    let (from, to) = (Duration::from_secs_f64(secs * 0.1), Duration::from_secs_f64(secs * 1.1));
                    let mut n = 0u64;
                    loop {
                        let t = next.fetch_add(1, Ordering::Relaxed);
                        task(how, ms, q, nv, t / per % mats, t % per * RC, &mut y);
                        let now = t0.elapsed();
                        if now >= to {
                            break;
                        }
                        n += (now >= from) as u64;
                    }
                    std::hint::black_box(&y);
                    done.fetch_add(n, Ordering::SeqCst);
                });
            }
        });
        (done.load(Ordering::SeqCst) as usize * RC * ms.nb * 256 * nv) as f64 / secs / 1e9
    }
}

#[cfg(all(target_arch = "x86_64", target_feature = "avx2", target_feature = "fma", target_feature = "f16c"))]
fn main() {
    use bench::{How, Mats, rate};
    let arg = |i: usize| std::env::args().nth(i);
    let secs: f64 = arg(1).and_then(|s| s.parse().ok()).unwrap_or(0.3);
    let threads: usize = arg(2).and_then(|s| s.parse().ok()).unwrap_or(8);
    let toks: Vec<usize> =
        arg(3).map(|s| s.split(',').filter_map(|v| v.parse().ok()).collect()).unwrap_or_else(|| vec![4, 8, 16, 32, 64]);
    let only = arg(4).unwrap_or_default();
    let hows: Vec<How> = arg(5)
        .unwrap_or_else(|| "lanes8,lanes16".into())
        .split(',')
        .map(|h| match h {
            "row" => How::Row,
            "lanes8" => How::Lanes8,
            "lanes16" => How::Lanes16,
            _ => panic!("no kernel {h}"),
        })
        .filter(|&h| h == How::Row || kernels::x86mm::vnni() > 0 && (h == How::Lanes8 || kernels::x86_512::on()))
        .collect();
    let cache = arg(6).is_some_and(|s| s == "cache");
    let mut s = 0x2545_F491_4F6C_DD1Du64;
    let mut next = move || {
        s ^= s << 13;
        s ^= s >> 7;
        s ^= s << 17;
        s
    };
    // well past the last cache of the machines this runs on
    let ram: usize = if cache { 1 } else { 192 << 20 };
    println!("{secs} s a rate, {threads} threads, weights from {}, {hows:?}", if cache { "cache" } else { "RAM" });
    let types = [
        ("Q4_K", 12u32),
        ("Q5_K", 13),
        ("Q6_K", 14),
        ("Q3_K", 11),
        ("IQ2_XXS", 16),
        ("IQ2_XS", 17),
        ("IQ2_S", 22),
        ("IQ3_XXS", 18),
        ("IQ3_S", 21),
        ("IQ4_XS", 23),
        ("IQ1_M", 29),
        ("Q4_0", 2),
        ("Q8_0", 8),
        ("Q4_1", 3),
        ("Q5_0", 6),
        ("Q5_1", 7),
        ("IQ4_NL", 20),
        ("MXFP4", 39),
    ];
    let shapes = [("gate/up", 512usize, 8usize), ("down", 2048, 2)];
    let all = types.iter().flat_map(|t| shapes.iter().map(move |s| (format!("{} {}", t.0, s.0), t.1, s.1, s.2)));
    for (name, ty, rows, nb) in all.filter(|s| only.is_empty() || only.split(',').any(|o| s.0.starts_with(o))) {
        let (bb, bw) = kernels::dequant::block_geometry(ty).expect("a type with blocks");
        let rb = nb * 256 / bw * bb;
        let nm = ram.div_ceil(rows * rb).max(4);
        let mut w = vec![0u8; nm * rows * rb];
        for c in w.chunks_mut(8) {
            c.copy_from_slice(&next().to_le_bytes()[..c.len()]);
        }
        for blk in w.chunks_exact_mut(bb) {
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
        let ms = Mats { ty, rows, nb, rb, nm, w };
        for &nv in &toks {
            let mut q = kernels::Q8::new(nv * nb);
            for v in 0..nv {
                let x: Vec<f32> =
                    (0..nb * 256).map(|_| (next() >> 40) as f32 / (1u64 << 24) as f32 * 2.0 - 1.0).collect();
                kernels::ops::q8k_quantize(&x, q.sub_mut(v * nb..(v + 1) * nb));
            }
            let mut r: Vec<Vec<f64>> = vec![Vec::new(); hows.len()];
            for leg in 0..4 {
                for i in 0..hows.len() {
                    let i = if leg % 2 == 0 { i } else { hows.len() - 1 - i };
                    r[i].push(rate(hows[i], &ms, &q, nv, if cache { 4 } else { nm }, threads, secs));
                }
            }
            print!("{name:16} {nv:3} tokens:");
            let mut mid = Vec::new();
            for v in &mut r {
                v.sort_by(f64::total_cmp);
                mid.push((v[1] + v[2]) / 2.0);
                print!("  {:7.1} ({:.0}-{:.0})", mid[mid.len() - 1], v[0], v[3]);
            }
            println!("  last/first {:.2}", mid[mid.len() - 1] / mid[0]);
        }
    }
}

#[cfg(not(all(target_arch = "x86_64", target_feature = "avx2", target_feature = "fma", target_feature = "f16c")))]
fn main() {
    eprintln!("x86bench: x86-64 only (iqgbench has the ARM kernels)");
}
