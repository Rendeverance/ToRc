//! npuops: which of a Qwen4 layer's ops the Hexagon backend (GenieX's ggml, HTP0) takes, and how long one call of each
//! takes. It changes nothing in the engine.
//!
//! npuops <case> [rows] [cached rows]   (one case a process, so a ggml shape check that stops the process names it)
//! cases: conv gdn attn hcpre hcpost rope softplus sigmoid silu concat transpose rmsnorm mm
//! Windows only (the extra ops are looked up in ggml-base.dll by name). Needs TORC_NPU=1 and TORC_NPU_DIR.
//! Inputs are filled with small values (f32 0.01, f16 0, positions 0..rows), so times are of real arithmetic.

#[cfg(not(windows))]
fn main() {
    eprintln!("npuops: Windows only");
}

#[cfg(windows)]
fn main() {
    use kernels::ggml::{self, Ggml, T};
    use std::ffi::{CStr, CString, c_char, c_void};
    unsafe extern "system" {
        fn GetModuleHandleW(name: *const u16) -> *mut c_void;
        fn GetProcAddress(module: *mut c_void, name: *const c_char) -> *const c_void;
    }
    ggml::set_dsp_path();
    ggml::set_options();
    let args: Vec<String> = std::env::args().collect();
    let case = args.get(1).cloned().unwrap_or_else(|| "conv".into());
    let n: i64 = args.get(2).and_then(|s| s.parse().ok()).unwrap_or(512);
    let nkv: i64 = args.get(3).and_then(|s| s.parse().ok()).unwrap_or(4096);
    let g = Ggml::open().unwrap_or_else(|e| panic!("npu: {e}"));
    let base: Vec<u16> = "ggml-base.dll".encode_utf16().chain(Some(0)).collect();
    // SAFETY: a valid wide string; ggml-base.dll is loaded by Ggml::open
    let m = unsafe { GetModuleHandleW(base.as_ptr()) };
    assert!(!m.is_null(), "ggml-base.dll not loaded");
    let sym = |name: &str| -> *const c_void {
        let c = CString::new(name).unwrap();
        // SAFETY: a valid module handle and a NUL-terminated name
        let p = unsafe { GetProcAddress(m, c.as_ptr()) };
        assert!(!p.is_null(), "{name} missing");
        p
    };
    type Ctx = *mut c_void;
    let null: T = std::ptr::null_mut();
    let f = &g.f;
    let ctx = g.meta_ctx(256, true);
    // SAFETY (whole block): ggml calls on a metadata context with room for 256 tensors and a graph; each extra export
    // is transmuted to the signature ggml.h (GenieX 0.13, llama.cpp 56354d) declares for it
    unsafe {
        let new4: unsafe extern "C" fn(Ctx, i32, i64, i64, i64, i64) -> T =
            std::mem::transmute(sym("ggml_new_tensor_4d"));
        let un1 = |name: &str| -> unsafe extern "C" fn(Ctx, T) -> T { std::mem::transmute(sym(name)) };
        let mut leaves: Vec<(T, i32)> = Vec::new();
        let mut leaf = |ty: i32, ne: [i64; 4]| {
            let t = new4(ctx, ty, ne[0], ne[1], ne[2], ne[3]);
            leaves.push((t, ty));
            t
        };
        let f32 = ggml::F32;
        let out: T = match case.as_str() {
            "conv" => {
                let conv: unsafe extern "C" fn(Ctx, T, T) -> T = std::mem::transmute(sym("ggml_ssm_conv"));
                let sx = leaf(f32, [n + 3, 8192, 1, 1]);
                let c = leaf(f32, [4, 8192, 1, 1]);
                conv(ctx, sx, c)
            }
            "gdn" => {
                type Gdn = unsafe extern "C" fn(Ctx, T, T, T, T, T, T, T, T, T, T, bool) -> T;
                let gdn: Gdn = std::mem::transmute(sym("ggml_gated_delta_net_ext"));
                let q = leaf(f32, [128, 16, n, 1]);
                let k = leaf(f32, [128, 16, n, 1]);
                let v = leaf(f32, [128, 32, n, 1]);
                let gg = leaf(f32, [1, 32, n, 1]);
                let beta = leaf(f32, [1, 32, n, 1]);
                let s = leaf(f32, [128, 128, 32, 1]);
                gdn(ctx, q, k, v, gg, beta, s, null, null, null, null, false)
            }
            "attn" => {
                let q = leaf(f32, [256, n, 16, 1]);
                let k = leaf(ggml::F16, [256, nkv, 2, 1]);
                let v = leaf(ggml::F16, [256, nkv, 2, 1]);
                let mask = leaf(ggml::F16, [nkv, n, 1, 1]);
                (f.ggml_flash_attn_ext)(ctx, q, k, v, mask, 1.0 / 16.0, 0.0, 0.0)
            }
            "hcpre" => {
                let pre: unsafe extern "C" fn(Ctx, T, T, f32) -> T = std::mem::transmute(sym("ggml_dsv4_hc_pre_gated"));
                let st = leaf(f32, [2048, 4, n, 1]);
                let gt = leaf(f32, [2048, 4, n, 1]);
                pre(ctx, st, gt, 0.25)
            }
            "hcpost" => {
                let post: unsafe extern "C" fn(Ctx, T, T, T, T) -> T = std::mem::transmute(sym("ggml_dsv4_hc_post"));
                let x = leaf(f32, [2048, n, 1, 1]);
                let st = leaf(f32, [2048, 4, n, 1]);
                let gains = leaf(f32, [4, n, 1, 1]);
                post(ctx, x, st, gains, null)
            }
            "rope" => {
                let x = leaf(f32, [256, 16, n, 1]);
                let pos = leaf(ggml::I32, [n, 1, 1, 1]);
                (f.ggml_rope_ext)(ctx, x, pos, null, 64, ggml::ROPE_NEOX, 0, 1e7, 1.0, 0.0, 1.0, 32.0, 1.0)
            }
            "softplus" => un1("ggml_softplus")(ctx, leaf(f32, [32, n, 1, 1])),
            "sigmoid" => un1("ggml_sigmoid")(ctx, leaf(f32, [8192, n, 1, 1])),
            "silu" => un1("ggml_silu")(ctx, leaf(f32, [8192, n, 1, 1])),
            "concat" => {
                let cat: unsafe extern "C" fn(Ctx, T, T, i32) -> T = std::mem::transmute(sym("ggml_concat"));
                let a = leaf(f32, [3, 8192, 1, 1]);
                let b = leaf(f32, [n, 8192, 1, 1]);
                cat(ctx, a, b, 0)
            }
            "transpose" => {
                let x = leaf(f32, [8192, n, 1, 1]);
                (f.ggml_cont)(ctx, un1("ggml_transpose")(ctx, x))
            }
            "rmsnorm" => (f.ggml_rms_norm)(ctx, leaf(f32, [2048, 4, n, 1]), 1e-6),
            // one layer's routed experts: 256 of them, 8 a token, tokens spread evenly (Q4_K is ggml type 12)
            "mmid" => {
                let env = |k: &str, d: i32| std::env::var(k).ok().and_then(|s| s.parse().ok()).unwrap_or(d);
                // the weights in a buffer of their own, as the engine holds them (zeros)
                let wc = g.meta_ctx(4, false);
                let w = (f.ggml_new_tensor_3d)(wc, env("NPUOPS_WT", 12), 2048, 1024, 256);
                let wb = (f.ggml_backend_alloc_ctx_tensors_from_buft)(wc, g.buft);
                assert!(!wb.is_null(), "no memory for the experts");
                let zeros = vec![0u8; (f.ggml_nbytes)(w)];
                (f.ggml_backend_tensor_set)(w, zeros.as_ptr().cast(), 0, zeros.len());
                let x = leaf(env("NPUOPS_XT", f32), [2048, 1, n, 1]);
                let ids = leaf(ggml::I32, [8, n, 1, 1]);
                (f.ggml_mul_mat_id)(ctx, w, x, ids)
            }
            // QSA's mask of picked cells from each token's top pools, the two ways npu_hc.rs can build it
            // (NPUOPS_NEW=1: a mask of pools, repeated into cells; else cell by cell): 1024 pools of 4, 512 kept
            "mask" => {
                let (np, kp, top) = (nkv / 4, 4i64, 512i64);
                let cast: unsafe extern "C" fn(Ctx, T, i32) -> T = std::mem::transmute(sym("ggml_cast"));
                let fill: unsafe extern "C" fn(Ctx, T, f32) -> T = std::mem::transmute(sym("ggml_fill"));
                // NPUOPS_TOPK=1: the pools come from the backend's own top_k over scores, as in the engine
                let mut scores: T = null;
                let top_i = if std::env::var_os("NPUOPS_TOPK").is_some() {
                    let topk: unsafe extern "C" fn(Ctx, T, i32) -> T = std::mem::transmute(sym("ggml_top_k"));
                    scores = leaf(f32, [np, n, 1, 1]);
                    topk(ctx, scores, top as i32)
                } else {
                    leaf(ggml::I32, [top, n, 1, 1])
                };
                if std::env::var_os("NPUOPS_NEW").is_some_and(|v| v == "5") {
                    // as 4, with each step in the form that was cheap in the engine's own profile: one score a token
                    // gathered, the threshold repeated along the pools, a plain subtraction, the cells by concat
                    assert!(!scores.is_null(), "NPUOPS_NEW=5 needs NPUOPS_TOPK=1");
                    type F2 = unsafe extern "C" fn(Ctx, T, T) -> T;
                    type F1 = unsafe extern "C" fn(Ctx, T) -> T;
                    let get: F2 = std::mem::transmute(sym("ggml_get_rows"));
                    let sub: F2 = std::mem::transmute(sym("ggml_sub"));
                    let step: F1 = std::mem::transmute(sym("ggml_step"));
                    let view2: unsafe extern "C" fn(Ctx, T, i64, i64, usize, usize) -> T =
                        std::mem::transmute(sym("ggml_view_2d"));
                    let concat: unsafe extern "C" fn(Ctx, T, T, i32) -> T = std::mem::transmute(sym("ggml_concat"));
                    let s3 = (f.ggml_reshape_3d)(ctx, scores, 1, np, n);
                    let last = view2(ctx, top_i, 1, n, 4 * top as usize, 4 * (top as usize - 1));
                    let thr = get(ctx, s3, last);
                    let thr = (f.ggml_repeat_4d)(ctx, thr, 1, np, n, 1);
                    let below = step(ctx, (f.ggml_scale)(ctx, sub(ctx, s3, thr), -1.0));
                    let pools = (f.ggml_scale)(ctx, below, -65504.0);
                    let two = concat(ctx, pools, pools, 0);
                    concat(ctx, two, two, 0)
                } else if std::env::var_os("NPUOPS_NEW").is_some_and(|v| v == "4") {
                    // by threshold (needs NPUOPS_TOPK): the token's last kept score, then every pool below it masked,
                    // and the pools' mask repeated over their kpool cells. No row is written
                    assert!(!scores.is_null(), "NPUOPS_NEW=4 needs NPUOPS_TOPK=1");
                    type F2 = unsafe extern "C" fn(Ctx, T, T) -> T;
                    type F1 = unsafe extern "C" fn(Ctx, T) -> T;
                    let get: F2 = std::mem::transmute(sym("ggml_get_rows"));
                    let sub: F2 = std::mem::transmute(sym("ggml_sub"));
                    let step: F1 = std::mem::transmute(sym("ggml_step"));
                    let s3 = (f.ggml_reshape_3d)(ctx, scores, 1, np, n);
                    let kept = get(ctx, s3, top_i);
                    let last =
                        std::env::var("NPUOPS_THR_AT").ok().and_then(|v| v.parse().ok()).unwrap_or(top as usize - 1);
                    let thr = (f.ggml_view_3d)(ctx, kept, 1, 1, n, 4, 4 * top as usize, 4 * last);
                    let below = step(ctx, (f.ggml_scale)(ctx, sub(ctx, s3, thr), -1.0));
                    let pools = (f.ggml_scale)(ctx, below, -65504.0);
                    (f.ggml_repeat_4d)(ctx, pools, kp, np, n, 1)
                } else if std::env::var_os("NPUOPS_NEW").is_some_and(|v| v == "3") {
                    // rows of kpool cells: a pool is one row of the mask, written whole
                    let all = fill(ctx, new4(ctx, f32, kp, np, n, 1), -65504.0);
                    let zeros = fill(ctx, new4(ctx, f32, kp, top, n, 1), 0.0);
                    (f.ggml_set_rows)(ctx, all, zeros, (f.ggml_reshape_3d)(ctx, top_i, top, n, 1))
                } else if std::env::var_os("NPUOPS_NEW").is_some() {
                    let all = fill(ctx, new4(ctx, f32, 1, np, n, 1), -65504.0);
                    let zeros = fill(ctx, new4(ctx, f32, 1, top, n, 1), 0.0);
                    let pools = (f.ggml_set_rows)(ctx, all, zeros, (f.ggml_reshape_3d)(ctx, top_i, top, n, 1));
                    let pools = (f.ggml_reshape_3d)(ctx, pools, 1, np, n);
                    if std::env::var_os("NPUOPS_NEW").is_some_and(|v| v == "2") {
                        // no repeat: the pools' mask added to a [cells, n] input, each pool over its kpool cells
                        // (the backend refuses a broadcast add of 2^23 cells or more: in pieces of pools then)
                        let qc = (f.ggml_reshape_3d)(ctx, leaf(f32, [np * kp, n, 1, 1]), kp, np, n);
                        let concat: unsafe extern "C" fn(Ctx, T, T, i32) -> T = std::mem::transmute(sym("ggml_concat"));
                        // pieces of whole tokens (each a plain slice of both operands), joined along the tokens
                        let piece = (((1i64 << 23) - 1) / (kp * np)).max(1);
                        let mut sum: T = null;
                        let mut a = 0;
                        while a < n {
                            let c = piece.min(n - a);
                            let (q4, p4) = ((kp * 4) as usize, 4usize);
                            let (qo, po) = (a as usize * q4 * np as usize, a as usize * p4 * np as usize);
                            let q = (f.ggml_view_3d)(ctx, qc, kp, np, c, q4, q4 * np as usize, qo);
                            let p = (f.ggml_view_3d)(ctx, pools, 1, np, c, p4, p4 * np as usize, po);
                            let s = (f.ggml_add)(ctx, q, p);
                            sum = if sum.is_null() { s } else { concat(ctx, sum, s, 2) };
                            a += c;
                        }
                        sum
                    } else {
                        (f.ggml_repeat_4d)(ctx, pools, kp, np, n, 1)
                    }
                } else {
                    let offs = leaf(f32, [kp, 1, 1, 1]);
                    let tf = (f.ggml_reshape_3d)(ctx, cast(ctx, top_i, f32), 1, top, n);
                    let tf = (f.ggml_scale)(ctx, (f.ggml_repeat_4d)(ctx, tf, kp, top, n, 1), kp as f32);
                    let cells = (f.ggml_add)(ctx, tf, offs);
                    let ci = cast(ctx, (f.ggml_reshape_2d)(ctx, cells, kp * top, n), ggml::I32);
                    let ci = (f.ggml_reshape_3d)(ctx, ci, kp * top, n, 1);
                    let all = fill(ctx, new4(ctx, f32, 1, np * kp, n, 1), -65504.0);
                    let zeros = fill(ctx, new4(ctx, f32, 1, kp * top, n, 1), 0.0);
                    (f.ggml_set_rows)(ctx, all, zeros, ci)
                }
            }
            "mm" => {
                let w = leaf(ggml::Q8_0, [2048, 8192, 1, 1]);
                (f.ggml_mul_mat)(ctx, w, leaf(f32, [2048, n, 1, 1]))
            }
            _ => panic!("unknown case {case}"),
        };
        let graph = (f.ggml_new_graph_custom)(ctx, 256, false);
        (f.ggml_build_forward_expand)(graph, out);
        let node: unsafe extern "C" fn(ggml::Graph, i32) -> T = std::mem::transmute(sym("ggml_graph_node"));
        let desc: unsafe extern "C" fn(T) -> *const c_char = std::mem::transmute(sym("ggml_op_desc"));
        let mut all = true;
        for i in 0..(f.ggml_graph_n_nodes)(graph) {
            let t = node(graph, i);
            let ok = (f.ggml_backend_supports_op)(g.be, t);
            all &= ok;
            println!("{case} rows {n}: node {i} {} supported: {ok}", CStr::from_ptr(desc(t)).to_string_lossy());
        }
        if !all {
            println!("{case} rows {n}: NOT all on the NPU, no timing");
            return;
        }
        let alloc = (f.ggml_gallocr_new)(g.buft);
        assert!((f.ggml_gallocr_alloc_graph)(alloc, graph), "no memory for the graph");
        for &(t, ty) in &leaves {
            let bytes = (f.ggml_nbytes)(t);
            let data: Vec<u8> = match ty {
                // token t's slot j keeps pool (3 j + 7 t) mod 1024: 512 different pools a token
                ggml::I32 if case == "mask" => {
                    let npu = nkv as usize / 4;
                    let pool = |i: usize| (((i % 512) * 3 + (i / 512) * 7) % 1024 % npu) as i32;
                    (0..bytes / 4).flat_map(|i| pool(i).to_le_bytes()).collect()
                }
                // the scores (1,024 pools a token): the kept pools score 2000 + pool, the others their own number
                ggml::F32 if case == "mask" && bytes > 16 => (0..bytes / 4)
                    .flat_map(|i| {
                        let (p, t) = (i % 1024, i / 1024);
                        let kept = ((p + 1024 * 8 - (t * 7) % 1024) % 1024) * 683 % 1024 < 512;
                        (if kept { 2000.0 + p as f32 } else { p as f32 }).to_le_bytes()
                    })
                    .collect(),
                ggml::F32 if case == "mask" => (0..bytes / 4).flat_map(|i| (i as f32).to_le_bytes()).collect(),
                ggml::I32 if case == "mmid" => (0..bytes / 4).flat_map(|i| ((i % 256) as i32).to_le_bytes()).collect(),
                ggml::I32 => (0..bytes / 4).flat_map(|i| (i as i32).to_le_bytes()).collect(),
                ggml::F32 => (0..bytes / 4).flat_map(|_| 0.01f32.to_le_bytes()).collect(),
                _ => vec![0u8; bytes],
            };
            (f.ggml_backend_tensor_set)(t, data.as_ptr().cast(), 0, bytes);
        }
        let rc = (f.ggml_backend_graph_compute)(g.be, graph);
        assert_eq!(rc, 0, "compute failed");
        if case == "mask" {
            // the whole mask back, against the same pick made here
            let mut got = vec![0u8; (f.ggml_nbytes)(out)];
            (f.ggml_backend_tensor_get)(out, got.as_mut_ptr().cast(), 0, got.len());
            let got: Vec<f32> = got.chunks_exact(4).map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]])).collect();
            let (npu, cells) = (nkv as usize / 4, nkv as usize);
            let mut want = vec![-65504.0f32; cells * n as usize];
            for t in 0..n as usize {
                for j in 0..512 {
                    let pool = (j * 3 + t * 7) % 1024 % npu;
                    want[t * cells + pool * 4..][..4].fill(0.0);
                }
            }
            if std::env::var_os("NPUOPS_NEW").is_some_and(|v| v == "2") {
                for (i, w) in want.iter_mut().enumerate() {
                    let (p, t) = (i % 1024, i / 1024);
                    let kept = ((p + 1024 * 8 - (t * 7) % 1024) % 1024) * 683 % 1024 < 512;
                    *w += if kept { 2000.0 + p as f32 } else { p as f32 };
                }
            }
            let bad = got.iter().zip(&want).filter(|(a, b)| a != b).count();
            println!("mask rows {n}: {} cells, {bad} differ from the pick made on the CPU", got.len());
        }
        let mut best = f64::MAX;
        let mut sum = 0.0;
        const RUNS: usize = 10;
        for _ in 0..RUNS {
            let t0 = std::time::Instant::now();
            (f.ggml_backend_graph_compute)(g.be, graph);
            let ms = t0.elapsed().as_secs_f64() * 1e3;
            best = best.min(ms);
            sum += ms;
        }
        let first = {
            let mut v = vec![0u8; 16.min((f.ggml_nbytes)(out))];
            (f.ggml_backend_tensor_get)(out, v.as_mut_ptr().cast(), 0, v.len());
            f32::from_le_bytes([v[0], v[1], v[2], v[3]])
        };
        println!(
            "{case} rows {n} cached {nkv}: best {best:.3} ms, mean {:.3} ms of {RUNS}; {:.4} ms a row; out[0] {first}",
            sum / RUNS as f64,
            best / n as f64
        );
        (f.ggml_gallocr_free)(alloc);
        (f.ggml_free)(ctx);
    }
}
