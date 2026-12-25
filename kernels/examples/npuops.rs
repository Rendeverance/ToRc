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
                ggml::I32 => (0..bytes / 4).flat_map(|i| (i as i32).to_le_bytes()).collect(),
                ggml::F32 => (0..bytes / 4).flat_map(|_| 0.01f32.to_le_bytes()).collect(),
                _ => vec![0u8; bytes],
            };
            (f.ggml_backend_tensor_set)(t, data.as_ptr().cast(), 0, bytes);
        }
        let rc = (f.ggml_backend_graph_compute)(g.be, graph);
        assert_eq!(rc, 0, "compute failed");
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
