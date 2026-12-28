//! npu_hc.rs - economy mode (TORC_ECONOMY=1): qwen4exp (Qwen4) layers run whole on the NPU, prompt and reply, so that
//! the CPU only looks up the token and n-gram rows and moves data.
//!
//! The layers a..b (TORC_ECONOMY_LAYERS=a-b, default all) and, with the last layer, the head are one ggml graph on
//! GenieX's HTP backend (kernels::ggml), built after llama.cpp's qwen4exp graph (MIT, ggml-org: src/models/qwen4exp.cpp
//! with delta-net-base.cpp and build_moe_ffn in llama-graph.cpp). The weights, the attention caches and the recurrent
//! states stay on the NPU; a call sends the streams in and reads them (or the logits) back. Past the positions the
//! indexer keeps, the graph makes QSA's pick itself. The products are the backend's 16-bit ones
//! (GGML_HEXAGON_MM_SELECT=2, kernels::ggml::set_options).
//!
//! What fits: a Snapdragon X1's NPU keeps about 15 GiB mapped for one process. A Qwen4 35B whose experts have less than
//! 3 bits runs whole there. At 4 bits it needs about 20 GiB: then a range of layers runs here and the CPU runs the
//! rest, or two machines run half each.
//!
//! Every product of a graph is checked (TORC_NPU_CHECK), as the overlap's layer graphs are (kernels: rec.rs, `right`),
//! but whole: it is made twice, and a graph with a product that differs is run again. The routed experts' products are
//! wrong in a row or two, which a sample of the rows would mostly miss. Running again needs what the graph read to be
//! there still, so the recurrent states have two sets: a block reads one and writes the other.
//!
//! Not bit-identical to the CPU path, so it is checked against it by tolerance (KL).

use crate::hparams::Hparams;
use crate::weights::Weights;
use format::meta::Meta;
use format::{BlockKind, Result, err};
use kernels::ggml::{self, Ctx, Ggml, T};
use std::sync::OnceLock;

/// The cache rows a graph attends to grow in steps of this many.
const SPAN: usize = 256;
const GRAPH_NODES: usize = 32768;
/// How often a graph is run before its products are given up on.
const TRIES: usize = 8;
/// QSA's masks in f32: 0 kept, -QSA_M dropped (f16's lowest, so the cast to the f16 mask keeps it finite).
const QSA_M: f32 = 65504.0;

/// The matrix types the HTP multiplies right: F32, F16, Q4_0, Q8_0, Q2_K to Q6_K, IQ2_XXS, IQ4_NL, BF16, MXFP4. A
/// matrix of another type is requantised at load.
fn dense_ok(ty: u32) -> bool {
    matches!(ty, 0 | 1 | 2 | 8 | 10 | 11 | 12 | 13 | 14 | 16 | 20 | 30 | 39)
}

/// The same for the routed experts' products.
fn expert_ok(ty: u32) -> bool {
    matches!(ty, 2 | 8 | 10 | 11 | 12 | 16 | 20 | 39)
}

/// What a type the HTP cannot run becomes: Q8_0 for the 5, 6 and 16 bit types, Q3_K for those of 2.6 bits and less,
/// whose models are chosen for their size, Q4_0 for the rest.
fn requant_to(ty: u32) -> u32 {
    match ty {
        1 | 6 | 7 | 13 | 14 | 30 => 8,
        17 | 19 | 22 | 29 => Q3_K,
        _ => 2,
    }
}

const Q3_K: u32 = 11;

/// Rows of type `from` as type `to` (requant_to), the rows in parallel.
fn requant(g: &Ggml, from: u32, data: &[u8], cols: usize, rows: usize, to: u32) -> Vec<u8> {
    use rayon::prelude::*;
    let Some(xe) = g.xe.as_ref().filter(|_| to == Q3_K) else {
        return crate::gemma::requant(from, data, cols, rows, to);
    };
    let (rb_in, rb) = (data.len() / rows, cols / kernels::QK * 110);
    let mut out = vec![0u8; rows * rb];
    out.par_chunks_mut(rb).zip(data.par_chunks(rb_in)).for_each(|(o, i)| {
        let mut x = vec![0f32; cols];
        kernels::ops::dequantize(from, i, &mut x);
        // SAFETY: one row of cols floats in, and its Q3_K bytes out (110 a block of 256)
        unsafe {
            (xe.ggml_quantize_chunk)(to as i32, x.as_ptr(), o.as_mut_ptr().cast(), 0, 1, cols as i64, std::ptr::null())
        };
    });
    out
}

static HELD: OnceLock<(usize, usize)> = OnceLock::new();

/// Called with a qwen4exp model's layers before its weights load: with TORC_ECONOMY=1, the ones the NPU will hold
/// (TORC_ECONOMY_LAYERS=a-b, default all). A range that is none of the model's is an error.
pub fn choose(n_layer: usize) -> Result<()> {
    if !crate::switches::on("TORC_ECONOMY") {
        return Ok(());
    }
    let r = match crate::switches::get("TORC_ECONOMY_LAYERS") {
        None => (0, n_layer),
        Some(v) => v
            .split_once('-')
            .and_then(|(a, b)| Some((a.trim().parse().ok()?, b.trim().parse().ok()?)))
            .filter(|&(a, b)| a < b && b <= n_layer)
            .ok_or_else(|| format::Error(format!("TORC_ECONOMY_LAYERS={v}: want a-b within 0-{n_layer}")))?,
    };
    let _ = HELD.set(r);
    Ok(())
}

/// The layers economy mode holds on the NPU, when it is on.
pub fn held() -> Option<(usize, usize)> {
    HELD.get().copied()
}

/// Whether economy mode holds layer l on the NPU.
pub fn holds(l: usize) -> bool {
    held().is_some_and(|(a, b)| (a..b).contains(&l))
}

/// Opts this process out of Windows' power throttling, which gives a mostly idle process low clocks: the host's side of
/// each NPU call is then many times slower.
fn no_throttling() {
    #[cfg(windows)]
    {
        #[repr(C)]
        struct State {
            version: u32,
            control: u32,
            state: u32,
        }
        #[allow(non_snake_case)]
        unsafe extern "system" {
            fn GetCurrentProcess() -> *mut std::ffi::c_void;
            fn SetProcessInformation(p: *mut std::ffi::c_void, class: i32, info: *const State, size: u32) -> i32;
        }
        // class 4 is ProcessPowerThrottling; control 1 is EXECUTION_SPEED, with state 0 for never
        let s = State { version: 1, control: 1, state: 0 };
        // SAFETY: a plain Win32 call on this process with a valid struct of the size given
        if unsafe { SetProcessInformation(GetCurrentProcess(), 4, &s, size_of::<State>() as u32) } == 0 {
            eprintln!("economy (npu): Windows' power throttling could not be turned off for this process");
        }
    }
}

fn cstr(s: &str) -> std::ffi::CString {
    std::ffi::CString::new(s).unwrap()
}

/// Numbers as their bytes.
fn raw<V: Copy>(v: &[V]) -> &[u8] {
    // SAFETY: only used on slices of plain numbers, which have no padding
    unsafe { std::slice::from_raw_parts(v.as_ptr().cast(), size_of_val(v)) }
}

/// A hyper-connection mixer's tensors.
struct NMix {
    norm: T,
    /// the down matrix's n_lo rows, then (with an inject) the inject's hc rows
    down: T,
    n_lo: i64,
    up: T,
    inject: bool,
}

struct NRec {
    /// attn_qkv's rows, then attn_gate's (z): one product
    qkvz: T,
    n_qkv: i64,
    /// ssm_alpha's rows, then ssm_beta's
    ab: T,
    a: T,
    dt: T,
    /// ssm_conv1d as the file holds it, [kern, channels]
    cw: T,
    norm: T,
    out: T,
    /// the last 3 positions' convolution inputs, [3, channels] (positions fastest, as ggml_ssm_conv reads them), two
    /// sets
    conv: [T; 2],
    /// [S, S, value heads], two sets
    state: [T; 2],
}

struct NAttn {
    q: T,
    k: T,
    v: T,
    q_norm: T,
    k_norm: T,
    o: T,
    kc: T,
    vc: T,
    /// the layer's indexer (QSA), when the file has one
    ix: Option<NIx>,
}

/// An attention layer's indexer, after attn.rs qsa_prepare_in: raw keys per position (f16-rounded, kept as f32), and
/// pooled keys per kpool positions (the members' mean, RMS-normed, rotated to the pool's first position, f16-rounded).
struct NIx {
    q: T,
    k: T,
    qn: T,
    kn: T,
    /// [dim, n_ctx]
    raw: T,
    /// [dim, pools + 1]: the last row takes the writes of a call's unused pool slots
    pk: T,
}

enum NMixer {
    Rec(NRec),
    Attn(NAttn),
    /// TORC_ECONOMY_CPU_ATTN: the attention runs on the CPU (its mixer, projections and cache there); the NPU's
    /// graph stops before the layer's token mixer and the next one starts at its experts
    Cpu,
}

/// One NPU call's stretch of the layers (indices into HcNpu::layers): from layer i0 (at its experts when `part1`, the
/// CPU having run its attention) up to, not including, layer i1; with `cpu` set, layer i1's attention runs on the CPU
/// next (its n-gram first here, when it is that layer). The last stretch has no `cpu` and carries the head.
#[derive(Clone, Copy)]
struct Seg {
    i0: usize,
    part1: bool,
    i1: usize,
    cpu: bool,
}

struct NLayer {
    l: usize,
    attn_mix: NMix,
    ffn_mix: NMix,
    mixer: NMixer,
    router: T,
    gate_up: T,
    down: T,
    /// the shared expert: its gate and up matrices stacked (one product), down, and its gate's [d_model, 1]
    shared: Option<[T; 3]>,
    /// the shared expert's width
    ff_sh: i64,
}

/// The n-gram layer's tensors (its table rows come from the CPU).
struct NPle {
    layer: usize,
    key: T,
    val: T,
    nkey: T,
    nq: T,
    nconv: T,
    taps: Vec<T>,
    dil: usize,
    /// the last (kern - 1) dil positions' normed values, [hc d_model, hist], two sets (as NRec's states)
    hist: [T; 2],
}

struct NHead {
    mix: NMix,
    out: T,
}

struct Part {
    ctx: Ctx,
    buf: ggml::Buffer,
}

/// What a weight tensor is filled from once its buffer exists.
enum Src {
    Bytes(Vec<u8>),
    /// file tensors, their rows stacked in order, and the type they are requantised to, if any
    File(Vec<String>, Option<u32>),
}

/// A product, by its layer (usize::MAX for the head's) and name.
type Product = (usize, &'static str);

struct Built {
    ctx: Ctx,
    graph: ggml::Graph,
    res: T,
    pos: T,
    kidx: T,
    mask: T,
    ple: T,
    oid: T,
    res_out: T,
    logits: T,
    /// the pools a call completes (with an indexer): their member cells, their rows in pk, their first positions
    newm: T,
    newr: T,
    newp: T,
    /// a QSA graph's masks in place of `mask` (f32, 0 or -65504): causal, the tail (each token's incomplete pool, or
    /// all its causal cells while it is within the budget), and each pool's visibility to each token
    qc: T,
    qt: T,
    pvis: T,
    /// the products made twice, with how far each of their rows is from the second time's (0 where they agree)
    twins: Vec<(Product, T)>,
}

/// A stretch's graphs for the last shape asked for (tokens, span, rows of logits), one for each state set read. They
/// have the same nodes, so one allocator gives them the same places.
struct Slot {
    alloc: ggml::Alloc,
    shape: (usize, usize, usize),
    g: [Option<Built>; 2],
}

pub struct HcNpu {
    g: Ggml,
    h: Hparams,
    pub l0: usize,
    pub l1: usize,
    layers: Vec<NLayer>,
    ple: Option<NPle>,
    head: Option<NHead>,
    n_expert: usize,
    n_used: usize,
    ff: usize,
    n_ctx: usize,
    block: usize,
    parts: Vec<Part>,
    /// the parts holding states (caches, recurrent states, the n-gram history), cleared at position 0
    state_parts: Vec<usize>,
    /// the calls a block takes: one stretch, or (TORC_ECONOMY_CPU_ATTN) one per stretch between attention layers
    segs: Vec<Seg>,
    slots: Vec<Slot>,
    /// the state set that holds the sequence (0 or 1); a block writes the other one, which then becomes it
    cur: usize,
    /// a speculative step (spec_begin): Some(whether a block has run in it). Its block leaves cur as it is
    spec: Option<bool>,
    has_attn: bool,
    /// the n-gram rows of the call in flight, n x d_model
    pub ple_rows: Vec<f32>,
    /// the calls so far, one token and blocks: (calls, tokens, seconds in the call), said at the end
    stat: [(u64, u64, f64); 2],
    /// the indexer's geometry (heads, dim, kpool, top pools), when the attention layers here have indexers
    ix: Option<(i64, i64, i64, i64)>,
    /// [kpool] f32: 0, 1, .. kpool - 1 (a pool's member offsets)
    offs: T,
    /// whether products are checked (TORC_NPU_CHECK=0: not), and the graphs run again
    check: bool,
    again: u64,
    /// whether the first graphs have run: they map the weights
    warmed: bool,
    /// ggml threw while a graph was started or run: the session is not used after that
    broken: Option<String>,
}

// SAFETY: one engine owns it and uses it from one thread at a time, and &mut self gives exclusion
unsafe impl Send for HcNpu {}

impl HcNpu {
    /// Uploads layers l0..l1 of the model in `w` (and the head when l1 is the last) to the NPU, with caches for n_ctx
    /// positions. `ple_layer` is the n-gram layer, when the model has one.
    pub fn load(
        w: &Weights,
        h: &Hparams,
        n_ctx: usize,
        (l0, l1): (usize, usize),
        ple_layer: Option<usize>,
    ) -> Result<HcNpu> {
        no_throttling();
        let ssm = h.ssm.clone().ok_or_else(|| format::Error("economy mode: no DeltaNet sizes".into()))?;
        let meta = Meta::parse(&w.file.metadata)?;
        // TORC_ECONOMY_CPU_ATTN=1: the attention layers' mixers on the CPU, everything else here, so the caches and
        // masks leave the NPU's window
        let cpu_attn = crate::switches::on("TORC_ECONOMY_CPU_ATTN");
        // the indexer's geometry (attn.rs load_indexer), when the attention layers here have indexers: past the
        // budget (top_k positions) the graph runs QSA's pick itself
        let any_attn = !cpu_attn && (l0..l1).any(|l| h.is_attention(l as u32));
        let ix_geo = match (l0..l1).find(|&l| h.is_attention(l as u32)).filter(|_| !cpu_attn) {
            Some(l) if w.tensor(&format!("blk.{l}.indexer.k_proj.weight")).is_some() => {
                let need = |k: &str| {
                    meta.arch_u32(k).map(|v| v as i64).ok_or_else(|| format::Error(format!("indexer: missing {k}")))
                };
                let (heads, dim, topk) = (
                    need("attention.indexer.head_count")?,
                    need("attention.indexer.key_length")?,
                    need("attention.indexer.top_k")?,
                );
                let kp = match meta.ints(&meta.arch_key("attention.compress_ratios")) {
                    Some(v) => v.iter().copied().filter(|&r| r > 0).max().unwrap_or(0) as i64,
                    None => meta.arch_u32("attention.compress_ratios").unwrap_or(0) as i64,
                };
                if heads == 0 || dim == 0 || dim % 2 != 0 || kp < 2 || topk % kp != 0 || h.n_rot as i64 > dim {
                    return err("economy mode: the indexer's geometry is inconsistent");
                }
                Some((heads, dim, kp, topk / kp))
            }
            _ => None,
        };
        if let Some(k) = meta.arch_u32("attention.indexer.top_k")
            && ix_geo.is_none()
            && any_attn
            && n_ctx > k as usize
        {
            return err(format!(
                "economy mode: without the indexer, attention is dense, which matches the model's QSA only up to {k} \
                 positions (asked for {n_ctx}); give a context of {k} or less"
            ));
        }
        let g = Ggml::open().map_err(format::Error)?;
        if g.xe.is_none() || g.x.as_ref().is_none_or(|x| x.hc_pre_gated.is_none() || x.hc_post.is_none()) {
            return err("economy mode: this GenieX's ggml lacks ops the graph needs (an older GenieX?)");
        }
        let t0 = std::time::Instant::now();
        let (dm, hc) = (h.d_model as usize, h.hc as usize);
        let d = dm * hc;
        let f = &g.f;
        let mut parts: Vec<Part> = Vec::new();
        let mut state_parts = Vec::new();
        let (mut wbytes, mut sbytes, mut requants) = (0usize, 0usize, 0usize);
        // a part: tensors made by `make` in a fresh context, and one buffer for them
        let mut part = |nt: usize, weights: bool, make: &mut dyn FnMut(Ctx) -> Result<()>| -> Result<usize> {
            let ctx = g.meta_ctx(nt, false);
            // SAFETY: ctx was made above and nothing else holds it
            let drop_ctx = || unsafe { (f.ggml_free)(ctx) };
            if let Err(e) = make(ctx) {
                drop_ctx();
                return Err(e);
            }
            // SAFETY: ctx holds only metadata tensors, and the buffer backs them all
            let alloc = || unsafe { (f.ggml_backend_alloc_ctx_tensors_from_buft)(ctx, g.buft) };
            let buf = match ggml::load_call("economy mode's memory was made", alloc) {
                Ok(b) if !b.is_null() => b,
                r => {
                    drop_ctx();
                    let why = r.err().unwrap_or_else(|| "refused".into());
                    return err(format!("economy mode: the NPU's memory: {why}"));
                }
            };
            // SAFETY: a buffer of this session
            unsafe {
                if weights {
                    (f.ggml_backend_buffer_set_usage)(buf, ggml::USAGE_WEIGHTS);
                } else {
                    (f.ggml_backend_buffer_clear)(buf, 0);
                }
            }
            parts.push(Part { ctx, buf });
            Ok(parts.len() - 1)
        };
        // a tensor's bytes, once its part exists; how many they are
        let set = |t: T, d: &[u8]| -> Result<usize> {
            // SAFETY: t was allocated in its part, and d holds its bytes (checked first)
            let r = ggml::load_call("a weight was uploaded", || unsafe {
                let fits = (f.ggml_nbytes)(t) == d.len();
                if fits {
                    (f.ggml_backend_tensor_set)(t, d.as_ptr().cast(), 0, d.len());
                }
                fits
            });
            match r {
                Ok(true) => Ok(d.len()),
                Ok(false) => err("economy mode: a tensor's size does not match its data"),
                Err(e) => err(format!("economy mode: a weight's upload: {e}")),
            }
        };
        let mut fill: Vec<(T, Src)> = Vec::new();
        // sets what `fill` holds
        let mut flush = |fill: &mut Vec<(T, Src)>| -> Result<()> {
            for (t, s) in fill.drain(..) {
                wbytes += match s {
                    Src::Bytes(b) => set(t, &b)?,
                    Src::File(names, None) if names.len() == 1 => set(t, w.need(&names[0])?.data)?,
                    Src::File(names, rq) => {
                        requants += usize::from(rq.is_some());
                        let mut out = Vec::new();
                        for n in &names {
                            let src = w.need(n)?;
                            match rq {
                                Some(to) if to != src.t.ty => {
                                    let (cols, rows) = src.shape();
                                    out.extend(requant(&g, src.t.ty, src.data, cols, rows, to));
                                }
                                _ => out.extend_from_slice(src.data),
                            }
                        }
                        set(t, &out)?
                    }
                };
            }
            Ok(())
        };
        // whether the NPU multiplies a 16-bit matrix of this shape with a single row: one generation takes a shape that
        // another refuses. Asked with a matrix in the NPU's memory, since where it lies is part of the answer
        let asked = std::cell::RefCell::new(std::collections::HashMap::new());
        let takes = |ty: u32, cols: usize, rows: usize| -> bool {
            let ask = || {
                let c = g.meta_ctx(4, false);
                // SAFETY: a context made here with room for these three, and a buffer for the one matrix in it
                unsafe {
                    let w = (f.ggml_new_tensor_2d)(c, ty as i32, cols as i64, rows as i64);
                    let buf = (f.ggml_backend_alloc_ctx_tensors_from_buft)(c, g.buft);
                    if !buf.is_null() {
                        (f.ggml_backend_buffer_set_usage)(buf, ggml::USAGE_WEIGHTS);
                    }
                    let x = (f.ggml_new_tensor_2d)(c, ggml::F32, cols as i64, 1);
                    let ok = !buf.is_null() && (f.ggml_backend_supports_op)(g.be, (f.ggml_mul_mat)(c, w, x));
                    if !buf.is_null() {
                        (f.ggml_backend_buffer_free)(buf);
                    }
                    (f.ggml_free)(c);
                    ok
                }
            };
            let ask = || ggml::load_call("the NPU was asked for a product", ask).unwrap_or(false);
            !matches!(ty, 1 | 30) || *asked.borrow_mut().entry((ty, cols, rows)).or_insert_with(ask)
        };
        // file matrices with the same row length stacked into one (their rows in order), so one product serves them
        // all: their type where the HTP runs it and they agree, else all requantised
        let mats = |c: Ctx, names: &[String], fill: &mut Vec<(T, Src)>| -> Result<T> {
            let ts = names.iter().map(|n| w.need(n)).collect::<Result<Vec<_>>>()?;
            let (cols, ty) = (ts[0].shape().0, ts[0].t.ty);
            if ts.iter().any(|t| t.shape().0 != cols) {
                return err(format!("economy mode: {names:?} have different row lengths"));
            }
            let rows: usize = ts.iter().map(|t| t.shape().1).sum();
            let (to, rq) = match (ts.iter().all(|t| t.t.ty == ty), dense_ok(ty) && takes(ty, cols, rows)) {
                (true, true) => (ty, None),
                (true, false) => (requant_to(ty), Some(requant_to(ty))),
                (false, _) => (8, Some(8)),
            };
            // SAFETY: c has room
            let x = unsafe { (f.ggml_new_tensor_2d)(c, to as i32, cols as i64, rows as i64) };
            fill.push((x, Src::File(names.to_vec(), rq)));
            Ok(x)
        };
        let mat = |c: Ctx, name: &str, fill: &mut Vec<(T, Src)>| -> Result<T> { mats(c, &[name.to_string()], fill) };
        // an F32 vector of the file's f32 (or bf16) values, as a [cols, rows] tensor
        let vecf = |c: Ctx, name: &str, cols: usize, rows: usize, fill: &mut Vec<(T, Src)>| -> Result<T> {
            let v = w.need(name)?.f32s()?;
            if v.len() != cols * rows {
                return err(format!("{name}: {} values, wanted {cols} x {rows}", v.len()));
            }
            // SAFETY: c has room
            let x = unsafe { (f.ggml_new_tensor_2d)(c, ggml::F32, cols as i64, rows as i64) };
            fill.push((x, Src::Bytes(raw(&v).to_vec())));
            Ok(x)
        };
        // a [kern, ch] convolution weight as kern F32 taps of ch values (tap k multiplies the input k - kern + 1 steps
        // back, in the padded order)
        let taps = |c: Ctx, name: &str, kern: usize, ch: usize, fill: &mut Vec<(T, Src)>| -> Result<Vec<T>> {
            let v = w.need(name)?.f32s()?;
            if v.len() != kern * ch {
                return err(format!("{name}: unexpected size"));
            }
            let one = |k: usize| {
                // SAFETY: c has room
                let x = unsafe { (f.ggml_new_tensor_1d)(c, ggml::F32, ch as i64) };
                let tap: Vec<f32> = (0..ch).map(|ci| v[ci * kern + k]).collect();
                fill.push((x, Src::Bytes(raw(&tap).to_vec())));
                x
            };
            Ok((0..kern).map(one).collect())
        };
        // a mixer: its down matrix with the inject's rows under it (one product for both, as llama.cpp's fused
        // hc_down_inject), the up matrix and the norm
        let hcmix = |c: Ctx, pre: &str, inject: bool, fill: &mut Vec<(T, Src)>| -> Result<NMix> {
            let down = format!("{pre}_down.weight");
            let n_lo = w.need(&down)?.shape().1 as i64;
            let srcs = if inject { vec![down, format!("{pre}_inject.weight")] } else { vec![down] };
            Ok(NMix {
                norm: vecf(c, &format!("{pre}_norm.weight"), dm, hc, fill)?,
                down: mats(c, &srcs, fill)?,
                n_lo,
                up: mat(c, &format!("{pre}_up.weight"), fill)?,
                inject,
            })
        };
        let group_of = |l: usize| -> Result<u32> {
            w.file
                .blocks
                .iter()
                .find(|b| b.layer == l as u32 && b.kind == BlockKind::Moe && b.experts.is_some())
                .and_then(|b| b.experts)
                .ok_or_else(|| format::Error(format!("layer {l}: no routed experts")))
        };
        let (mut n_expert, mut ff, mut as_other) = (0usize, 0usize, 0usize);
        let n_used = h.n_used as usize;
        let (sk, hk, hv) = (ssm.ds as usize, ssm.n_key_heads as usize, ssm.n_value_heads as usize);
        let conv_ch = 2 * sk * hk + sk * hv;
        let (hd, nkv) = (h.head_dim as usize, h.n_head_kv as usize);
        let mut lys = Vec::new();
        for l in l0..l1 {
            let name = |s: &str| format!("blk.{l}.{s}");
            let group = group_of(l)?;
            n_expert = w.layer_experts(group).n_expert as usize;
            let (_, pack) = w.expert(group, 0)?;
            let (pg, pu, pd) = (pack.gate.clone(), pack.up.clone(), pack.down.clone());
            if pg.ty != pu.ty || pg.rows != pu.rows || pd.cols != pg.rows {
                return err(format!("layer {l}: experts gate/up/down do not stack"));
            }
            ff = pg.rows as usize;
            let pick = |ty: u32| if expert_ok(ty) { ty } else { requant_to(ty) };
            let (gu_ty, dn_ty) = (pick(pg.ty), pick(pd.ty));
            as_other += usize::from((pg.ty, pd.ty) != (gu_ty, dn_ty));
            // the layer's weights, one buffer
            let mut made: Option<NLayer> = None;
            part(64, true, &mut |c| {
                let attn = h.is_attention(l as u32);
                let mixer = if attn && cpu_attn {
                    NMixer::Cpu
                } else if attn {
                    NMixer::Attn(NAttn {
                        q: mat(c, &name("attn_q.weight"), &mut fill)?,
                        k: mat(c, &name("attn_k.weight"), &mut fill)?,
                        v: mat(c, &name("attn_v.weight"), &mut fill)?,
                        q_norm: vecf(c, &name("attn_q_norm.weight"), hd, 1, &mut fill)?,
                        k_norm: vecf(c, &name("attn_k_norm.weight"), hd, 1, &mut fill)?,
                        o: mat(c, &name("attn_output.weight"), &mut fill)?,
                        kc: std::ptr::null_mut(),
                        vc: std::ptr::null_mut(),
                        ix: match ix_geo {
                            Some((_, dim, ..)) => Some(NIx {
                                q: mat(c, &name("indexer.q_proj.weight"), &mut fill)?,
                                k: mat(c, &name("indexer.k_proj.weight"), &mut fill)?,
                                qn: vecf(c, &name("indexer.q_norm.weight"), dim as usize, 1, &mut fill)?,
                                kn: vecf(c, &name("indexer.k_norm.weight"), dim as usize, 1, &mut fill)?,
                                raw: std::ptr::null_mut(),
                                pk: std::ptr::null_mut(),
                            }),
                            None => None,
                        },
                    })
                } else {
                    NMixer::Rec(NRec {
                        qkvz: mats(c, &[name("attn_qkv.weight"), name("attn_gate.weight")], &mut fill)?,
                        n_qkv: conv_ch as i64,
                        ab: mats(c, &[name("ssm_alpha.weight"), name("ssm_beta.weight")], &mut fill)?,
                        a: vecf(c, &name("ssm_a"), hv, 1, &mut fill)?,
                        dt: vecf(c, &name("ssm_dt.bias"), hv, 1, &mut fill)?,
                        cw: vecf(c, &name("ssm_conv1d.weight"), 4, conv_ch, &mut fill)?,
                        norm: vecf(c, &name("ssm_norm.weight"), sk, 1, &mut fill)?,
                        out: mat(c, &name("ssm_out.weight"), &mut fill)?,
                        conv: [std::ptr::null_mut(); 2],
                        state: [std::ptr::null_mut(); 2],
                    })
                };
                let shared = if w.tensor(&name("ffn_up_shexp.weight")).is_some() {
                    Some([
                        mats(c, &[name("ffn_gate_shexp.weight"), name("ffn_up_shexp.weight")], &mut fill)?,
                        mat(c, &name("ffn_down_shexp.weight"), &mut fill)?,
                        vecf(c, &name("ffn_gate_inp_shexp.weight"), dm, 1, &mut fill)?,
                    ])
                } else {
                    None
                };
                // SAFETY: c has room
                let (gate_up, down) = unsafe {
                    (
                        (f.ggml_new_tensor_3d)(c, gu_ty as i32, pg.cols as i64, 2 * ff as i64, n_expert as i64),
                        (f.ggml_new_tensor_3d)(c, dn_ty as i32, pd.cols as i64, pd.rows as i64, n_expert as i64),
                    )
                };
                made = Some(NLayer {
                    l,
                    attn_mix: hcmix(c, &name("hc_attn"), true, &mut fill)?,
                    ffn_mix: hcmix(c, &name("hc_ffn"), true, &mut fill)?,
                    mixer,
                    router: mat(c, &name("ffn_gate_inp.weight"), &mut fill)?,
                    gate_up,
                    down,
                    shared,
                    ff_sh: w.tensor(&name("ffn_gate_shexp.weight")).map_or(0, |t| t.shape().1 as i64),
                });
                Ok(())
            })?;
            let ly = made.unwrap();
            // the experts, stacked as llama.cpp holds them: gate then up rows per expert, and down
            let mut xb = [Vec::new(), Vec::new()];
            for e in 0..n_expert as u32 {
                let (slot, pk) = w.expert(group, e)?;
                for (p, ty, i) in [(&pk.gate, gu_ty, 0), (&pk.up, gu_ty, 0), (&pk.down, dn_ty, 1)] {
                    if p.ty == ty {
                        xb[i].extend_from_slice(p.of(slot));
                    } else {
                        xb[i].extend(requant(&g, p.ty, p.of(slot), p.cols as usize, p.rows as usize, ty));
                    }
                }
            }
            let [gu, dn] = xb;
            fill.push((ly.gate_up, Src::Bytes(gu)));
            fill.push((ly.down, Src::Bytes(dn)));
            flush(&mut fill)?;
            // the NPU has its own copy now
            w.drop_layer(l as u32, group);
            lys.push(ly);
        }
        // the states: each layer's cache or recurrent state, in one part
        let sp = part(6 * lys.len() + 4, false, &mut |c| {
            for ly in lys.iter_mut() {
                // SAFETY: c has room
                unsafe {
                    match &mut ly.mixer {
                        NMixer::Attn(a) => {
                            a.kc = (f.ggml_new_tensor_2d)(c, ggml::F16, (hd * nkv) as i64, n_ctx as i64);
                            a.vc = (f.ggml_new_tensor_2d)(c, ggml::F16, (hd * nkv) as i64, n_ctx as i64);
                            sbytes += 4 * hd * nkv * n_ctx;
                            if let (Some(ix), Some((_, dim, kp, _))) = (a.ix.as_mut(), ix_geo) {
                                let pools = n_ctx as i64 / kp + 2;
                                ix.raw = (f.ggml_new_tensor_2d)(c, ggml::F32, dim, n_ctx as i64);
                                ix.pk = (f.ggml_new_tensor_2d)(c, ggml::F32, dim, pools);
                                sbytes += 4 * dim as usize * (n_ctx + pools as usize);
                            }
                        }
                        NMixer::Rec(r) => {
                            for s in 0..2 {
                                r.conv[s] = (f.ggml_new_tensor_2d)(c, ggml::F32, 3, conv_ch as i64);
                                r.state[s] = (f.ggml_new_tensor_3d)(c, ggml::F32, sk as i64, sk as i64, hv as i64);
                            }
                            sbytes += 8 * (conv_ch * 3 + sk * sk * hv);
                        }
                        NMixer::Cpu => {}
                    }
                }
            }
            Ok(())
        })?;
        state_parts.push(sp);
        // the n-gram layer, when it is one of ours
        let mut ple = None;
        if let Some(pl) = ple_layer.filter(|&p| p >= l0 && p < l1) {
            let kern = meta.arch_u32("ple.conv_kernel").unwrap_or(4) as usize;
            let dil = meta.arch_u32("ple.ngram_size").unwrap_or(3) as usize;
            let hist_n = (kern - 1) * dil;
            let name = |s: &str| format!("blk.{pl}.{s}");
            part(16, true, &mut |c| {
                ple = Some(NPle {
                    layer: pl,
                    key: mat(c, &name("ple_key.weight"), &mut fill)?,
                    val: mat(c, &name("ple_value.weight"), &mut fill)?,
                    nkey: vecf(c, &name("ple_norm_key.weight"), dm, hc, &mut fill)?,
                    nq: vecf(c, &name("ple_norm_query.weight"), dm, hc, &mut fill)?,
                    nconv: vecf(c, &name("ple_norm_conv.weight"), dm, hc, &mut fill)?,
                    taps: taps(c, &name("ple_conv1d.weight"), kern, d, &mut fill)?,
                    dil,
                    hist: [std::ptr::null_mut(); 2],
                });
                Ok(())
            })?;
            flush(&mut fill)?;
            let sp = part(2, false, &mut |c| {
                // SAFETY: c has room
                let hist = [0, 1].map(|_| unsafe { (f.ggml_new_tensor_2d)(c, ggml::F32, d as i64, hist_n as i64) });
                ple.as_mut().unwrap().hist = hist;
                Ok(())
            })?;
            sbytes += 8 * d * hist_n;
            state_parts.push(sp);
        }
        // the head, with the last layer
        let mut head = None;
        if l1 == h.n_layer as usize {
            let out = if w.tensor("output.weight").is_some() { "output.weight" } else { "token_embd.weight" };
            part(8, true, &mut |c| {
                head = Some(NHead { mix: hcmix(c, "output_hc", false, &mut fill)?, out: mat(c, out, &mut fill)? });
                Ok(())
            })?;
            flush(&mut fill)?;
        }
        // the pool member offsets 0..kpool, for the QSA mask's cells
        let mut offs: T = std::ptr::null_mut();
        if let Some((_, _, kp, _)) = ix_geo {
            part(1, false, &mut |c| {
                // SAFETY: c has room
                offs = unsafe { (f.ggml_new_tensor_1d)(c, ggml::F32, kp) };
                Ok(())
            })?;
            let v: Vec<f32> = (0..kp).map(|i| i as f32).collect();
            set(offs, raw(&v))?;
        }
        // the stretches: one, or a cut before each attention layer the CPU runs
        let mut segs = Vec::new();
        let (mut i0, mut part1) = (0, false);
        for (i, ly) in lys.iter().enumerate() {
            if matches!(ly.mixer, NMixer::Cpu) {
                segs.push(Seg { i0, part1, i1: i, cpu: true });
                (i0, part1) = (i, true);
            }
        }
        segs.push(Seg { i0, part1, i1: lys.len(), cpu: false });
        let mut slots = Vec::new();
        for _ in &segs {
            // SAFETY: an allocator of this session's buffer type, freed in Drop
            let alloc = unsafe { (f.ggml_gallocr_new)(g.buft) };
            if alloc.is_null() {
                return err("economy mode: NPU setup failed");
            }
            slots.push(Slot { alloc, shape: (0, 0, 0), g: [None, None] });
        }
        eprintln!(
            "economy (npu): layers {l0}..{l1}{} on the NPU, attention on the {}: {:.0} MiB of weights ({requants} \
             matrices and {as_other} layers' experts in another type than the file's) and {:.0} MiB of states in \
             {:.1} s ({n_expert} experts, {n_used} used)",
            if head.is_some() { " and the head" } else { "" },
            if cpu_attn { "CPU" } else { "NPU" },
            wbytes as f64 / 1048576.0,
            sbytes as f64 / 1048576.0,
            t0.elapsed().as_secs_f64()
        );
        let mut e = HcNpu {
            g,
            h: h.clone(),
            l0,
            l1,
            has_attn: lys.iter().any(|ly| matches!(ly.mixer, NMixer::Attn(_))),
            layers: lys,
            ple,
            head,
            n_expert,
            n_used,
            ff,
            n_ctx,
            block: crate::switches::num("TORC_NPU_BLOCK").unwrap_or(512usize).max(1),
            parts,
            state_parts,
            segs,
            slots,
            ple_rows: Vec::new(),
            stat: [(0, 0, 0.0); 2],
            ix: ix_geo,
            cur: 0,
            spec: None,
            offs,
            check: !crate::switches::is("TORC_NPU_CHECK", "0"),
            again: 0,
            warmed: false,
            broken: None,
        };
        e.warm()?;
        Ok(e)
    }

    /// Runs a block and a written token through the NPU once on zero rows, so a request's first call does not pay
    /// for the session's first use of its weights (tens of seconds with 10 GB here). The states it leaves are cleared
    /// by the next call at position 0, which every sequence's first call is.
    fn warm(&mut self) -> Result<()> {
        let t = std::time::Instant::now();
        let d = (self.h.hc * self.h.d_model) as usize;
        let n = self.block.min(self.n_ctx.saturating_sub(1)).max(1);
        self.ple_rows = vec![0f32; n * self.h.d_model as usize];
        let mut res = vec![0f32; n * d];
        let mut logits = vec![0f32; if self.head.is_some() { self.h.n_vocab as usize } else { 0 }];
        // the CPU's attention layers (TORC_ECONOMY_CPU_ATTN) are skipped: this only warms the NPU's stretches
        let mut skip = |_: usize, _: &mut [f32], _: usize| -> Result<()> { Ok(()) };
        self.run(n, 0, &mut res, &mut [], 1, &mut skip)?;
        self.run(1, n, &mut res[..d], &mut logits, 1, &mut skip)?;
        self.stat = [(0, 0, 0.0); 2];
        self.warmed = true;
        eprintln!("economy (npu): first use in {:.1} s", t.elapsed().as_secs_f64());
        Ok(())
    }

    /// Opens a speculative step (pipelined speculation's draft half) of one block at most: it reads the sequence's
    /// states and leaves them, so the step can be dropped. The caches' rows need no undo, since the right token at that
    /// position writes them again before anything reads them.
    pub fn spec_begin(&mut self) {
        self.spec = Some(false);
    }

    /// Closes the step: kept, the states it wrote become the sequence's.
    pub fn spec_end(&mut self, keep: bool) {
        if self.spec.take() == Some(true) && keep {
            self.cur = 1 - self.cur;
        }
    }

    /// Whether the head runs here (layers up to the last).
    pub fn has_head(&self) -> bool {
        self.head.is_some()
    }

    /// The n-gram layer, when it runs here (its table rows go in ple_rows before a call).
    pub fn ple_layer(&self) -> Option<usize> {
        self.ple.as_ref().map(|p| p.layer)
    }

    /// The recurrent states' tensors of set s, in order: each DeltaNet layer's window and state, then the n-gram
    /// history. With the caches, whose rows past a point are only read once written again, they are the whole sequence.
    fn states(&self, s: usize) -> Vec<T> {
        let rec = self.layers.iter().filter_map(|ly| match &ly.mixer {
            NMixer::Rec(r) => Some([r.conv[s], r.state[s]]),
            _ => None,
        });
        rec.flatten().chain(self.ple.as_ref().map(|p| p.hist[s])).collect()
    }

    /// The sequence's recurrent states here, to go back to with set_state.
    pub fn state(&self) -> Vec<f32> {
        let f = &self.g.f;
        let mut out = Vec::new();
        for t in self.states(self.cur) {
            // SAFETY: a state tensor of this session, read whole into room of its size (host memory: a plain copy)
            unsafe {
                let (at, n) = (out.len(), (f.ggml_nbytes)(t));
                out.resize(at + n / 4, 0.0);
                (f.ggml_backend_tensor_get)(t, out[at..].as_mut_ptr().cast(), 0, n);
            }
        }
        out
    }

    /// Puts back what `state` gave.
    pub fn set_state(&mut self, v: &[f32]) {
        let f = &self.g.f;
        let mut at = 0;
        for t in self.states(self.cur) {
            // SAFETY: as state, from a slice of the tensor's size (the indexing checks it)
            unsafe {
                let n = (f.ggml_nbytes)(t);
                (f.ggml_backend_tensor_set)(t, v[at..at + n / 4].as_ptr().cast(), 0, n);
                at += n / 4;
            }
        }
    }

    /// The graph of stretch seg for n tokens attending to the first `span` cache rows, with m rows of logits out (0:
    /// the
    /// streams only), reading state set src and writing the other. Not placed yet (ready).
    fn build(&self, n: usize, span: usize, m: usize, src: usize, seg: Seg) -> Result<Built> {
        let (f, x, xe) = (&self.g.f, self.g.x.as_ref().unwrap(), self.g.xe.as_ref().unwrap());
        let dst = 1 - src;
        let h = &self.h;
        let ssm = h.ssm.as_ref().unwrap();
        let ctx = self.g.meta_ctx(GRAPH_NODES, true);
        let (dm, hc) = (h.d_model as i64, h.hc as i64);
        let d = dm * hc;
        let eps = h.eps;
        let n_ = n as i64;
        let (sk, hk, hv) = (ssm.ds as i64, ssm.n_key_heads as i64, ssm.n_value_heads as i64);
        let conv_ch = 2 * sk * hk + sk * hv;
        let (hd, nh, nkv) = (h.head_dim as i64, h.n_head as i64, h.n_head_kv as i64);
        let (ne, k_used, ff) = (self.n_expert as i64, self.n_used as i64, self.ff as i64);
        let null = std::ptr::null_mut();
        // SAFETY: every call builds metadata in ctx from tensors of this model and graph
        unsafe {
            let (cpy, concat, sigmoid, silu) = (xe.ggml_cpy, x.ggml_concat, x.ggml_sigmoid, x.ggml_silu);
            let (cast, clamp, view4) = (xe.ggml_cast, xe.ggml_clamp, x.ggml_view_4d);
            let gf = (f.ggml_new_graph_custom)(ctx, GRAPH_NODES, false);
            let input = |t: T, name: &str| {
                (f.ggml_set_input)(t);
                (f.ggml_set_name)(t, cstr(name).as_ptr());
                t
            };
            let res0 = input((f.ggml_new_tensor_3d)(ctx, ggml::F32, dm, hc, n_), "res");
            // the positions and cache rows, for the attention layers only (an input no op reads gets no memory)
            let pos = if self.has_attn { input((f.ggml_new_tensor_1d)(ctx, ggml::I32, n_), "pos") } else { null };
            let kidx = if self.has_attn { input((f.ggml_new_tensor_1d)(ctx, ggml::I64, n_), "kidx") } else { null };
            // QSA (with an indexer): its pick once the span holds more pools than a token keeps (its masks replace
            // the causal f16 one); the pools a call completes are pooled in every graph, so the pick finds them all
            let ixg = self.ix.filter(|_| self.has_attn);
            let qsa = picks(ixg, span);
            let mask = if self.has_attn && !qsa {
                input((f.ggml_new_tensor_2d)(ctx, ggml::F16, span as i64, n_), "mask")
            } else {
                null
            };
            let (mut qc, mut qt, mut pvis) = (null, null, null);
            if let (true, Some((_, _, kp, _))) = (qsa, ixg) {
                qc = input((f.ggml_new_tensor_2d)(ctx, ggml::F32, span as i64, n_), "qc");
                qt = input((f.ggml_new_tensor_2d)(ctx, ggml::F32, span as i64, n_), "qt");
                pvis = input((f.ggml_new_tensor_2d)(ctx, ggml::F32, span as i64 / kp, n_), "pvis");
            }
            let (mut newm, mut newr, mut newp) = (null, null, null);
            if let Some((_, _, kp, _)) = ixg {
                let nn = n_ / kp + 1;
                newm = input((f.ggml_new_tensor_1d)(ctx, ggml::I32, kp * nn), "newm");
                newr = input((f.ggml_new_tensor_1d)(ctx, ggml::I64, nn), "newr");
                newp = input((f.ggml_new_tensor_1d)(ctx, ggml::I32, nn), "newp");
            }
            // the n-gram layer's rows, when this stretch runs it (an input no op reads must not be made: it gets no
            // memory, and setting it would write nowhere)
            let last = if seg.cpu { seg.i1 + 1 } else { seg.i1 };
            let ple_here = self
                .ple
                .as_ref()
                .and_then(|p| self.layers.iter().position(|ly| ly.l == p.layer))
                .is_some_and(|i| (seg.i0..last).contains(&i) && !(i == seg.i0 && seg.part1));
            let ple_in = if ple_here { input((f.ggml_new_tensor_2d)(ctx, ggml::F32, dm, n_), "ple") } else { null };
            let oid = if m > 0 { input((f.ggml_new_tensor_1d)(ctx, ggml::I32, m as i64), "oid") } else { null };
            let rms = |t: T| (f.ggml_rms_norm)(ctx, t, eps);
            // every product is made twice (with the check on), and how far the two are apart is summed over each row on
            // the NPU, so that little has to come back
            let twins = std::cell::RefCell::new(Vec::new());
            let twice = |p: Product, make: &dyn Fn() -> T| {
                let y = make();
                if self.check {
                    let again = make();
                    if p.1 == "head" {
                        // the logits go out in 32 bits; the backend would keep a product that only it reads in 16
                        (f.ggml_set_output)(again);
                    }
                    let d = (f.ggml_sum_rows)(ctx, (xe.ggml_abs)(ctx, (xe.ggml_sub)(ctx, y, again)));
                    (f.ggml_set_output)(d);
                    (f.ggml_build_forward_expand)(gf, d);
                    twins.borrow_mut().push((p, d));
                }
                y
            };
            let mm = |p: Product, w: T, t: T| twice(p, &|| (f.ggml_mul_mat)(ctx, w, t));
            let mm_id = |p: Product, w: T, t: T, sel: T| twice(p, &|| (f.ggml_mul_mat_id)(ctx, w, t, sel));
            // a mixer of the streams r [dm, hc, n]: the mixed [dm, n] and, with an inject, the [hc, n] weights
            let mix = |l: usize, i: usize, m: &NMix, r: T| -> (T, T) {
                let xn = (f.ggml_mul)(ctx, rms(r), m.norm);
                let xf = (f.ggml_reshape_2d)(ctx, xn, d, n_);
                // one product for the down rows and the inject's, both scaled by 1 / hc, then split
                let li = mm((l, ["mix down", "experts' mix down"][i]), m.down, xf);
                let li = (f.ggml_scale)(ctx, li, 1.0 / hc as f32);
                let (lo, inj) = if m.inject {
                    let nb1 = ((m.n_lo + hc) * 4) as usize;
                    (
                        (f.ggml_view_2d)(ctx, li, m.n_lo, n_, nb1, 0),
                        (f.ggml_view_2d)(ctx, li, hc, n_, nb1, (m.n_lo * 4) as usize),
                    )
                } else {
                    (li, null)
                };
                let gate = mm((l, ["mix up", "experts' mix up"][i]), m.up, silu(ctx, lo));
                let mixed =
                    (x.hc_pre_gated.unwrap())(ctx, xn, (f.ggml_reshape_3d)(ctx, gate, dm, hc, n_), 1.0 / hc as f32);
                (mixed, inj)
            };
            // the block's output back into every stream, each scaled by 2 sigmoid(its inject)
            let combine = |r: T, out: T, inj: T| -> T {
                let wgt = (f.ggml_scale)(ctx, sigmoid(ctx, inj), 2.0);
                (x.hc_post.unwrap())(ctx, out, r, wgt, null)
            };
            // a causal convolution over the columns of [ch, n]: kern taps on the input padded at the front with the
            // last (kern - 1) dil columns of `hist` (which then gets the new last columns)
            let conv = |hist: T, hist_w: T, xin: T, taps: &[T], dil: i64, ch: i64| -> T {
                let kern = taps.len() as i64;
                let back = (kern - 1) * dil;
                let pad = concat(ctx, hist, xin, 1);
                let nb1 = (ch * 4) as usize;
                let mut acc = null;
                for (k, &tp) in taps.iter().enumerate() {
                    let v = (f.ggml_view_2d)(ctx, pad, ch, n_, nb1, (k as i64 * dil) as usize * nb1);
                    let y = (f.ggml_mul)(ctx, v, tp);
                    acc = if k == 0 { y } else { (f.ggml_add)(ctx, acc, y) };
                }
                let tail = (f.ggml_view_2d)(ctx, pad, ch, back, nb1, n * nb1);
                (f.ggml_build_forward_expand)(gf, cpy(ctx, tail, hist_w));
                acc
            };
            let mut r = res0;
            for (i, ly) in self.layers.iter().enumerate().take(last).skip(seg.i0) {
                // a stretch that starts after the CPU's attention: this layer's experts only
                let first_half = !(i == seg.i0 && seg.part1);
                // the n-gram layer, first on its layer
                if let Some(p) = self.ple.as_ref().filter(|p| p.layer == ly.l && first_half) {
                    let key = mm((ly.l, "n-gram key"), p.key, ple_in);
                    let val = mm((ly.l, "n-gram value"), p.val, ple_in);
                    let kn = (f.ggml_mul)(ctx, rms((f.ggml_reshape_3d)(ctx, key, dm, hc, n_)), p.nkey);
                    let qn = (f.ggml_mul)(ctx, rms(r), p.nq);
                    let dot = (f.ggml_sum_rows)(ctx, (f.ggml_mul)(ctx, kn, qn));
                    let s = (f.ggml_scale)(ctx, dot, 1.0 / (dm as f32).sqrt());
                    let mag = (xe.ggml_sqrt)(ctx, clamp(ctx, (xe.ggml_abs)(ctx, s), 1e-6, 1e30));
                    let gate = sigmoid(ctx, (f.ggml_mul)(ctx, (xe.ggml_sgn)(ctx, s), mag));
                    let v3 = (f.ggml_repeat_4d)(ctx, (f.ggml_reshape_3d)(ctx, val, dm, 1, n_), dm, hc, n_, 1);
                    let gated = (f.ggml_mul)(ctx, v3, gate);
                    let normed = (f.ggml_mul)(ctx, rms(gated), p.nconv);
                    let nr = (f.ggml_reshape_2d)(ctx, normed, d, n_);
                    let c = conv(p.hist[src], p.hist[dst], nr, &p.taps, p.dil as i64, d);
                    let c = silu(ctx, c);
                    r = (f.ggml_add)(ctx, r, (f.ggml_add)(ctx, gated, (f.ggml_reshape_3d)(ctx, c, dm, hc, n_)));
                }
                // a stretch that stops before the CPU's attention ends here, with the layer's n-gram done
                if seg.cpu && i == seg.i1 {
                    break;
                }
                // the token mixer (a stretch starting after the CPU's attention has had it)
                let (xa, inj) = if first_half { mix(ly.l, 0, &ly.attn_mix, r) } else { (null, null) };
                let out = match &ly.mixer {
                    // the CPU's attention layer: only ever a stretch's first layer, at its experts (segs)
                    _ if !first_half => null,
                    NMixer::Cpu => return err("economy mode: a CPU attention layer inside an NPU stretch"),
                    NMixer::Rec(rc) => {
                        // one product for qkv and z, one for alpha and beta, each split by views
                        let nz = sk * hv;
                        let qz = mm((ly.l, "qkv z"), rc.qkvz, xa);
                        let zb1 = ((rc.n_qkv + nz) * 4) as usize;
                        let qkv = (f.ggml_view_2d)(ctx, qz, rc.n_qkv, n_, zb1, 0);
                        let z = (f.ggml_cont)(ctx, (f.ggml_view_2d)(ctx, qz, nz, n_, zb1, (rc.n_qkv * 4) as usize));
                        let ab = mm((ly.l, "alpha beta"), rc.ab, xa);
                        let ab1 = (2 * hv * 4) as usize;
                        let beta = sigmoid(ctx, (f.ggml_view_2d)(ctx, ab, hv, n_, ab1, (hv * 4) as usize));
                        let alpha = (f.ggml_add)(ctx, (f.ggml_view_2d)(ctx, ab, hv, n_, ab1, 0), rc.dt);
                        let g = (f.ggml_mul)(ctx, (x.ggml_softplus)(ctx, alpha), rc.a);
                        // the causal convolution as llama.cpp runs it: the last 3 positions' inputs, then this call's,
                        // positions fastest, into ggml_ssm_conv; the new last 3 go back to the state
                        let xt = (f.ggml_cont)(ctx, (x.ggml_transpose)(ctx, qkv));
                        let pad = concat(ctx, rc.conv[src], xt, 0);
                        let pb1 = ((3 + n_) * 4) as usize;
                        let tail = (f.ggml_view_2d)(ctx, pad, 3, conv_ch, pb1, n * 4);
                        (f.ggml_build_forward_expand)(gf, cpy(ctx, tail, rc.conv[dst]));
                        let cv = (x.ggml_ssm_conv)(ctx, (f.ggml_reshape_3d)(ctx, pad, 3 + n_, conv_ch, 1), rc.cw);
                        let y = silu(ctx, (f.ggml_reshape_2d)(ctx, cv, conv_ch, n_));
                        let nb1 = (sk * 4) as usize;
                        let nb2 = (conv_ch * 4) as usize;
                        let view = |heads: i64, off: i64| {
                            (f.ggml_cont)(ctx, (f.ggml_view_3d)(ctx, y, sk, heads, n_, nb1, nb2, (off * 4) as usize))
                        };
                        // llama.cpp's L2 norm: rms_norm with eps / S, times 1 / sqrt(S)
                        let l2 = |t: T| {
                            (f.ggml_scale)(ctx, (f.ggml_rms_norm)(ctx, t, eps / sk as f32), 1.0 / (sk as f32).sqrt())
                        };
                        let q = l2(view(hk, 0));
                        let k = l2(view(hk, sk * hk));
                        let v = view(hv, 2 * sk * hk);
                        let r4 = x.ggml_reshape_4d;
                        let res = (xe.ggml_gated_delta_net)(
                            ctx,
                            r4(ctx, q, sk, hk, n_, 1),
                            r4(ctx, k, sk, hk, n_, 1),
                            r4(ctx, v, sk, hv, n_, 1),
                            r4(ctx, g, 1, hv, n_, 1),
                            r4(ctx, beta, 1, hv, n_, 1),
                            r4(ctx, rc.state[src], sk, sk, hv, 1),
                            1,
                        );
                        let o = view4(ctx, res, sk, hv, n_, 1, nb1, nb1 * hv as usize, nb1 * (hv * n_) as usize, 0);
                        let st = view4(
                            ctx,
                            res,
                            sk,
                            sk,
                            hv,
                            1,
                            nb1,
                            nb1 * sk as usize,
                            nb1 * (sk * hv) as usize,
                            nb1 * (hv * n_) as usize,
                        );
                        (f.ggml_build_forward_expand)(gf, cpy(ctx, st, rc.state[dst]));
                        // the gated norm: rms over each head, the norm's weights, times sigmoid(z)
                        let on = (f.ggml_mul)(ctx, rms((f.ggml_cont)(ctx, o)), rc.norm);
                        let gz = sigmoid(ctx, (f.ggml_reshape_3d)(ctx, z, sk, hv, n_));
                        let on = (f.ggml_reshape_2d)(ctx, (f.ggml_mul)(ctx, on, gz), sk * hv, n_);
                        mm((ly.l, "ssm_out"), rc.out, on)
                    }
                    NMixer::Attn(a) => {
                        let qf = mm((ly.l, "q"), a.q, xa);
                        let rope_at = |t: T, at: T| {
                            (f.ggml_rope_ext)(
                                ctx,
                                t,
                                at,
                                null,
                                h.n_rot as i32,
                                ggml::ROPE_NEOX,
                                0,
                                h.rope_base,
                                1.0,
                                0.0,
                                1.0,
                                0.0,
                                0.0,
                            )
                        };
                        let rope = |t: T| rope_at(t, pos);
                        // q and its gate interleaved per head
                        let qrow = (2 * hd * 4) as usize;
                        let q = (f.ggml_cont)(ctx, (f.ggml_view_3d)(ctx, qf, hd, nh, n_, qrow, qrow * nh as usize, 0));
                        let q = rope((f.ggml_mul)(ctx, rms(q), a.q_norm));
                        let gt = (f.ggml_cont)(
                            ctx,
                            (f.ggml_view_3d)(ctx, qf, hd, nh, n_, qrow, qrow * nh as usize, (hd * 4) as usize),
                        );
                        let k = (f.ggml_reshape_3d)(ctx, mm((ly.l, "k"), a.k, xa), hd, nkv, n_);
                        let k = rope((f.ggml_mul)(ctx, rms(k), a.k_norm));
                        let v = mm((ly.l, "v"), a.v, xa);
                        let ks = (f.ggml_set_rows)(ctx, a.kc, (f.ggml_reshape_2d)(ctx, k, hd * nkv, n_), kidx);
                        let vs = (f.ggml_set_rows)(ctx, a.vc, v, kidx);
                        (f.ggml_build_forward_expand)(gf, ks);
                        (f.ggml_build_forward_expand)(gf, vs);
                        // the indexer (attn.rs qsa_prepare_in): raw keys and the pools this call completes, in every
                        // graph; past the budget, each token's top pools plus its tail become this layer's mask
                        let mut amask = mask;
                        if let (Some(ix), Some((ih, dim, kp, top))) = (a.ix.as_ref(), ixg) {
                            let f16r = |t: T| cast(ctx, cast(ctx, t, ggml::F16), ggml::F32);
                            let rs = (f.ggml_set_rows)(ctx, ix.raw, f16r(mm((ly.l, "indexer k"), ix.k, xa)), kidx);
                            (f.ggml_build_forward_expand)(gf, rs);
                            // each new pool: its members' raw keys summed in order, scaled, normed, rotated to the
                            // pool's first position, f16-rounded, into its row (unused slots into the last row)
                            let nn = n_ / kp + 1;
                            let rows = (f.ggml_get_rows)(ctx, rs, newm);
                            let rb = (dim * 4) as usize;
                            let mut sum = (f.ggml_cont)(ctx, (f.ggml_view_2d)(ctx, rows, dim, nn, rb * kp as usize, 0));
                            for i in 1..kp as usize {
                                let v = (f.ggml_view_2d)(ctx, rows, dim, nn, rb * kp as usize, i * rb);
                                sum = (f.ggml_add)(ctx, sum, v);
                            }
                            let pooled = (f.ggml_mul)(ctx, rms((f.ggml_scale)(ctx, sum, 1.0 / kp as f32)), ix.kn);
                            let pooled = rope_at((f.ggml_reshape_3d)(ctx, pooled, dim, 1, nn), newp);
                            let pooled = f16r((f.ggml_reshape_2d)(ctx, pooled, dim, nn));
                            let ps = (f.ggml_set_rows)(ctx, ix.pk, pooled, newr);
                            (f.ggml_build_forward_expand)(gf, ps);
                            if qsa {
                                let np = span as i64 / kp;
                                // the scores: sum over heads of relu(q . pooled key) / sqrt(dim), -1e30 for the pools a
                                // token cannot see yet
                                let qi = (f.ggml_reshape_3d)(ctx, mm((ly.l, "indexer q"), ix.q, xa), dim, ih, n_);
                                let qi = rope_at((f.ggml_mul)(ctx, rms(qi), ix.qn), pos);
                                let pkv = (f.ggml_view_2d)(ctx, ps, dim, np, rb, 0);
                                let qi = (f.ggml_reshape_2d)(ctx, qi, dim, ih * n_);
                                let sc = mm((ly.l, "indexer scores"), pkv, qi);
                                let sc = (f.ggml_reshape_3d)(ctx, (xe.ggml_relu)(ctx, sc), np, ih, n_);
                                let hb = (np * 4) as usize;
                                let mut s = (f.ggml_cont)(ctx, (f.ggml_view_2d)(ctx, sc, np, n_, hb * ih as usize, 0));
                                for hh in 1..ih as usize {
                                    let v = (f.ggml_view_2d)(ctx, sc, np, n_, hb * ih as usize, hh * hb);
                                    s = (f.ggml_add)(ctx, s, v);
                                }
                                let s = (f.ggml_add)(ctx, (f.ggml_scale)(ctx, s, 1.0 / (dim as f32).sqrt()), pvis);
                                // the top pools' cells (pool x kpool + member), zeroed into an all-dropped mask
                                let top_i = (xe.ggml_top_k)(ctx, s, top as i32);
                                // the picked cells plus the causal mask qc ([span, n]: 0 or -QSA_M each)
                                let by_cell = std::env::var_os("TORC_ECONOMY_POOLMASK").is_some_and(|v| v == "0");
                                let both = if by_cell {
                                    let tf = (f.ggml_reshape_3d)(ctx, cast(ctx, top_i, ggml::F32), 1, top, n_);
                                    let tf =
                                        (f.ggml_scale)(ctx, (f.ggml_repeat_4d)(ctx, tf, kp, top, n_, 1), kp as f32);
                                    let cells = (f.ggml_add)(ctx, tf, (f.ggml_reshape_3d)(ctx, self.offs, kp, 1, 1));
                                    let ci = cast(ctx, (f.ggml_reshape_2d)(ctx, cells, kp * top, n_), ggml::I32);
                                    let ci = (f.ggml_reshape_3d)(ctx, ci, kp * top, n_, 1);
                                    let new = |cells: i64| (x.ggml_new_tensor_4d)(ctx, ggml::F32, 1, cells, n_, 1);
                                    let all = (xe.ggml_fill)(ctx, new(span as i64), -QSA_M);
                                    let zeros = (xe.ggml_fill)(ctx, new(kp * top), 0.0);
                                    let sel = (f.ggml_set_rows)(ctx, all, zeros, ci);
                                    (f.ggml_add)(ctx, (f.ggml_reshape_2d)(ctx, sel, span as i64, n_), qc)
                                } else {
                                    // the mask as rows of kpool cells, so a pool is one row and is written whole
                                    // (cell = pool x kpool + member): the backend's cost is per row written
                                    let new = |pools: i64| (x.ggml_new_tensor_4d)(ctx, ggml::F32, kp, pools, n_, 1);
                                    let all = (xe.ggml_fill)(ctx, new(np), -QSA_M);
                                    let zeros = (xe.ggml_fill)(ctx, new(top), 0.0);
                                    let pi = (f.ggml_reshape_3d)(ctx, top_i, top, n_, 1);
                                    let sel = (f.ggml_set_rows)(ctx, all, zeros, pi);
                                    (f.ggml_add)(ctx, (f.ggml_reshape_2d)(ctx, sel, span as i64, n_), qc)
                                };
                                // (picked AND causal) OR tail
                                let picked = clamp(ctx, both, -QSA_M, 0.0);
                                let or = (xe.ggml_scale_bias)(ctx, (f.ggml_add)(ctx, picked, qt), 1.0, QSA_M);
                                amask = cast(ctx, clamp(ctx, or, -QSA_M, 0.0), ggml::F16);
                            }
                        }
                        let view = |c: T| {
                            let t = (f.ggml_view_3d)(
                                ctx,
                                c,
                                hd,
                                nkv,
                                span as i64,
                                (hd * 2) as usize,
                                (hd * nkv * 2) as usize,
                                0,
                            );
                            (f.ggml_permute)(ctx, t, 0, 2, 1, 3)
                        };
                        let qp = (f.ggml_permute)(ctx, q, 0, 2, 1, 3);
                        let fa = (f.ggml_flash_attn_ext)(
                            ctx,
                            qp,
                            view(a.kc),
                            view(a.vc),
                            amask,
                            1.0 / (hd as f32).sqrt(),
                            0.0,
                            0.0,
                        );
                        (f.ggml_prec_set_acc)(fa, ggml::PREC_F32);
                        let att = (f.ggml_reshape_2d)(ctx, fa, hd * nh, n_);
                        let gated = (f.ggml_mul)(ctx, att, sigmoid(ctx, (f.ggml_reshape_2d)(ctx, gt, hd * nh, n_)));
                        mm((ly.l, "attention out"), a.o, gated)
                    }
                };
                if first_half {
                    r = combine(r, out, inj);
                }
                // the experts and the shared expert
                let (xf, inj) = mix(ly.l, 1, &ly.ffn_mix, r);
                let probs = (f.ggml_soft_max)(ctx, mm((ly.l, "router"), ly.router, xf));
                let sel = (f.ggml_argsort_top_k)(ctx, probs, k_used as i32);
                let wts = (f.ggml_get_rows)(ctx, (f.ggml_reshape_3d)(ctx, probs, 1, ne, n_), sel);
                let w2 = (f.ggml_reshape_2d)(ctx, wts, k_used, n_);
                let w2 = (f.ggml_div)(ctx, w2, (f.ggml_sum_rows)(ctx, w2));
                let xf3 = (f.ggml_reshape_3d)(ctx, xf, dm, 1, n_);
                let gu = mm_id((ly.l, "experts' gate up"), ly.gate_up, xf3, sel);
                let (nb1, nb2) = ((2 * ff * 4) as usize, (2 * ff * k_used * 4) as usize);
                let gv = (f.ggml_view_3d)(ctx, gu, ff, k_used, n_, nb1, nb2, 0);
                let uv = (f.ggml_view_3d)(ctx, gu, ff, k_used, n_, nb1, nb2, (ff * 4) as usize);
                let act = (f.ggml_swiglu_split)(ctx, gv, uv);
                let ex = mm_id((ly.l, "experts' down"), ly.down, act, sel);
                // each expert's output times its weight as a 2-D broadcast (the HTP's 3-D one went wrong in Gemma's)
                let e2 = (f.ggml_reshape_2d)(ctx, ex, dm, k_used * n_);
                let ww = (f.ggml_reshape_2d)(ctx, w2, 1, k_used * n_);
                let ex = (f.ggml_reshape_3d)(ctx, (f.ggml_mul)(ctx, e2, ww), dm, k_used, n_);
                (f.ggml_build_forward_expand)(gf, ex);
                let one = |i: i64| (f.ggml_view_2d)(ctx, ex, dm, n_, (dm * k_used * 4) as usize, (i * dm * 4) as usize);
                let mut moe = one(0);
                for i in 1..k_used {
                    moe = (f.ggml_add)(ctx, moe, one(i));
                }
                if let Some([sgu, sd, sgi]) = ly.shared {
                    // the gate and up rows in one product, split by views
                    let fs = ly.ff_sh;
                    let gus = mm((ly.l, "shared gate up"), sgu, xf);
                    let sb1 = (2 * fs * 4) as usize;
                    let act = (f.ggml_swiglu_split)(
                        ctx,
                        (f.ggml_view_2d)(ctx, gus, fs, n_, sb1, 0),
                        (f.ggml_view_2d)(ctx, gus, fs, n_, sb1, (fs * 4) as usize),
                    );
                    let sh = mm((ly.l, "shared down"), sd, act);
                    let gate = sigmoid(ctx, mm((ly.l, "shared weight"), sgi, xf));
                    moe = (f.ggml_add)(ctx, moe, (f.ggml_mul)(ctx, sh, gate));
                }
                r = combine(r, moe, inj);
            }
            (f.ggml_set_output)(r);
            (f.ggml_build_forward_expand)(gf, r);
            let mut logits = null;
            if let (Some(hd_), true) = (self.head.as_ref(), m > 0) {
                let (mixed, _) = mix(usize::MAX, 0, &hd_.mix, r);
                let rows = (f.ggml_get_rows)(ctx, mixed, oid);
                logits = mm((usize::MAX, "head"), hd_.out, rows);
                (f.ggml_set_output)(logits);
                (f.ggml_build_forward_expand)(gf, logits);
            }
            if crate::switches::get("TORC_NPU_VERBOSE").is_some_and(|v| v != "0") {
                eprintln!("economy (npu): graph n={n} span {span} m={m}: {} nodes", (f.ggml_graph_n_nodes)(gf));
            }
            Ok(Built {
                ctx,
                graph: gf,
                res: res0,
                pos,
                kidx,
                mask,
                ple: ple_in,
                oid,
                res_out: r,
                logits,
                newm,
                newr,
                newp,
                qc,
                qt,
                pvis,
                twins: twins.take(),
            })
        }
    }

    /// Gives stretch si a placed graph for b tokens (span cache rows, m rows of logits) that reads state set src: the
    /// one it has, or a new one.
    fn ready(&mut self, si: usize, b: usize, span: usize, m: usize, src: usize) -> Result<()> {
        // (a stretch without attention has no use for the span, so its graph stays)
        let shape = (b, if self.has_attn { span } else { 0 }, m);
        if self.slots[si].shape == shape && self.slots[si].g[src].is_some() {
            return Ok(());
        }
        let known = self.slots[si].shape == shape;
        if !known {
            self.drop_graphs(si);
        }
        let g = self.build(b, span, m, src, self.segs[si])?;
        // asked of the first graphs, node by node
        let x = self.g.x.as_ref().unwrap();
        // SAFETY: plain calls on the graph just built
        for i in 0..if self.warmed { 0 } else { unsafe { (self.g.f.ggml_graph_n_nodes)(g.graph) } } {
            unsafe {
                let t = (x.ggml_graph_node)(g.graph, i);
                if !(self.g.f.ggml_backend_supports_op)(self.g.be, t) {
                    let op = std::ffi::CStr::from_ptr((x.ggml_op_desc)(t)).to_string_lossy().into_owned();
                    (self.g.f.ggml_free)(g.ctx);
                    return err(format!("economy mode: the NPU's runtime does not take a graph's {op} (node {i})"));
                }
            }
        }
        let (alloc, graph) = (self.slots[si].alloc, g.graph);
        let (reserve, place) = (self.g.f.ggml_gallocr_reserve, self.g.f.ggml_gallocr_alloc_graph);
        // planned for the shape's first graph only: the second has the same nodes, and a new plan could move the memory
        // from under the first
        // SAFETY: a graph of this session, not yet placed, and none in flight
        let r = ggml::call("a graph was given its memory", || unsafe {
            (known || reserve(alloc, graph)) && place(alloc, graph)
        });
        if r != Ok(true) {
            // SAFETY: its context, held by nothing else
            unsafe { (self.g.f.ggml_free)(g.ctx) };
            let why = r.err().unwrap_or_else(|| "refused".into());
            return err(format!("economy mode: a graph's memory on the NPU: {why}"));
        }
        let s = &mut self.slots[si];
        s.shape = shape;
        s.g[src] = Some(g);
        Ok(())
    }

    fn drop_graphs(&mut self, si: usize) {
        let s = &mut self.slots[si];
        s.shape = (0, 0, 0);
        for b in s.g.iter_mut().filter_map(Option::take) {
            // SAFETY: the graph's context, no longer in flight
            unsafe { (self.g.f.ggml_free)(b.ctx) };
        }
    }

    /// Runs stretch si's graph (reading state set src) on these inputs, and again, from the same inputs and states,
    /// while one of its products is not the same both times. The NPU now and then gives 32 outputs of a product wrong,
    /// in a row or two or in many (rec.rs `right`).
    fn compute(&mut self, si: usize, src: usize, ins: &[(T, &[u8])]) -> Result<()> {
        let f = &self.g.f;
        let bl = self.slots[si].g[src].as_ref().unwrap();
        let (be, graph) = (self.g.be, bl.graph);
        for _ in 0..TRIES {
            // SAFETY: the inputs are the graph's, placed with these sizes; nothing else runs on the session
            let go = || unsafe {
                for (t, b) in ins {
                    (f.ggml_backend_tensor_set)(*t, b.as_ptr().cast(), 0, b.len());
                }
                (f.ggml_backend_graph_compute)(be, graph)
            };
            let what = "an economy mode graph ran";
            let r = if self.warmed { ggml::call(what, go) } else { ggml::load_call(what, go) };
            if r != Ok(0) {
                let why = r.map_or_else(|e| e, |rc| format!("ggml's status {rc}"));
                self.broken = Some(why.clone());
                return err(format!("economy mode: the NPU failed: {why}"));
            }
            let mut v = Vec::new();
            let mut differs = |t: T| {
                // SAFETY: a computed output of the graph, read whole
                unsafe {
                    v.resize((f.ggml_nbytes)(t) / 4, 0f32);
                    (f.ggml_backend_tensor_get)(t, v.as_mut_ptr().cast(), 0, v.len() * 4);
                }
                v.iter().any(|&x| x != 0.0)
            };
            let wrong: Vec<Product> = bl.twins.iter().filter(|x| differs(x.1)).map(|x| x.0).collect();
            if wrong.is_empty() {
                return Ok(());
            }
            self.again += 1;
            static SAID: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
            if !SAID.swap(true, std::sync::atomic::Ordering::Relaxed) {
                eprintln!("economy (npu): a result looked wrong, so the NPU made it again (said once)");
            }
            if crate::switches::on("TORC_ECONOMY_TRACE") {
                eprintln!("economy (npu): run again {}, for (layer, product) {wrong:?}", self.again);
            }
        }
        err(format!("economy mode: the NPU gave a graph's products differently {TRIES} times"))
    }

    /// Layers l0..l1 for n tokens at positions pos0.. on the streams `res` (n x hc d_model, read and written), with the
    /// n-gram rows in ple_rows when that layer is ours; with the head here, the logits of the last `rows` rows, in
    /// order, into `logits` (none when it is empty). A call at position 0 starts the sequence: the states are
    /// cleared. Blocks longer than TORC_NPU_BLOCK (512 by default) go a block at a time.
    ///
    /// With TORC_ECONOMY_CPU_ATTN, `cpu(layer, streams, pos)` runs that attention layer's mixer on the CPU, on the
    /// block's streams (b x hc d_model, read and written) at positions pos..; it is called between the NPU's stretches.
    pub fn run(
        &mut self,
        n: usize,
        pos0: usize,
        res: &mut [f32],
        logits: &mut [f32],
        rows: usize,
        cpu: &mut dyn FnMut(usize, &mut [f32], usize) -> Result<()>,
    ) -> Result<()> {
        if let Some(why) = &self.broken {
            return err(format!("economy mode: the NPU failed earlier in this run ({why}); start again"));
        }
        let d = (self.h.hc * self.h.d_model) as usize;
        let dm = self.h.d_model as usize;
        if pos0 + n > self.n_ctx {
            return err("economy mode: position past the context");
        }
        if res.len() < n * d || (self.ple.is_some() && self.ple_rows.len() < n * dm) {
            return err("economy mode: buffers too small");
        }
        if self.spec == Some(true) || self.spec.is_some() && n > self.block {
            return err("economy mode: a speculative step of more than one block");
        }
        if pos0 == 0 {
            for &i in &self.state_parts {
                // SAFETY: a buffer of this session
                unsafe { (self.g.f.ggml_backend_buffer_clear)(self.parts[i].buf, 0) };
            }
            self.cur = 0;
        }
        let nv = self.h.n_vocab as usize;
        // the rows whose logits are wanted: first.. of the call's n
        let want = if self.head.is_none() || logits.is_empty() { 0 } else { rows.min(n) };
        if logits.len() < want * nv {
            return err("economy mode: buffers too small");
        }
        let first = n - want;
        let (hash, trace) = (crate::switches::on("TORC_ECONOMY_HASH"), crate::switches::on("TORC_ECONOMY_TRACE"));
        let fnv = |v: &[f32]| {
            v.iter().fold(0xcbf29ce484222325u64, |h, x| (h ^ x.to_bits() as u64).wrapping_mul(0x100000001b3))
        };
        for t0 in (0..n).step_by(self.block) {
            let b = self.block.min(n - t0);
            let (p0, end) = (pos0 + t0, pos0 + t0 + b);
            // this block's share of them: its rows lo - t0.. (none when the wanted rows start past it)
            let lo = first.max(t0);
            let m_last = (t0 + b).saturating_sub(lo);
            let span = (end.div_ceil(SPAN) * SPAN).min(self.n_ctx);
            let src = self.cur;
            if hash {
                eprintln!(
                    "econ hash {p0} +{b} in {:016x} states {:016x}",
                    fnv(&res[t0 * d..][..b * d]),
                    fnv(&self.state())
                );
            }
            // the inputs that say where the block stands; each graph takes the ones it has
            let pos: Vec<i32> = (p0..end).map(|p| p as i32).collect();
            let kidx: Vec<i64> = (p0..end).map(|p| p as i64).collect();
            let oid: Vec<i32> = if m_last > 0 { ((lo - t0) as i32..b as i32).collect() } else { vec![b as i32 - 1] };
            let masks = Masks::of(self.ix.filter(|_| self.has_attn), self.has_attn, self.n_ctx, p0, b, span);
            for si in 0..self.segs.len() {
                let seg = self.segs[si];
                // the logits come out of the last stretch only
                let m = if seg.cpu { 0 } else { m_last };
                let tc = std::time::Instant::now();
                self.ready(si, b, span, m, src)?;
                let bl = self.slots[si].g[src].as_ref().unwrap();
                let (res_out, lg_out) = (bl.res_out, bl.logits);
                let ple_rows = std::mem::take(&mut self.ple_rows);
                let ins: Vec<(T, &[u8])> = [
                    (bl.res, raw(&res[t0 * d..][..b * d])),
                    (bl.pos, raw(&pos)),
                    (bl.kidx, raw(&kidx)),
                    (bl.mask, raw(&masks.dense)),
                    (bl.newm, raw(&masks.newm)),
                    (bl.newr, raw(&masks.newr)),
                    (bl.newp, raw(&masks.newp)),
                    (bl.qc, raw(&masks.qc)),
                    (bl.qt, raw(&masks.qt)),
                    (bl.pvis, raw(&masks.pvis)),
                    (bl.ple, if bl.ple.is_null() { &[] } else { raw(&ple_rows[t0 * dm..][..b * dm]) }),
                    (bl.oid, raw(&oid)),
                ]
                .into_iter()
                .filter(|i| !i.0.is_null())
                .collect();
                let t_in = tc.elapsed().as_secs_f64();
                let r = self.compute(si, src, &ins);
                self.ple_rows = ple_rows;
                r?;
                // SAFETY: the graph is computed, and each destination holds its tensor's bytes
                unsafe {
                    let get = self.g.f.ggml_backend_tensor_get;
                    get(res_out, res[t0 * d..][..b * d].as_mut_ptr().cast(), 0, b * d * 4);
                    if m > 0 {
                        let out = &mut logits[(lo - first) * nv..][..m * nv];
                        get(lg_out, out.as_mut_ptr().cast(), 0, out.len() * 4);
                    }
                }
                let s = &mut self.stat[usize::from(b > 1)];
                let secs = tc.elapsed().as_secs_f64();
                *s = (s.0 + 1, s.1 + b as u64, s.2 + secs);
                if trace {
                    let (all, before) = (secs * 1e3, t_in * 1e3);
                    eprintln!("economy (npu): call n={b} at {p0}: {all:.1} ms, {before:.1} of it before the graph");
                }
                if hash {
                    eprintln!("econ hash {p0} +{b} npu {si} {:016x}", fnv(&res[t0 * d..][..b * d]));
                }
                // TORC_ECONOMY_CPU_ATTN: the next layer's attention on the CPU, on this block's streams
                if seg.cpu {
                    let l = self.layers[seg.i1].l;
                    cpu(l, &mut res[t0 * d..][..b * d], p0)?;
                    if hash {
                        eprintln!("econ hash {p0} +{b} cpu {l} {:016x}", fnv(&res[t0 * d..][..b * d]));
                    }
                }
            }
            match &mut self.spec {
                Some(ran) => *ran = true,
                None => self.cur = 1 - src,
            }
        }
        Ok(())
    }
}

/// The attention's inputs for b tokens at positions p0.. over the first `span` cache rows (Built has what each is).
#[derive(Default)]
struct Masks {
    dense: Vec<u16>,
    newm: Vec<i32>,
    newr: Vec<i64>,
    newp: Vec<i32>,
    qc: Vec<f32>,
    qt: Vec<f32>,
    pvis: Vec<f32>,
}

/// Whether a graph over `span` cache rows makes QSA's pick: once they hold more pools than a token keeps.
fn picks(ix: Option<(i64, i64, i64, i64)>, span: usize) -> bool {
    ix.is_some_and(|(_, _, kp, top)| span as i64 / kp > top)
}

impl Masks {
    fn of(ix: Option<(i64, i64, i64, i64)>, attn: bool, n_ctx: usize, p0: usize, b: usize, span: usize) -> Masks {
        let mut o = Masks::default();
        if attn && !picks(ix, span) {
            o.dense = vec![0xFC00; b * span];
            for t in 0..b {
                o.dense[t * span..][..p0 + t + 1].fill(0);
            }
        }
        let Some((_, _, kp, top)) = ix.map(|(a, b, k, t)| (a, b, k as usize, t as usize)) else { return o };
        // the pools this call completes (a pool is complete at its last member): members, row, position; the unused
        // slots read cells 0.. and write the last row
        let nn = b / kp + 1;
        (o.newm, o.newr, o.newp) = (vec![0; kp * nn], vec![(n_ctx / kp + 1) as i64; nn], vec![0; nn]);
        for (s, p) in (p0..p0 + b).filter(|p| p % kp == kp - 1).enumerate() {
            let first = p + 1 - kp;
            for i in 0..kp {
                o.newm[s * kp + i] = (first + i) as i32;
            }
            (o.newr[s], o.newp[s]) = ((p / kp) as i64, first as i32);
        }
        if picks(ix, span) {
            let np = span / kp;
            (o.qc, o.qt, o.pvis) = (vec![-QSA_M; b * span], vec![-QSA_M; b * span], vec![-1e30; b * np]);
            for j in 0..b {
                let seen = p0 + j + 1;
                let whole = seen / kp;
                o.qc[j * span..][..seen].fill(0.0);
                o.qt[j * span..][if whole <= top { 0 } else { whole * kp }..seen].fill(0.0);
                o.pvis[j * np..][..whole.min(np)].fill(0.0);
            }
        }
        o
    }
}

impl Drop for HcNpu {
    fn drop(&mut self) {
        for (what, (calls, toks, secs)) in ["one token", "blocks"].iter().zip(self.stat) {
            if calls > 0 {
                eprintln!(
                    "economy (npu): {what}: {calls} calls, {toks} tokens, {:.1} ms a call, {:.1} tokens/s through \
                     layers {}..{}",
                    secs * 1e3 / calls as f64,
                    toks as f64 / secs,
                    self.l0,
                    self.l1
                );
            }
        }
        if self.check {
            eprintln!("economy (npu): {} graphs run again", self.again);
        }
        for si in 0..self.slots.len() {
            self.drop_graphs(si);
        }
        let f = &self.g.f;
        // SAFETY: everything here was made by this model and is freed once; the session itself goes with self.g
        let _ = ggml::load_call("economy mode was closing", || unsafe {
            for s in &self.slots {
                (f.ggml_gallocr_free)(s.alloc);
            }
            for p in &self.parts {
                (f.ggml_backend_buffer_free)(p.buf);
                (f.ggml_free)(p.ctx);
            }
        });
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Pools of 4, 2 kept: what each token of a block sees, before and past the budget.
    #[test]
    fn masks_of_a_block() {
        let ix = Some((1, 2, 4, 2));
        // within the budget (8 rows are 2 pools): a plain causal mask, and the pool that position 3 completes
        let m = Masks::of(ix, true, 32, 2, 3, 8);
        assert_eq!(m.dense[..8].iter().filter(|&&v| v == 0).count(), 3);
        assert_eq!(m.dense[16..24].iter().filter(|&&v| v == 0).count(), 5);
        assert!(m.qc.is_empty());
        assert_eq!((&m.newm[..], &m.newr[..], &m.newp[..]), (&[0, 1, 2, 3][..], &[0i64][..], &[0][..]));
        // past it, tokens 13 and 14 of 16 rows: 3 whole pools, of which the pick keeps 2, and the tail from 12 on
        let m = Masks::of(ix, true, 32, 13, 2, 16);
        assert!(m.dense.is_empty());
        let on = |v: &[f32]| v.iter().enumerate().filter(|x| *x.1 == 0.0).map(|x| x.0).collect::<Vec<_>>();
        assert_eq!(on(&m.qc[..16]), (0..14).collect::<Vec<_>>());
        assert_eq!(on(&m.qt[..16]), [12, 13]);
        assert_eq!(on(&m.qt[16..]), [12, 13, 14]);
        assert_eq!(on(&m.pvis[..4]), [0, 1, 2]);
        // no pool ends here: the unused slot writes the last row
        assert_eq!(m.newr, [9]);
        // no indexer, no attention: nothing to give
        assert!(Masks::of(None, false, 32, 0, 4, 8).dense.is_empty());
    }
}
