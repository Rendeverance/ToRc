//! split.rs - the Snapdragon NPU for chosen products of a model that the CPU runs. The weights are uploaded once; then
//! each block's products, and optionally a gated feed-forward, run as one ggml graph on GenieX's HTP backend
//! ([`super::ggml`]). The graph is started while the CPU carries on, and its outputs are written when the caller asks
//! for them. This is the device layer only: it holds no model state.
//!
//! Settings: TORC_NPU (> 0 turns it on), TORC_NPU_DIR (where GenieX's ggml is), TORC_NPU_MIN_N (the fewest tokens a
//! block needs, 32), TORC_NPU_Q8 (Q4_0 weights given to the NPU as Q8_0), TORC_NPU_WAIT_S (the longest wait for the
//! NPU: wait.rs) and TORC_NPU_VERBOSE.
//!
//! The NPU's products are not bit-identical to the CPU's (f32 activations, and the HTP's own sums), so a tier built on
//! it is checked against the CPU path by tolerance, never by bytes.

use super::ggml::{self, Alloc, Buffer, Ctx, Ggml, Graph, T};
pub use super::wait::stopped;
use super::wait::{self, Fault, Waiter};
use std::mem::ManuallyDrop;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};

/// Wider types a Hexagon runtime may take as they are: Q4_1, Q5_0, Q5_1, Q2_K..Q5_K, IQ2_XXS, IQ4_NL, IQ4_XS, BF16,
/// MXFP4. Which ones it takes is asked at open ([`Npu::takes`]): llama.cpp's backend at 56354d (GenieX v0.13.0) takes
/// the first ten; IQ4_XS is in upstream's kernels since then. TORC_NPU_NATIVE (model/tiers/npu.rs) overrides the
/// answer; a type the runtime refuses at the upload stays on the CPU.
pub const NATIVE_EXT: [i32; 12] = [3, 6, 7, 10, 11, 12, 13, 16, 20, 23, 30, 39];
use std::time::Instant;

mod att;
mod front;
#[cfg(test)]
mod layer_tests;
mod rec;

/// The helper thread's time waiting for graphs (Npu::busy_s).
static NPU_BUSY_NS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
pub use att::{AttIo, AttSpec};
pub use front::{FrontIo, FrontSpec};
pub use rec::{CpuMul, HcSpec, MixSpec, RecSpec};

/// One product of a group: weight id w, with the output rows written at y[t * y_stride ..] for token t (a y_stride of 0
/// means rows).
#[repr(C)]
#[derive(Clone, Copy)]
pub struct NpuMm {
    pub w: i32,
    pub y: *mut f32,
    pub y_stride: usize,
}

/// A group: n f32 input rows of cols at x, its products mm, and optionally a gated feed-forward (gate, up and down ids)
/// writing into ffn_y ([n][rows of down]; null for none).
#[repr(C)]
#[derive(Clone, Copy)]
pub struct NpuGroup {
    pub x: *const f32,
    pub cols: usize,
    pub n: usize,
    pub mm: *const NpuMm,
    pub n_mm: usize,
    pub ffn: [i32; 3],
    pub ffn_y: *mut f32,
}

#[cfg(windows)]
#[allow(non_snake_case)]
unsafe extern "system" {
    fn GetCurrentThread() -> *mut std::ffi::c_void;
    fn SetThreadPriority(h: *mut std::ffi::c_void, priority: i32) -> i32;
}
#[cfg(windows)]
const THREAD_PRIORITY_HIGHEST: i32 = 2;

/// A parallel for over the caller's pool (set_par): item i of n, each on one of the pool's threads.
pub type ParFor = fn(usize, &(dyn Fn(usize) + Sync));

/// The bytes a piece of a parallel copy moves (set_par), and the fewest bytes a graph's copies need to be split at all.
const PIECE: usize = 256 << 10;
pub(super) const PAR_MIN: usize = 1 << 20;

/// The nodes a graph may hold (per group: an input, its products, and four for a feed-forward).
const GRAPH: usize = 400;

/// Whether TORC_NPU asks for the NPU (> 0).
pub fn configure() -> bool {
    crate::switches::num::<i32>("TORC_NPU").unwrap_or(0) > 0
}

fn env_on(name: &str) -> bool {
    crate::switches::num::<i64>(name).unwrap_or(0) > 0
}

/// A weight matrix as recorded, and then as uploaded.
struct Weight {
    ty: i32,
    /// a Q4_0 matrix given to the NPU as Q8_0 (TORC_NPU_Q8)
    from_q4: bool,
    src: *const u8,
    rows: usize,
    /// how often its rows are repeated on the NPU (WIDE)
    times: usize,
    cols: usize,
    t: T,
    ok: bool,
}

impl Weight {
    /// The values from one row of its product to the next on the NPU.
    fn wide(&self) -> usize {
        self.rows * self.times
    }
}

/// The narrowest product row the NPU is asked for, in values. Below 32 values a chip thread, the backend hands a
/// product's rows out to its threads another way (llama.cpp's transfer_output_chunk_threaded), and there GenieX 0.13
/// can give one 32-value tile of a row wrong. So a matrix of fewer rows goes up with its rows repeated, which makes it
/// far rarer and leaves copies to compare: agreed() takes the value two of them agree on where the CPU reads the
/// product. What a graph itself goes on with is the first copy, unchecked. A matrix whose product feeds another one
/// must have its own rows only (whole).
const WIDE: usize = 256;
/// The NPU's tile, in values.
const TILE: usize = 32;

/// A wide row's own values (its first `cols`), from a tile that another tile agrees with bit for bit: a wrong first
/// tile gives way to the second when the third says the same.
pub fn agreed(row: &[f32], cols: usize) -> &[f32] {
    let first = &row[..cols];
    if cols == 0 || !TILE.is_multiple_of(cols) || row.len() < 2 * TILE + cols {
        return first;
    }
    let same = |a: &[f32], b: &[f32]| a.iter().zip(b).all(|(x, y)| x.to_bits() == y.to_bits());
    let (second, third) = (&row[TILE..TILE + cols], &row[2 * TILE..2 * TILE + cols]);
    if !same(first, second) && same(second, third) { second } else { first }
}

/// What came of giving a graph its memory: whether ggml could, or what it threw.
type Placed = Result<bool, String>;

/// An output of the graph in flight, and where it goes.
struct Out {
    t: T,
    y: *mut f32,
    rows: usize,
    n: usize,
    stride: usize,
    /// the values from one of its rows to the next in t (rows, or WIDE and up for a narrow matrix)
    wide: usize,
}

/// The backend pointer and its synchronize function, for the helper thread.
struct Syncer(ggml::Backend, unsafe extern "C-unwind" fn(ggml::Backend));
// SAFETY: ggml_backend_synchronize may be called from a thread other than the one that queued the graph; only this
// helper calls it while a graph is in flight, and the caller waits for it before doing anything else
unsafe impl Send for Syncer {}

/// What a graph is, for TORC_NPU_TEST_FAIL.
#[derive(Clone, Copy, Debug, PartialEq)]
enum Kind {
    /// products and feed-forwards (begin), or a mixer (mix_open)
    Plain,
    /// a DeltaNet layer (rec_begin)
    Rec,
    /// an attention layer's back half (att_begin)
    Att,
    /// an attention layer's front (front_begin)
    Front,
}

/// The graphs queued in this process, over every session: all of them, then the DeltaNet and the attention layers' and
/// the attention layers' fronts (TORC_NPU_TEST_FAIL counts by them).
static QUEUED: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];

/// Whether the graph queued last is the one TORC_NPU_TEST_FAIL names.
static NAMED: AtomicBool = AtomicBool::new(false);

/// How TORC_NPU_TEST_FAIL makes a graph fail, to see what follows on a machine whose NPU works.
#[derive(Clone, Copy, Debug, PartialEq)]
enum TestFail {
    /// it is computed, but nobody hears of it
    Silent,
    /// the call that queues it does not return
    Stuck,
    /// ggml ends the process while it is waited for, as it does when the DSP returns an error
    Abort,
    /// ggml throws while it is waited for, as it does when the driver will not map a buffer
    Throw,
}

/// TORC_NPU_TEST_FAIL's value: how:N for the process's graph N (from 1), how:rec:N for its DeltaNet layer graph N and
/// how:att:N for its attention layer graph N (how:front:N: the front of one).
fn test_fail_of(v: &str) -> Option<(TestFail, Kind, u64)> {
    let (how, n) = v.split_once(':')?;
    let (kind, n) = match n.split_once(':') {
        Some(("rec", n)) => (Kind::Rec, n),
        Some(("att", n)) => (Kind::Att, n),
        Some(("front", n)) => (Kind::Front, n),
        Some(_) => return None,
        None => (Kind::Plain, n),
    };
    let how = match how {
        "silent" => TestFail::Silent,
        "stuck" => TestFail::Stuck,
        "abort" => TestFail::Abort,
        "throw" => TestFail::Throw,
        _ => return None,
    };
    Some((how, kind, n.parse().ok()?))
}

static TEST_FAIL: std::sync::LazyLock<Option<(TestFail, Kind, u64)>> = std::sync::LazyLock::new(|| {
    let v = crate::switches::get("TORC_NPU_TEST_FAIL")?;
    let set = test_fail_of(&v);
    if set.is_none() {
        eprintln!("npu: TORC_NPU_TEST_FAIL={v} is not one of its forms: ignored");
    }
    set
});

/// Counts a graph about to be queued, and says so when it is the one that is to fail.
fn count_graph(kind: Kind) {
    let all = QUEUED[0].fetch_add(1, Ordering::Relaxed) + 1;
    let own = if kind == Kind::Plain { all } else { QUEUED[kind as usize].fetch_add(1, Ordering::Relaxed) + 1 };
    let Some((how, k, n)) = *TEST_FAIL else { return };
    let named = if k == Kind::Plain { n == all } else { k == kind && n == own };
    NAMED.store(named, Ordering::Relaxed);
    if named {
        let what = match kind {
            Kind::Plain => "products or a mixer".to_string(),
            Kind::Rec => format!("DeltaNet layer graph {own}"),
            Kind::Att => format!("attention layer graph {own}"),
            Kind::Front => format!("attention layer front {own}"),
        };
        eprintln!("npu: TORC_NPU_TEST_FAIL: {how:?} at graph {all} of this process, {what}");
    }
}

/// Whether the graph queued last is to fail in this way.
fn test_fail(how: TestFail) -> bool {
    TEST_FAIL.is_some_and(|s| s.0 == how) && NAMED.load(Ordering::Relaxed)
}

pub struct Npu {
    /// the session. Closed by drop, unless the NPU stopped answering (lost)
    g: ManuallyDrop<Ggml>,
    min_tokens: usize,
    q8: bool,
    verbose: bool,
    w: Vec<Weight>,
    /// the weights' contexts and buffers: one of each unless TORC_NPU_BUF_MB caps a buffer's size (see upload)
    wctx: Vec<Ctx>,
    wbuf: Vec<Buffer>,
    galloc: Alloc,
    /// the shape of the graph galloc last planned (place)
    planned: Vec<usize>,
    /// the graph in flight: its context and outputs
    gctx: Ctx,
    out: Vec<Out>,
    busy: bool,
    stage: Vec<f32>,
    /// the feed-forward's activation: GEGLU (gemma4) once set_geglu has found that the backend takes it, else SwiGLU
    geglu: bool,
    /// the narrowest product row asked for (WIDE; a test's matrices are smaller)
    wide: usize,
    /// Inkling's SITU instead (set_situ): beta x tanh(g / beta) x sigmoid(g) x lb x tanh(u / lb) (u alone when lb = 0)
    situ: Option<(f32, f32)>,
    /// the helper that flushes a started graph to the DSP and waits for it, so the caller's thread is free in the
    /// meantime, and is never the one held when the NPU does not answer
    waiter: Waiter,
    /// set once a call into ggml has thrown (see ggml::guarded), ggml has given up on a graph, or the NPU has stopped
    /// answering: the session is not trusted after that, so begin and mix_open refuse and the engine does the work on
    /// the CPU
    broken: Option<String>,
    /// the NPU stopped answering, and the helper is still inside ggml: nothing here may be freed (give_up)
    lost: bool,
    /// bytes of weights uploaded, and (a test of the fallback on a machine whose driver maps it all) a size past
    /// which a graph is treated as a refused map: TORC_NPU_TEST_MAP_MB
    uploaded: usize,
    test_map: Option<usize>,
    wait_s: f64,
    graphs: u64,
    /// seconds spent copying inputs in (begin) and outputs out (finish), and building graphs (TORC_NPU_VERBOSE prints)
    copy_in_s: f64,
    copy_out_s: f64,
    /// layers the check (right) had run again
    again: u64,
    build_s: f64,
    /// the caller's pool, for the copies in and out of a big graph (set_par); None copies on the calling thread
    par: Option<ParFor>,
    /// a mixer graph opened and not yet closed (mix_open): its graph, to compute
    mix_gf: Graph,
    /// whether the backend takes the mixer graph's ops (asked once)
    mix_ok: Option<bool>,
    /// small f32 tables a layer graph reads (rec_layer: conv taps, dt, a, norm), by host address: each its own context
    /// and buffer, set once
    konst: std::collections::HashMap<usize, (Ctx, Buffer, T)>,
    /// memory that the engine and the layer graphs both use in place (arena)
    shared: Option<Arena>,
    /// whether the backend takes the recurrent layer graph (asked on its first build)
    rec_ok: Option<bool>,
    /// a layer graph started by rec_begin and not yet collected by rec_finish
    rec_pend: Option<rec::RecPend>,
    /// expert groups (gated feed-forwards on their own rows) staged by stage_ffns for the next layer graph
    /// (rec_begin / att_begin), which computes them alongside its layer; cleared by that call either way
    extra: Vec<NpuGroup>,
    /// whether the backend takes the layer graph with its mixes (TORC_NPU_LAYER=hcl; asked on its first build)
    hcl_ok: Option<bool>,
    /// whether the backend takes the attention layer graph (TORC_NPU_LAYER=att, att.rs; asked on its first build)
    att_ok: Option<bool>,
    /// whether the backend takes an attention layer's front (front.rs; asked on its first build), and whether the graph
    /// the helper waits for has come to its end (ready)
    front_ok: Option<bool>,
    ended: std::sync::Arc<AtomicBool>,
}

/// Npu::arena's memory: its context, buffer, host address and bytes.
struct Arena {
    c: Ctx,
    b: Buffer,
    at: usize,
    len: usize,
}

/// The alignment of what is placed in the arena, in bytes (the backend's buffers').
pub const ARENA_ALIGN: usize = 128;

/// A mixer graph's tensors at their host addresses (mix_open): the input the caller fills (n x cols), and the outputs
/// to read in place once mix_compute has returned true: g (n x cols) and, with an inject, inj (n rows, inj_stride
/// values apart, its own rows' values first in each; else null). Valid until mix_close.
#[derive(Clone, Copy)]
pub struct MixIo {
    pub x: *mut f32,
    pub g: *const f32,
    pub inj: *const f32,
    pub inj_stride: usize,
}

// SAFETY: one engine owns it and drives it from one thread (load, begin, finish: model/src/tiers/npu.rs), and &mut self
// gives exclusion. The raw pointers are the caller's buffers, valid by the contracts of begin and weight.
unsafe impl Send for Npu {}

impl Npu {
    /// Ok(None) when TORC_NPU is not set above 0; Err (with the reason) when it was asked for but cannot be used.
    pub fn create() -> Result<Option<Npu>, String> {
        if !configure() {
            return Ok(None);
        }
        if stopped() {
            return Err("it stopped answering earlier in this run".into());
        }
        Self::on(Ggml::open()?, wait::limit()).map(Some)
    }

    /// On a session just opened, waiting for a graph at most `limit` seconds.
    fn on(g: Ggml, limit: Option<u32>) -> Result<Npu, String> {
        let min_tokens = crate::switches::num("TORC_NPU_MIN_N").filter(|&n: &usize| n > 0).unwrap_or(32);
        // SAFETY: plain calls on the open session
        let galloc = unsafe { (g.f.ggml_gallocr_new)(g.buft) };
        if galloc.is_null() {
            return Err("NPU setup failed".into());
        }
        let s = Syncer(g.be, g.f.ggml_backend_synchronize);
        let setup = || {
            // above the compute pool's threads: those are pinned one per core and spin for a while after each job, so
            // a flush waiting for one of their cores at equal priority waits for a time slice to end
            // (TORC_NPU_HELPER_PRIO=1; opt-in, Windows only so far)
            #[cfg(windows)]
            if crate::switches::on("TORC_NPU_HELPER_PRIO") {
                // SAFETY: plain Win32 calls on this thread
                unsafe { SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_HIGHEST) };
            }
        };
        let ended = std::sync::Arc::new(AtomicBool::new(false));
        let end = ended.clone();
        let sync = move || {
            let s = &s;
            // SAFETY: a graph was started on this backend, and nothing else touches it until it is done. Guarded: the
            // driver maps a weight buffer the first time a graph uses it, and a refused map throws here, on this
            // thread. Not watched: the engine waits for this thread's answer with a limit of its own
            let t0 = std::time::Instant::now();
            let r = ggml::guarded(|| {
                unsafe { (s.1)(s.0) };
                if test_fail(TestFail::Throw) {
                    ggml::test_throw()
                }
            });
            NPU_BUSY_NS.fetch_add(t0.elapsed().as_nanos() as u64, std::sync::atomic::Ordering::Relaxed);
            if test_fail(TestFail::Silent) {
                wait::park()
            }
            if test_fail(TestFail::Abort) {
                ggml::test_abort()
            }
            end.store(true, Ordering::Release);
            r
        };
        let waiter = Waiter::new(limit, setup, sync)?;
        Ok(Npu {
            g: ManuallyDrop::new(g),
            min_tokens,
            q8: env_on("TORC_NPU_Q8"),
            verbose: env_on("TORC_NPU_VERBOSE"),
            w: Vec::new(),
            wctx: Vec::new(),
            wbuf: Vec::new(),
            galloc,
            planned: Vec::new(),
            gctx: std::ptr::null_mut(),
            out: Vec::new(),
            busy: false,
            stage: Vec::new(),
            geglu: false,
            wide: WIDE,
            situ: None,
            waiter,
            broken: None,
            lost: false,
            uploaded: 0,
            test_map: crate::switches::num::<usize>("TORC_NPU_TEST_MAP_MB").map(|mb| mb << 20),
            wait_s: 0.0,
            graphs: 0,
            copy_in_s: 0.0,
            copy_out_s: 0.0,
            again: 0,
            build_s: 0.0,
            par: None,
            mix_gf: std::ptr::null_mut(),
            mix_ok: None,
            konst: std::collections::HashMap::new(),
            shared: None,
            rec_ok: None,
            rec_pend: None,
            extra: Vec::new(),
            hcl_ok: None,
            att_ok: None,
            front_ok: None,
            ended,
        })
    }

    /// Splits a big graph's input and output copies over the caller's pool: each tensor's bytes in pieces of 256 KiB,
    /// each piece one ggml_backend_tensor_set / _get at its offset (a plain copy for the graph's own tensors), so the
    /// bytes land as one call would put them. The caller must only use the NPU from the thread that runs the pool, and
    /// never from inside one of its jobs.
    pub fn set_par(&mut self, p: ParFor) {
        self.par = Some(p);
    }

    /// The fewest tokens a block needs to use the NPU (TORC_NPU_MIN_N, 32).
    pub fn min_tokens(&self) -> usize {
        self.min_tokens
    }

    /// Records a weight (ggml type 0 F32, 1 F16, 2 Q4_0, 8 Q8_0 or 14 Q6_K, or one of NATIVE_EXT; rows = outputs) and
    /// returns its id, or None. Whether the runtime really takes a type is asked at the upload (supports).
    ///
    /// # Safety
    /// w must hold the matrix and stay valid and unchanged until [`Npu::upload`] returns.
    pub unsafe fn weight(&mut self, ty: u32, w: *const u8, rows: usize, cols: usize) -> Option<i32> {
        let ty = ty as i32;
        if !self.wctx.is_empty()
            || w.is_null()
            || ![ggml::F32, ggml::F16, ggml::Q4_0, ggml::Q8_0, ggml::Q6_K].contains(&ty) && !NATIVE_EXT.contains(&ty)
        {
            return None;
        }
        // TORC_NPU_Q8: Q4_0 goes in as Q8_0 with the same numbers (a Q4_0 weight is d (q - 8) with q in 0..15, and Q8_0
        // holds d and q - 8 exactly)
        let from_q4 = ty == ggml::Q4_0 && self.q8 && cols.is_multiple_of(32);
        self.w.push(Weight {
            ty: if from_q4 { ggml::Q8_0 } else { ty },
            from_q4,
            src: w,
            rows,
            times: if rows > 0 && rows < self.wide { self.wide.div_ceil(rows) } else { 1 },
            cols,
            t: std::ptr::null_mut(),
            ok: false,
        });
        Some(self.w.len() as i32 - 1)
    }

    /// Whether the runtime takes a product whose weight is held in ggml type `ty`, asked on metadata tensors before
    /// anything is uploaded (the tier asks for each of NATIVE_EXT's types, to send a weight as it is instead of as a
    /// Q8_0 copy only where the runtime really takes it).
    pub fn takes(&self, ty: i32) -> bool {
        let f = &self.g.f;
        let c = self.g.meta_ctx(4, false);
        if c.is_null() {
            return false;
        }
        // SAFETY: a metadata context made here; 256 columns are whole blocks of every quantised type
        unsafe {
            let w = (f.ggml_new_tensor_2d)(c, ty, 256, 32);
            let x = (f.ggml_new_tensor_2d)(c, ggml::F32, 256, 32);
            let ok = !w.is_null() && !x.is_null() && (f.ggml_backend_supports_op)(self.g.be, (f.ggml_mul_mat)(c, w, x));
            (f.ggml_free)(c);
            ok
        }
    }

    /// Whether the backend takes a product of weight i by n vectors.
    fn supports(&self, i: usize, n: usize) -> bool {
        let f = &self.g.f;
        let c = self.g.meta_ctx(4, false);
        if c.is_null() {
            return false;
        }
        // SAFETY: a metadata context made here, and the uploaded weight's tensor
        unsafe {
            let x = (f.ggml_new_tensor_2d)(c, ggml::F32, self.w[i].cols as i64, n as i64);
            let y = (f.ggml_mul_mat)(c, self.w[i].t, x);
            let ok = (f.ggml_backend_supports_op)(self.g.be, y);
            (f.ggml_free)(c);
            ok
        }
    }

    /// Uploads every recorded weight, once, and returns (bytes, seconds).
    #[allow(clippy::result_unit_err)]
    pub fn upload(&mut self) -> Result<(usize, f64), ()> {
        let t0 = Instant::now();
        if self.w.is_empty() || !self.wctx.is_empty() {
            return Err(());
        }
        let f = &self.g.f;
        // TORC_NPU_BUF_MB: the largest weight buffer, in MiB (0: one buffer for all). The Linux fastrpc driver refuses
        // to map one buffer of a whole model's dense products (~900 MiB on a 35B), so there the default is 256.
        let cap_mb = crate::switches::num::<usize>("TORC_NPU_BUF_MB").unwrap_or(if cfg!(windows) { 0 } else { 256 });
        let cap = if cap_mb == 0 { usize::MAX } else { cap_mb << 20 };
        // consecutive weights, in pieces of at most cap bytes (a weight larger than cap gets a piece of its own)
        let mut pieces: Vec<std::ops::Range<usize>> = Vec::new();
        let (mut start, mut sum) = (0, 0usize);
        for (i, w) in self.w.iter().enumerate() {
            // SAFETY: a plain call
            let nb = unsafe { (f.ggml_row_size)(w.ty, w.cols as i64) } * w.wide();
            if i > start && sum + nb > cap {
                pieces.push(start..i);
                (start, sum) = (i, 0);
            }
            sum += nb;
        }
        pieces.push(start..self.w.len());
        // TORC_NPU_MAX_MB: the most weight bytes to put on the NPU at all, in MiB (0, the default: no limit). The
        // weights go up in the order they were recorded (the dense products, then the hot experts), and the pieces
        // past the limit are left out: their weights stay on the CPU. For a driver that maps every buffer inside a
        // small address window (the Linux fastrpc driver's is 32 bits on some chips), where one buffer too many
        // fails and takes the session with it.
        let max_mb = crate::switches::num::<usize>("TORC_NPU_MAX_MB").unwrap_or(0);
        if max_mb > 0 {
            let mut used = 0usize;
            let mut keep = 0;
            for r in &pieces {
                let nb: usize = self.w[r.clone()]
                    .iter()
                    // SAFETY: a plain call
                    .map(|w| unsafe { (f.ggml_row_size)(w.ty, w.cols as i64) } * w.wide())
                    .sum();
                if keep > 0 && used + nb > max_mb << 20 {
                    break;
                }
                used += nb;
                keep += 1;
            }
            if keep < pieces.len() {
                let left = self.w.len() - pieces[keep].start;
                eprintln!("npu: TORC_NPU_MAX_MB={max_mb}: {left} of {} weights stay on the CPU", self.w.len());
                pieces.truncate(keep);
            }
        }
        for r in pieces {
            let ctx = self.g.meta_ctx(r.len() + 1, false);
            if ctx.is_null() {
                return Err(());
            }
            self.wctx.push(ctx);
            // SAFETY: tensors of this context; the sources hold their matrices (by weight's contract)
            unsafe {
                for w in &mut self.w[r] {
                    w.t = (f.ggml_new_tensor_2d)(ctx, w.ty, w.cols as i64, w.wide() as i64);
                }
                // an exception here (a buffer the driver will not map) means no NPU, not the end of the run
                let buft = self.g.buft;
                let alloc = || (f.ggml_backend_alloc_ctx_tensors_from_buft)(ctx, buft);
                let buf = ggml::load_call("a weight buffer was made", alloc)
                    .map_err(|e| eprintln!("npu: weight buffer refused: {e}"))?;
                if buf.is_null() {
                    return Err(());
                }
                self.wbuf.push(buf);
                // before the copies, because the HTP repacks weights as they go in
                (f.ggml_backend_buffer_set_usage)(buf, ggml::USAGE_WEIGHTS);
            }
        }
        if self.verbose && self.wbuf.len() > 1 {
            eprintln!("npu: weights in {} buffers of at most {cap_mb} MiB", self.wbuf.len());
        }
        let mut bytes = 0;
        for i in 0..self.w.len() {
            // left out by TORC_NPU_MAX_MB: no tensor, so not on the NPU
            if self.w[i].t.is_null() {
                self.w[i].ok = false;
                continue;
            }
            let ok = [64, 256, 512].iter().all(|&n| self.supports(i, n));
            self.w[i].ok = ok;
            let w = &self.w[i];
            if !ok {
                if self.verbose {
                    eprintln!("npu: weight {i} (type {}, {}x{}) not supported, stays on the CPU", w.ty, w.rows, w.cols);
                }
                continue;
            }
            // SAFETY: the tensor is in the weights' buffer, and src holds nbytes of its type (or the Q4_0 it comes
            // from)
            unsafe {
                let nb = (f.ggml_nbytes)(w.t);
                if w.from_q4 {
                    let blocks = w.rows * (w.cols / 32);
                    let q = std::slice::from_raw_parts(w.src, blocks * 18);
                    let mut tmp = vec![0u8; blocks * 34];
                    for (o, i) in tmp.chunks_exact_mut(34).zip(q.chunks_exact(18)) {
                        o[..2].copy_from_slice(&i[..2]);
                        for k in 0..16 {
                            o[2 + k] = ((i[2 + k] & 15) as i8 - 8) as u8;
                            o[18 + k] = ((i[2 + k] >> 4) as i8 - 8) as u8;
                        }
                    }
                    let tmp = tmp.repeat(w.times);
                    let src = tmp.as_ptr().cast();
                    ggml::load_call("a weight was uploaded", || (f.ggml_backend_tensor_set)(w.t, src, 0, nb))
                        .map_err(|e| eprintln!("npu: weight upload: {e}"))?;
                } else if w.times > 1 {
                    let tmp = std::slice::from_raw_parts(w.src, nb / w.times).repeat(w.times);
                    let set = || (f.ggml_backend_tensor_set)(w.t, tmp.as_ptr().cast(), 0, nb);
                    ggml::load_call("a weight was uploaded", set).map_err(|e| eprintln!("npu: weight upload: {e}"))?;
                } else {
                    let set = || (f.ggml_backend_tensor_set)(w.t, w.src.cast(), 0, nb);
                    ggml::load_call("a weight was uploaded", set).map_err(|e| eprintln!("npu: weight upload: {e}"))?;
                }
                bytes += nb;
            }
        }
        self.uploaded = bytes;
        Ok((bytes, t0.elapsed().as_secs_f64()))
    }

    /// Whether weight id made it onto the NPU (the backend supports its type and shape).
    pub fn ok(&self, id: i32) -> bool {
        id >= 0 && (id as usize) < self.w.len() && self.w[id as usize].ok
    }

    /// Whether weight id is on the NPU with its own rows only, so that its product's rows lie one after another.
    fn whole(&self, id: i32) -> bool {
        self.ok(id) && self.w[id as usize].times == 1
    }

    /// The feed-forward groups' activation: GEGLU (gemma4) when on, SwiGLU when off. Returns false when the backend
    /// does not take GEGLU, and SwiGLU stays.
    pub fn set_geglu(&mut self, on: bool) -> bool {
        if !on {
            self.geglu = false;
            return true;
        }
        let f = &self.g.f;
        let c = self.g.meta_ctx(4, false);
        if c.is_null() {
            return false;
        }
        // SAFETY: a metadata context made here
        let ok = unsafe {
            let a = (f.ggml_new_tensor_2d)(c, ggml::F32, 768, 64);
            let b = (f.ggml_new_tensor_2d)(c, ggml::F32, 768, 64);
            let ok = (f.ggml_backend_supports_op)(self.g.be, (f.ggml_geglu_split)(c, a, b));
            (f.ggml_free)(c);
            ok
        };
        self.geglu = ok;
        ok
    }

    /// The feed-forward groups' activation as Inkling's SITU with these constants. Returns false, leaving the
    /// activation as it was, when the backend does not take tanh or mul.
    pub fn set_situ(&mut self, beta: f32, lb: f32) -> bool {
        let f = &self.g.f;
        // room for the five objects below (a context too small for them aborts in ggml)
        let c = self.g.meta_ctx(8, false);
        if c.is_null() {
            return false;
        }
        // SAFETY: a metadata context made here
        let ok = unsafe {
            let a = (f.ggml_new_tensor_2d)(c, ggml::F32, 768, 64);
            let b = (f.ggml_new_tensor_2d)(c, ggml::F32, 768, 64);
            let ok = (f.ggml_backend_supports_op)(self.g.be, (f.ggml_tanh)(c, a))
                && (f.ggml_backend_supports_op)(self.g.be, (f.ggml_mul)(c, a, b))
                && (f.ggml_backend_supports_op)(self.g.be, (f.ggml_add)(c, a, b));
            (f.ggml_free)(c);
            ok
        };
        if ok {
            self.situ = Some((beta, lb));
        }
        ok
    }

    /// Gives a graph its memory. ggml's allocator keeps the plan of the last graph and gives the next one the same
    /// places when both have as many nodes and leaves and no tensor is larger, whatever the edges between them: two
    /// tensors that are needed at once could then share memory. So a graph whose shape is not the last one's is
    /// reserved (planned) first. `shape` is all that a plan depends on: the kind of graph and its sizes.
    ///
    /// # Safety
    /// gf is a graph of this session, not yet allocated, and none is in flight.
    unsafe fn place(g: &Ggml, galloc: Alloc, planned: &mut Vec<usize>, shape: Vec<usize>, gf: Graph) -> Placed {
        let (reserve, alloc) = (g.f.ggml_gallocr_reserve, g.f.ggml_gallocr_alloc_graph);
        let known = *planned == shape;
        // SAFETY: within this function's contract
        let r = ggml::call("a graph was given its memory", || unsafe {
            (known || reserve(galloc, gf)) && alloc(galloc, gf)
        });
        // a plan that failed is not one to go by
        *planned = if r == Ok(true) { shape } else { Vec::new() };
        r
    }

    /// Starts the groups as one graph, so the NPU works while the caller does; [`Npu::finish`] waits and writes the
    /// outputs. Returns false, with nothing started, when the graph cannot be made (the caller then computes on the
    /// CPU).
    ///
    /// # Safety
    /// The inputs may be freed after this returns, but every output pointer must stay valid, and untouched by anything
    /// else, until finish returns.
    pub unsafe fn begin(&mut self, g: &[NpuGroup]) -> bool {
        if self.busy || g.is_empty() || self.broken.is_some() {
            return false;
        }
        let ffn_nodes = if self.situ.is_some() { 14 } else { 4 };
        let nodes: usize = g.iter().map(|x| 1 + x.n_mm + if x.ffn_y.is_null() { 0 } else { ffn_nodes }).sum();
        if nodes > GRAPH {
            return false;
        }
        // SAFETY: the caller's groups (by this function's contract)
        let mms = |x: &NpuGroup| unsafe { std::slice::from_raw_parts(x.mm, x.n_mm) };
        for x in g {
            if mms(x).iter().any(|m| !self.ok(m.w)) || !x.ffn_y.is_null() && x.ffn.iter().any(|&id| !self.whole(id)) {
                return false;
            }
        }
        let f = &self.g.f;
        let tb = Instant::now();
        let c = self.g.meta_ctx(GRAPH, true);
        if c.is_null() {
            return false;
        }
        self.out.clear();
        let mut xs = Vec::with_capacity(g.len());
        // each group's sizes, for place. The activation is one choice for the whole run, made before the first graph
        // that uses it, so it takes one number
        let mut shape = vec![1 + self.situ.map_or(self.geglu as usize, |s| if s.1 > 0.0 { 2 } else { 3 })];
        // SAFETY: tensors of this context over the uploaded weights; the inputs hold n x cols floats
        unsafe {
            let gf = (f.ggml_new_graph_custom)(c, GRAPH, false);
            for x in g {
                let xt = (f.ggml_new_tensor_2d)(c, ggml::F32, x.cols as i64, x.n as i64);
                (f.ggml_set_input)(xt);
                xs.push(xt);
                let ffn = !x.ffn_y.is_null();
                shape.extend([x.cols, x.n, x.n_mm, ffn as usize]);
                if ffn {
                    shape.extend(x.ffn.map(|id| self.w[id as usize].rows));
                }
                for m in mms(x) {
                    let w = &self.w[m.w as usize];
                    shape.push(w.rows);
                    let y = (f.ggml_mul_mat)(c, w.t, xt);
                    (f.ggml_set_output)(y);
                    (f.ggml_build_forward_expand)(gf, y);
                    self.out.push(Out {
                        t: y,
                        y: m.y,
                        rows: w.rows,
                        n: x.n,
                        stride: if m.y_stride == 0 { w.rows } else { m.y_stride },
                        wide: w.wide(),
                    });
                }
                if ffn {
                    let gate = (f.ggml_mul_mat)(c, self.w[x.ffn[0] as usize].t, xt);
                    let up = (f.ggml_mul_mat)(c, self.w[x.ffn[1] as usize].t, xt);
                    let h = if let Some((beta, lb)) = self.situ {
                        // SITU from tanh alone: sigmoid(g) = (1 + tanh(g / 2)) / 2, so with A = tanh(g / beta) x
                        // tanh(u / lb) the activation is (beta lb / 2) (A + A tanh(g / 2)) (lb = 0: u in place of lb
                        // tanh(u / lb), and beta / 2 outside)
                        let tg = (f.ggml_tanh)(c, (f.ggml_scale)(c, gate, 1.0 / beta));
                        let tu = if lb > 0.0 { (f.ggml_tanh)(c, (f.ggml_scale)(c, up, 1.0 / lb)) } else { up };
                        let a = (f.ggml_mul)(c, tg, tu);
                        let s = (f.ggml_tanh)(c, (f.ggml_scale)(c, gate, 0.5));
                        let both = (f.ggml_add)(c, a, (f.ggml_mul)(c, a, s));
                        (f.ggml_scale)(c, both, 0.5 * beta * if lb > 0.0 { lb } else { 1.0 })
                    } else if self.geglu {
                        (f.ggml_geglu_split)(c, gate, up)
                    } else {
                        (f.ggml_swiglu_split)(c, gate, up)
                    };
                    let d = &self.w[x.ffn[2] as usize];
                    let y = (f.ggml_mul_mat)(c, d.t, h);
                    (f.ggml_set_output)(y);
                    (f.ggml_build_forward_expand)(gf, y);
                    self.out.push(Out { t: y, y: x.ffn_y, rows: d.rows, n: x.n, stride: d.rows, wide: d.wide() });
                }
            }
            match Self::place(&self.g, self.galloc, &mut self.planned, shape, gf) {
                Ok(true) => {}
                Ok(false) => {
                    (f.ggml_free)(c);
                    return false;
                }
                Err(e) => {
                    (f.ggml_free)(c);
                    self.fail(e);
                    return false;
                }
            }
            let tc = Instant::now();
            self.build_s += (tc - tb).as_secs_f64();
            // (tensor, source, bytes); with the pool (set_par) and ggml_get_data, the graph's own tensors (gallocr's,
            // never tiled weights) are written straight at their host addresses in pieces over the pool: what
            // ggml_backend_tensor_set does for them is one memcpy, but it is not safe to call from several threads
            // (heap corruption on GenieX 0.13)
            let jobs: Vec<(usize, usize, usize)> =
                g.iter().zip(&xs).map(|(x, &xt)| (xt as usize, x.x as usize, (f.ggml_nbytes)(xt))).collect();
            let total: usize = jobs.iter().map(|j| j.2).sum();
            match (self.par.filter(|_| total >= PAR_MIN), self.g.get_data) {
                (Some(par), Some(gd)) => {
                    let pieces: Vec<(usize, usize, usize)> = pieces_of(&jobs)
                        .into_iter()
                        .map(|(t, src, off, len)| (gd(t as T) as usize + off, src + off, len))
                        .collect();
                    // SAFETY: each piece is a distinct byte range of a tensor of this graph (allocated above), from
                    // the caller's input
                    par(pieces.len(), &|i| {
                        let (dst, src, len) = pieces[i];
                        std::ptr::copy_nonoverlapping(src as *const u8, dst as *mut u8, len);
                    });
                }
                _ => {
                    let set = ggml::call("a graph's inputs were copied", || {
                        for &(t, src, len) in &jobs {
                            (f.ggml_backend_tensor_set)(t as T, src as *const std::ffi::c_void, 0, len);
                        }
                    });
                    if let Err(e) = set {
                        (f.ggml_free)(c);
                        self.fail(e);
                        return false;
                    }
                }
            }
            self.copy_in_s += tc.elapsed().as_secs_f64();
            let free = f.ggml_free;
            if !self.queue(gf, Kind::Plain) {
                // its memory may go once whatever was queued of it is done
                if self.drain() {
                    free(c);
                }
                return false;
            }
        }
        self.gctx = c;
        self.busy = true;
        self.graphs += 1;
        // the backend only queues the graph; the helper flushes it to the DSP and waits
        if !self.waiter.start() {
            self.give_up("the thread that waits for it has ended".into());
            return false;
        }
        true
    }

    /// Queues a graph on the backend, which does not wait for it. False when it could not be. On the caller's thread,
    /// so watched rather than waited for: it does no more than hand the graph over, unless the DSP's queue is full.
    fn queue(&mut self, gf: Graph, kind: Kind) -> bool {
        let (run, be) = (self.g.f.ggml_backend_graph_compute_async, self.g.be);
        count_graph(kind);
        // guarded: a weight buffer is mapped to the DSP when a graph first uses it, and a refused map throws
        let r = ggml::call("a graph was queued", || {
            if test_fail(TestFail::Stuck) {
                wait::park()
            }
            // SAFETY: a graph of begin's, mix_open's or a layer's, allocated, on the session it was made for
            unsafe { run(be, gf) }
        });
        match r {
            Ok(rc) => rc == 0,
            Err(e) => {
                self.fail(e);
                false
            }
        }
    }

    /// After a graph that could not be queued whole: waits for what was, on the helper, so with the limit. False when
    /// that wait did not end either: then nothing may be freed.
    fn drain(&mut self) -> bool {
        if self.waiter.start() {
            self.wait();
        } else {
            self.give_up("the thread that waits for it has ended".into());
        }
        !self.lost
    }

    /// Waits for the helper to say that the graph is done, at most TORC_NPU_WAIT_S. False when it threw (fail) or gave
    /// no answer (give_up).
    fn wait(&mut self) -> bool {
        let t0 = Instant::now();
        let r = self.waiter.wait();
        self.wait_s += t0.elapsed().as_secs_f64();
        match r {
            Ok(()) => return true,
            Err(Fault::Threw(e)) => self.fail(e),
            Err(Fault::Lost(e)) => self.give_up(e),
        }
        false
    }

    /// Waits for the graph begin started and writes its outputs. Returns false when nothing was started, or the graph
    /// or a copy failed, or the NPU did not answer in time: the outputs are then not to be read, and nothing writes to
    /// them after this.
    pub fn finish(&mut self) -> bool {
        // a layer graph in flight is rec_finish's to collect
        if !self.busy || self.rec_pend.is_some() {
            return false;
        }
        if !self.mix_gf.is_null() {
            // a mixer graph left open is not begin's: nothing is in flight to wait for
            self.mix_close();
            return false;
        }
        let mut synced = self.wait();
        if self.lost {
            return false;
        }
        if synced && self.test_map.is_some_and(|cap| self.uploaded > cap) {
            self.fail("buffer mapping refused (the TORC_NPU_TEST_MAP_MB test)".into());
            synced = false;
        }
        if !synced {
            // nothing to read: the graph did not run (its outputs are not written, so the caller must not read them)
            // SAFETY: the graph's context, no longer in flight
            unsafe { (self.g.f.ggml_free)(self.gctx) };
            self.gctx = std::ptr::null_mut();
            self.busy = false;
            return false;
        }
        let tc = Instant::now();
        let f = &self.g.f;
        let mut got = Ok(());
        let total: usize = self.out.iter().map(|o| o.rows * o.n * 4).sum();
        if let (Some(par), Some(gd)) = (self.par.filter(|_| total >= PAR_MIN), self.g.get_data) {
            // pieces of whole token rows, read straight from the outputs' host addresses (see begin) into y
            let mut pieces: Vec<(usize, usize, usize, usize, usize, usize, usize)> = Vec::new();
            for o in &self.out {
                // SAFETY: an output tensor of the graph, allocated
                let src = unsafe { gd(o.t) } as usize;
                let per = (PIECE / (o.rows * 4)).max(1);
                let mut v = 0;
                while v < o.n {
                    let k = per.min(o.n - v);
                    pieces.push((src, o.y as usize, o.rows, o.stride, o.wide, v, k));
                    v += k;
                }
            }
            // SAFETY: the graph is computed (the helper synchronised); each piece writes its own token rows of y, which
            // holds n rows at stride (begin's contract)
            par(pieces.len(), &|i| unsafe {
                let (src, y, rows, stride, wide, v0, k) = pieces[i];
                let (src, y) = (src as *const f32, y as *mut f32);
                if stride == rows && wide == rows {
                    std::ptr::copy_nonoverlapping(src.add(v0 * rows), y.add(v0 * rows), k * rows);
                } else {
                    for v in v0..v0 + k {
                        std::ptr::copy_nonoverlapping(src.add(v * wide), y.add(v * stride), rows);
                    }
                }
            });
        } else {
            let (out, stage) = (&self.out, &mut self.stage);
            got = ggml::call("a graph's outputs were copied", || {
                for o in out {
                    // SAFETY: the outputs are the graph's, and computed (the helper synchronised); y holds n rows at
                    // stride (by begin's contract)
                    unsafe {
                        if o.stride == o.rows && o.wide == o.rows {
                            (f.ggml_backend_tensor_get)(o.t, o.y.cast(), 0, o.rows * o.n * 4);
                            continue;
                        }
                        let need = o.wide * o.n;
                        if stage.len() < need {
                            stage.resize(need, 0.0);
                        }
                        (f.ggml_backend_tensor_get)(o.t, stage.as_mut_ptr().cast(), 0, need * 4);
                        for v in 0..o.n {
                            std::ptr::copy_nonoverlapping(
                                stage.as_ptr().add(v * o.wide),
                                o.y.add(v * o.stride),
                                o.rows,
                            );
                        }
                    }
                }
            });
        }
        self.copy_out_s += tc.elapsed().as_secs_f64();
        // SAFETY: the graph's context, no longer in flight
        unsafe { (f.ggml_free)(self.gctx) };
        self.gctx = std::ptr::null_mut();
        self.busy = false;
        if let Err(e) = got {
            self.fail(e);
            return false;
        }
        true
    }

    /// Marks the session as not to be used again: a call into ggml threw, or never came back (msg says which). Said
    /// once.
    fn fail(&mut self, msg: String) {
        if self.broken.is_none() {
            eprintln!("npu: stopped using the NPU (the work already on it fails; later work goes to the CPU): {msg}");
            self.broken = Some(msg);
        }
    }

    /// fail, when the helper has not come back: it may still be using the session, the graph in flight and every
    /// buffer, and the NPU may still write to the graph's own memory. So all of that stays as it is until the process
    /// ends, which costs one session's memory, and no other session is opened. The caller's buffers are free at once:
    /// the NPU never sees them (inputs are copied in and outputs out).
    fn give_up(&mut self, msg: String) {
        self.fail(msg);
        self.lost = true;
        wait::set_stopped();
        self.gctx = std::ptr::null_mut();
        self.mix_gf = std::ptr::null_mut();
        self.out.clear();
        self.busy = false;
    }

    /// Why the NPU is no longer used, once a call into ggml has thrown or the NPU has stopped answering (see fail).
    pub fn broken(&self) -> Option<&str> {
        self.broken.as_deref()
    }

    /// A hyper-connection mixer as one graph, with its input and outputs used in place (no copy in or out):
    /// g = up silu(inv down x), with silu from tanh (z (1 + tanh(z / 2)) / 2: the ops the backend takes), and
    /// inj = inject x when inj >= 0. Nothing is computed yet: the caller writes the n x cols input at the returned x,
    /// calls mix_compute, reads g and inj (and x again) in place, then calls mix_close. None, with nothing opened, when
    /// a graph is in flight, the library gives no host addresses, the backend does not take the ops or the graph cannot
    /// be made. (Product tensors used in place in the NPU's buffer is abliter8's Qwen4Snap35B, IP-549 step 12; MIT.)
    ///
    /// # Safety
    /// The returned pointers are only valid until mix_close, and x must be written before mix_compute.
    pub unsafe fn mix_open(&mut self, down: i32, up: i32, inj: i32, cols: usize, n: usize, inv: f32) -> Option<MixIo> {
        let gd = self.g.get_data?;
        if self.busy || self.broken.is_some() || !self.whole(down) || !self.whole(up) || (inj >= 0 && !self.ok(inj)) {
            return None;
        }
        let f = &self.g.f;
        if self.mix_ok.is_none() {
            let c = self.g.meta_ctx(8, false);
            if c.is_null() {
                return None;
            }
            // SAFETY: a metadata context made here
            let ok = unsafe {
                let a = (f.ggml_new_tensor_2d)(c, ggml::F32, 768, 64);
                let b = (f.ggml_new_tensor_2d)(c, ggml::F32, 768, 64);
                let ok = (f.ggml_backend_supports_op)(self.g.be, (f.ggml_tanh)(c, a))
                    && (f.ggml_backend_supports_op)(self.g.be, (f.ggml_mul)(c, a, b))
                    && (f.ggml_backend_supports_op)(self.g.be, (f.ggml_add)(c, a, b))
                    && (f.ggml_backend_supports_op)(self.g.be, (f.ggml_scale)(c, a, 0.5));
                (f.ggml_free)(c);
                ok
            };
            self.mix_ok = Some(ok);
        }
        if self.mix_ok != Some(true) {
            return None;
        }
        let tb = Instant::now();
        let c = self.g.meta_ctx(GRAPH, true);
        if c.is_null() {
            return None;
        }
        // SAFETY: tensors of this context over the uploaded weights
        let io = unsafe {
            let gf = (f.ggml_new_graph_custom)(c, GRAPH, false);
            let xt = (f.ggml_new_tensor_2d)(c, ggml::F32, cols as i64, n as i64);
            (f.ggml_set_input)(xt);
            // an output too, so that the allocator never gives its memory to a later node: the caller reads it back
            (f.ggml_set_output)(xt);
            // the inject product goes first: after the up product, GenieX 0.13 can give one of its rows wrong
            let ij = if inj >= 0 {
                let ij = (f.ggml_mul_mat)(c, self.w[inj as usize].t, xt);
                (f.ggml_set_output)(ij);
                (f.ggml_build_forward_expand)(gf, ij);
                ij
            } else {
                std::ptr::null_mut()
            };
            let z = (f.ggml_scale)(c, (f.ggml_mul_mat)(c, self.w[down as usize].t, xt), inv);
            let t = (f.ggml_tanh)(c, (f.ggml_scale)(c, z, 0.5));
            let act = (f.ggml_scale)(c, (f.ggml_add)(c, z, (f.ggml_mul)(c, z, t)), 0.5);
            let g = (f.ggml_mul_mat)(c, self.w[up as usize].t, act);
            (f.ggml_set_output)(g);
            (f.ggml_build_forward_expand)(gf, g);
            // (0: a mixer, which no group's shape starts with)
            let mut shape = vec![0, cols, n, self.w[down as usize].rows, self.w[up as usize].rows];
            if inj >= 0 {
                shape.push(self.w[inj as usize].wide());
            }
            match Self::place(&self.g, self.galloc, &mut self.planned, shape, gf) {
                Ok(true) => {}
                Ok(false) => {
                    (f.ggml_free)(c);
                    return None;
                }
                Err(e) => {
                    (f.ggml_free)(c);
                    self.fail(e);
                    return None;
                }
            }
            let at = |t: T| if t.is_null() { std::ptr::null_mut() } else { gd(t) as *mut f32 };
            let inj_stride = if inj >= 0 { self.w[inj as usize].wide() } else { 0 };
            let io = MixIo { x: at(xt), g: at(g), inj: at(ij), inj_stride };
            if io.x.is_null() || io.g.is_null() || (inj >= 0 && io.inj.is_null()) {
                (f.ggml_free)(c);
                return None;
            }
            self.mix_gf = gf;
            io
        };
        self.build_s += tb.elapsed().as_secs_f64();
        self.gctx = c;
        self.busy = true;
        Some(io)
    }

    /// Computes the mixer graph mix_open made and waits for it, at most TORC_NPU_WAIT_S. False when it could not be run
    /// (its outputs are then not to be read; the input is as the caller wrote it, and still there to be read).
    pub fn mix_compute(&mut self) -> bool {
        if !self.busy || self.mix_gf.is_null() {
            return false;
        }
        // the graph of mix_open, its input written by the caller
        if !self.queue(self.mix_gf, Kind::Plain) {
            self.drain();
            return false;
        }
        self.graphs += 1;
        if !self.waiter.start() {
            self.give_up("the thread that waits for it has ended".into());
            return false;
        }
        self.wait()
    }

    /// Ends the mixer graph: its tensors' addresses are no longer valid.
    pub fn mix_close(&mut self) {
        if self.busy && !self.mix_gf.is_null() {
            // SAFETY: the graph's context, not in flight (mix_compute waited)
            unsafe { (self.g.f.ggml_free)(self.gctx) };
            self.gctx = std::ptr::null_mut();
            self.mix_gf = std::ptr::null_mut();
            self.busy = false;
        }
    }

    /// Runs the groups and waits for them.
    ///
    /// # Safety
    /// Every pointer in the groups must be valid for its use (inputs read, outputs written) until this returns.
    pub unsafe fn run(&mut self, g: &[NpuGroup]) -> bool {
        // SAFETY: within this function's contract (its # Safety section above)
        let started = unsafe { self.begin(g) };
        started && self.finish()
    }

    /// Seconds the helper thread spent waiting for started graphs to finish: about the NPU's busy time on them (it
    /// starts waiting when a graph is handed over, so a little of the hand-over counts too).
    pub fn busy_s() -> f64 {
        NPU_BUSY_NS.load(std::sync::atomic::Ordering::Relaxed) as f64 / 1e9
    }

    /// Stages gated feed-forward groups (each n rows of x into ffn_y, with its gate / up / down ids; no products) for
    /// the next rec_begin or att_begin, which adds them to its graph and writes their outputs at rec_finish. False (and
    /// nothing staged) if a group's matrices are not on the NPU or one is not a feed-forward.
    ///
    /// # Safety
    /// Each group's x holds n x cols floats and its ffn_y n x down's rows, valid and untouched until rec_finish returns
    /// (a layer that is run again reads x again).
    pub unsafe fn stage_ffns(&mut self, g: &[NpuGroup]) -> bool {
        self.extra.clear();
        if g.iter().any(|x| x.ffn_y.is_null() || x.n_mm != 0 || x.ffn.iter().any(|&id| !self.whole(id))) {
            return false;
        }
        self.extra.extend_from_slice(g);
        true
    }

    /// Memory of at least `bytes` that the caller and the NPU both use in place. A layer graph (rec_begin with its
    /// mixes, att_begin) whose input lies in it, at a multiple of ARENA_ALIGN, reads it there, and one of whose outputs
    /// goes there is written there by the NPU itself, so nothing is copied. None when it cannot be had: the caller then
    /// uses memory of its own, which the graphs copy from and to.
    ///
    /// The memory is this Npu's, and moves only when a later call asks for more. After a graph that failed, what it was
    /// to write there may hold anything; after one with no answer the NPU may still be writing.
    pub fn arena(&mut self, bytes: usize) -> Option<*mut f32> {
        if let Some(a) = self.shared.as_ref().filter(|a| a.len >= bytes) {
            return Some(a.at as *mut f32);
        }
        if self.busy || self.broken.is_some() || bytes == 0 {
            return None;
        }
        let (gd, _) = (self.g.get_data?, self.g.tensor_alloc?);
        self.free_arena();
        let (f, buft) = (&self.g.f, self.g.buft);
        let c = self.g.meta_ctx(1, false);
        if c.is_null() {
            return None;
        }
        // SAFETY: plain ggml calls on a context of one tensor
        unsafe {
            // room to start at a multiple of ARENA_ALIGN, and at the end for the last input's rows up to 32 of them,
            // which ggml asks of any tensor that could be a weight
            let t = (f.ggml_new_tensor_2d)(c, ggml::F32, (bytes + ARENA_ALIGN + (4 << 20)).div_ceil(4) as i64, 1);
            let alloc = || (f.ggml_backend_alloc_ctx_tensors_from_buft)(c, buft);
            match ggml::call("the shared memory was made", alloc) {
                Ok(b) if !b.is_null() => {
                    let at = (gd(t) as usize).next_multiple_of(ARENA_ALIGN);
                    self.shared = Some(Arena { c, b, at, len: bytes });
                    if at != 0 {
                        return Some(at as *mut f32);
                    }
                    self.free_arena();
                }
                r => {
                    (f.ggml_free)(c);
                    if let Err(e) = r {
                        self.fail(e);
                    }
                }
            }
        }
        None
    }

    /// Leaves the shared memory (arena) to the end of the process, as the caller may still be using it: for a program
    /// that is stopping.
    pub fn leave_arena(&mut self) {
        // (an Arena frees nothing by itself)
        self.shared = None;
    }

    fn free_arena(&mut self) {
        if let Some(a) = self.shared.take() {
            let f = &self.g.f;
            // SAFETY: this object's own, freed once, with no graph in flight
            let _ = ggml::call("the shared memory was freed", || unsafe {
                (f.ggml_backend_buffer_free)(a.b);
                (f.ggml_free)(a.c);
            });
        }
    }

    /// Whether `n` floats at p lie in the arena, where a tensor can be placed.
    pub(super) fn in_arena(&self, p: *const f32, n: usize) -> bool {
        let p = p as usize;
        self.shared.as_ref().is_some_and(|a| p >= a.at && p + n * 4 <= a.at + a.len && p.is_multiple_of(ARENA_ALIGN))
    }

    /// Gives a graph's tensor the place at p when its n floats lie in the arena (in_arena). False when they do not, or
    /// the tensor has a place already (a view): it is then copied.
    ///
    /// # Safety
    /// t is a tensor of n floats (or fewer bytes) of a graph not yet given its memory.
    pub(super) unsafe fn put_at(&self, t: T, p: *const f32, n: usize) -> bool {
        let (Some(a), Some(gd), Some(alloc)) = (&self.shared, self.g.get_data, self.g.tensor_alloc) else {
            return false;
        };
        // SAFETY: within this function's contract; the arena's buffer holds the bytes at p (in_arena)
        unsafe {
            self.in_arena(p, n)
                && gd(t).is_null()
                && matches!(
                    ggml::call("a tensor was given its place", || alloc(a.b, t, p as *mut std::ffi::c_void)),
                    Ok(0)
                )
                && std::ptr::eq(gd(t).cast(), p)
        }
    }

    /// Drops any staged groups a begin did not take (its caller stops there; the buffers they point at may go).
    pub fn unstage(&mut self) {
        self.extra.clear();
    }

    /// (seconds waited for the NPU, graphs run).
    pub fn stats(&self) -> (f64, u64) {
        (self.wait_s, self.graphs)
    }

    /// (seconds building graphs, copying inputs in, copying outputs out).
    pub fn copy_stats(&self) -> (f64, f64, f64) {
        (self.build_s, self.copy_in_s, self.copy_out_s)
    }
}

/// A graph's input copies as pieces of at most PIECE bytes: (tensor, source, offset, bytes).
pub(super) fn pieces_of(jobs: &[(usize, usize, usize)]) -> Vec<(usize, usize, usize, usize)> {
    let mut v = Vec::new();
    for &(t, src, len) in jobs {
        let mut off = 0;
        while off < len {
            let k = PIECE.min(len - off);
            v.push((t, src, off, k));
            off += k;
        }
    }
    v
}

impl Drop for Npu {
    fn drop(&mut self) {
        // a layer graph nobody collected is only waited for. Its outputs stay unwritten, and it is not checked: the
        // check's CPU product runs on the pool, which whoever started the layer may be using (a stop in mid-prompt)
        if let Some(p) = self.rec_pend.take() {
            self.wait();
            self.busy = false;
            if !self.lost {
                // SAFETY: the graph's context, no longer in flight
                unsafe { (self.g.f.ggml_free)(p.c) };
            }
        }
        if self.busy {
            self.finish();
        }
        if self.verbose {
            eprintln!(
                "npu: {} graphs ({} layers run again), {:.3} s waited for; building {:.3} s, inputs in {:.3} s, \
                 outputs out {:.3} s",
                self.graphs, self.again, self.wait_s, self.build_s, self.copy_in_s, self.copy_out_s
            );
        }
        // the helper ends when its channel closes (a lost one is not waited for)
        self.waiter.close();
        if self.lost {
            // it may still be using all of this (give_up)
            return;
        }
        let f = &self.g.f;
        // SAFETY: what this object made, freed once. Guarded: after a refused map the driver may throw again while
        // buffers are let go, and that must not end the process either
        let _ = ggml::load_call("the NPU's buffers were freed", || unsafe {
            (f.ggml_gallocr_free)(self.galloc);
            for &b in &self.wbuf {
                (f.ggml_backend_buffer_free)(b);
            }
            for (c, b) in self.konst.values().map(|k| (k.0, k.1)).chain(self.shared.iter().map(|a| (a.c, a.b))) {
                (f.ggml_backend_buffer_free)(b);
                (f.ggml_free)(c);
            }
            for &c in &self.wctx {
                (f.ggml_free)(c);
            }
        });
        // SAFETY: closed once, here, and not used after
        unsafe { ManuallyDrop::drop(&mut self.g) };
    }
}

#[cfg(test)]
mod tests {
    use super::super::fake::{self, Act, Dsp};
    use super::*;

    const COLS: usize = 4;
    const ROWS: usize = 3;
    const N: usize = 2;

    /// Numbers that are different everywhere and small.
    pub(super) fn some(n: usize, seed: usize) -> Vec<f32> {
        (0..n).map(|i| ((i * 7 + seed * 3) % 11) as f32 / 8.0 - 0.6).collect()
    }

    /// An Npu on `d` that waits a second at most, with weights 0 to 3: three of ROWS x COLS and one of COLS x ROWS.
    fn npu(d: &'static Dsp) -> Npu {
        npu_wide(d, 1)
    }

    /// npu, with rows of fewer than `wide` values repeated.
    fn npu_wide(d: &'static Dsp, wide: usize) -> Npu {
        let mut p = Npu::on(fake::open(d), Some(1)).unwrap();
        p.wide = wide;
        let w: Vec<Vec<f32>> = (0..4).map(|i| some(ROWS * COLS, i)).collect();
        for (i, w) in w.iter().enumerate() {
            let (rows, cols) = if i == 3 { (COLS, ROWS) } else { (ROWS, COLS) };
            // SAFETY: w outlives the upload just below
            assert_eq!(unsafe { p.weight(0, w.as_ptr().cast(), rows, cols) }, Some(i as i32));
        }
        assert!(p.upload().is_ok() && (0..4).all(|i| p.ok(i)));
        p
    }

    fn product(w: &[f32], x: &[f32], rows: usize, cols: usize) -> Vec<f32> {
        let row = |r: usize| &w[r * cols..(r + 1) * cols];
        let dot = |r: usize, x: &[f32]| row(r).iter().zip(x).map(|(a, b)| a * b).sum::<f32>();
        x.chunks_exact(cols).flat_map(|x| (0..rows).map(move |r| dot(r, x))).collect()
    }

    /// The products of weights 0 and 1 over x, as one group. The outputs must outlive finish.
    fn group(x: &[f32], mm: &[NpuMm]) -> [NpuGroup; 1] {
        let (n, n_mm) = (x.len() / COLS, mm.len());
        [NpuGroup { x: x.as_ptr(), cols: COLS, n, mm: mm.as_ptr(), n_mm, ffn: [-1; 3], ffn_y: std::ptr::null_mut() }]
    }

    fn run(p: &mut Npu, x: &[f32], y: &mut [Vec<f32>; 2]) -> bool {
        let [y0, y1] = y;
        let mm = [NpuMm { w: 0, y: y0.as_mut_ptr(), y_stride: 0 }, NpuMm { w: 1, y: y1.as_mut_ptr(), y_stride: ROWS }];
        // SAFETY: x and both outputs live across the call
        unsafe { p.run(&group(x, &mm)) }
    }

    fn outputs() -> [Vec<f32>; 2] {
        [vec![9.0; N * ROWS], vec![9.0; N * ROWS]]
    }

    #[test]
    fn a_graphs_outputs_land_and_everything_is_freed_once() {
        let d = fake::dsp(&[]);
        let mut p = npu(d);
        let (x, mut y) = (some(N * COLS, 5), outputs());
        assert!(run(&mut p, &x, &mut y));
        assert_eq!(y[0], product(&some(ROWS * COLS, 0), &x, ROWS, COLS));
        assert_eq!(y[1], product(&some(ROWS * COLS, 1), &x, ROWS, COLS));
        // a feed-forward beside it
        let mut yf = vec![9.0; N * COLS];
        let mut g = group(&x, &[]);
        (g[0].ffn, g[0].ffn_y) = ([0, 1, 3], yf.as_mut_ptr());
        // SAFETY: x and yf live across the call
        assert!(unsafe { p.run(&g) });
        let h: Vec<f32> = y[0].iter().zip(&y[1]).map(|(g, u)| g / (1.0 + (-g).exp()) * u).collect();
        assert_eq!(yf, product(&some(ROWS * COLS, 3), &h, COLS, ROWS));
        assert_eq!((p.broken(), p.stats().1), (None, 2));
        drop(p);
        assert_eq!((d.count("free buffer"), d.count("free allocator"), d.count("close")), (1, 1, 1));
        assert_eq!(fake::contexts(), 0);
    }

    #[test]
    fn a_narrow_products_own_values_land() {
        // 3 rows go up 86 times, which is 258: the width need not divide WIDE
        let mut p = npu_wide(fake::dsp(&[]), WIDE);
        assert_eq!((p.w[0].wide(), p.w[3].wide()), (258, 256));
        let (x, mut y) = (some(N * COLS, 5), outputs());
        assert!(run(&mut p, &x, &mut y));
        assert_eq!(y[0], product(&some(ROWS * COLS, 0), &x, ROWS, COLS));
        assert_eq!(y[1], product(&some(ROWS * COLS, 1), &x, ROWS, COLS));
        // where its product feeds another matrix it does not fit, and the graph is refused
        let mut yf = vec![9.0; N * COLS];
        let mut g = group(&x, &[]);
        (g[0].ffn, g[0].ffn_y) = ([0, 1, 3], yf.as_mut_ptr());
        // SAFETY: x and yf live across the calls
        assert!(unsafe { !p.run(&g) && !p.stage_ffns(&g) && p.mix_open(0, 3, -1, COLS, N, 0.5).is_none() });
        assert_eq!(p.broken(), None);
    }

    #[test]
    fn an_npu_that_stops_answering_leaves_the_work_to_the_cpu() {
        let d = fake::dsp(&[Act::Done, Act::Silent]);
        let mut p = npu(d);
        let (x, mut y) = (some(N * COLS, 5), outputs());
        assert!(run(&mut p, &x, &mut y));
        let mut y = outputs();
        assert!(!run(&mut p, &x, &mut y));
        assert_eq!(y, outputs(), "nothing is written for a graph with no answer");
        assert!(p.broken().is_some_and(|e| e.contains("TORC_NPU_WAIT_S")), "{:?}", p.broken());
        assert!(stopped());
        // nothing is started again, and what was asked for returns at once
        assert!(!run(&mut p, &x, &mut y) && !p.finish());
        // SAFETY: nothing is opened
        assert!(unsafe { p.mix_open(0, 3, -1, COLS, N, 1.0) }.is_none());
        assert_eq!(d.count("queue"), 2);
        // the thread that waits is still inside ggml: nothing it may use is freed (the weights' context and the
        // graph's are left too)
        drop(p);
        assert_eq!((d.count("free buffer"), d.count("free allocator"), d.count("close")), (0, 0, 0));
        assert_eq!(fake::contexts(), 2);
    }

    #[test]
    fn a_graph_ggml_gives_up_on_does_not_end_the_process() {
        let d = fake::dsp(&[Act::Abort]);
        let mut p = npu(d);
        let (x, mut y) = (some(N * COLS, 5), outputs());
        assert!(!run(&mut p, &x, &mut y));
        assert_eq!((p.broken(), y), (Some("ggml gave up (the TORC_NPU_TEST_FAIL test)"), outputs()));
        // the thread is held inside ggml, as with an NPU that never answers
        drop(p);
        assert_eq!((d.count("close"), fake::contexts()), (0, 2));
    }

    #[cfg(npu_guard)]
    #[test]
    fn an_exception_stops_the_npu_and_its_session_is_closed() {
        let d = fake::dsp(&[Act::Throw]);
        let mut p = npu(d);
        let (x, mut y) = (some(N * COLS, 5), outputs());
        assert!(!run(&mut p, &x, &mut y));
        assert!(p.broken().is_some() && y == outputs());
        assert!(!run(&mut p, &x, &mut y));
        assert_eq!(d.count("queue"), 1);
        // the thread that waits is back, so everything is freed, and load can open the NPU again
        drop(p);
        assert_eq!((d.count("free buffer"), d.count("free allocator"), d.count("close")), (1, 1, 1));
        assert_eq!(fake::contexts(), 0);
    }

    #[test]
    fn a_wrong_tile_of_a_wide_row_is_left_out() {
        let own = [1.5, -2.0, 0.25, 9.0];
        let right = own.repeat(64);
        for tile in 0..8 {
            let mut row = right.clone();
            row[tile * TILE..(tile + 1) * TILE].fill(7.0);
            assert_eq!(agreed(&row, 4), own, "tile {tile} wrong");
        }
        assert_eq!(agreed(&right, 4), own);
        // too short for three tiles, or values that do not fill one evenly: the first are taken as they are
        assert_eq!(agreed(&right[..32], 4), own);
        assert_eq!(agreed(&[1.0, 2.0, 3.0], 3), [1.0, 2.0, 3.0]);
    }

    #[test]
    fn a_silent_mixers_input_can_still_be_read() {
        let d = fake::dsp(&[Act::Done, Act::Silent]);
        let mut p = npu(d);
        let x = some(N * COLS, 5);
        for answered in [true, false] {
            // SAFETY: x is written before the compute, and read while the graph is open or its memory is left alone
            unsafe {
                let io = p.mix_open(0, 3, 1, COLS, N, 0.5).unwrap();
                std::ptr::copy_nonoverlapping(x.as_ptr(), io.x, x.len());
                assert_eq!(p.mix_compute(), answered);
                assert_eq!(std::slice::from_raw_parts(io.x, x.len()), x);
                if answered {
                    let inj = product(&some(ROWS * COLS, 1), &x, ROWS, COLS);
                    for (r, row) in inj.chunks_exact(ROWS).enumerate() {
                        assert_eq!(std::slice::from_raw_parts(io.inj.add(r * io.inj_stride), ROWS), row);
                    }
                }
            }
            p.mix_close();
        }
        assert!(p.broken().is_some());
        // SAFETY: nothing is opened
        assert!(unsafe { p.mix_open(0, 3, 1, COLS, N, 0.5) }.is_none());
        drop(p);
        assert_eq!((d.count("free buffer"), d.count("close"), fake::contexts()), (0, 0, 2));
    }

    #[test]
    fn a_graph_that_cannot_be_queued_is_drained_first() {
        let d = fake::dsp(&[Act::Done, Act::Done, Act::Silent]);
        let mut p = npu(d);
        let (x, mut y) = (some(N * COLS, 5), outputs());
        *d.refuse.lock().unwrap() = 1;
        assert!(!run(&mut p, &x, &mut y));
        // waited for, freed (only the weights' context is left), and the NPU is used again
        assert_eq!((d.count("queue"), d.count("wait"), fake::contexts(), p.broken()), (1, 1, 1, None));
        *d.refuse.lock().unwrap() = 0;
        assert!(run(&mut p, &x, &mut y));
        // and when the wait for it has no answer either, its memory is left alone
        *d.refuse.lock().unwrap() = 1;
        assert!(!run(&mut p, &x, &mut y));
        assert!(p.broken().is_some());
        drop(p);
        assert_eq!((d.count("close"), fake::contexts()), (0, 2));
    }

    #[test]
    fn a_graph_of_another_shape_is_planned_first() {
        let d = fake::dsp(&[]);
        let mut p = npu(d);
        let (x, mut y) = (some(N * COLS, 5), outputs());
        let mixer = |p: &mut Npu| {
            // SAFETY: only opened and closed
            assert!(unsafe { p.mix_open(0, 3, -1, COLS, N, 0.5) }.is_some());
            p.mix_close();
        };
        // the same shape twice is planned once
        assert!(run(&mut p, &x, &mut y) && run(&mut p, &x, &mut y));
        assert_eq!((d.count("reserve"), d.count("place")), (1, 2));
        // fewer rows, then a mixer, then the first shape again
        assert!(run(&mut p, &x[..COLS], &mut y));
        mixer(&mut p);
        mixer(&mut p);
        assert!(run(&mut p, &x, &mut y));
        assert_eq!((d.count("reserve"), d.count("place")), (4, 6));
        // no room for a graph: the CPU does it, and the plan that failed is not gone by afterwards
        *d.full.lock().unwrap() = true;
        assert!(!run(&mut p, &x[..COLS], &mut y));
        assert_eq!((d.count("reserve"), d.count("place"), d.count("queue"), p.broken()), (5, 6, 4, None));
        *d.full.lock().unwrap() = false;
        assert!(run(&mut p, &x[..COLS], &mut y));
        assert_eq!((d.count("reserve"), fake::contexts()), (6, 1));
        drop(p);
    }

    #[test]
    fn the_test_switch_reads_its_forms() {
        assert_eq!(test_fail_of("silent:20"), Some((TestFail::Silent, Kind::Plain, 20)));
        assert_eq!(test_fail_of("stuck:1"), Some((TestFail::Stuck, Kind::Plain, 1)));
        assert_eq!(test_fail_of("abort:rec:7"), Some((TestFail::Abort, Kind::Rec, 7)));
        assert_eq!(test_fail_of("throw:att:2"), Some((TestFail::Throw, Kind::Att, 2)));
        assert_eq!(test_fail_of("abort:front:3"), Some((TestFail::Abort, Kind::Front, 3)));
        for v in ["silent", "late:3", "stuck:x", "throw:mix:2", "throw:rec", "throw:rec:"] {
            assert_eq!(test_fail_of(v), None, "{v}");
        }
    }
}
