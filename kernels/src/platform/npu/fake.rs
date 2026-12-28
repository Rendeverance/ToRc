//! fake.rs - a ggml for the NPU tier's tests, on machines without an NPU: the calls split.rs makes, over host memory,
//! in f32. A graph is computed when it is waited for, and what the NPU does then is the test's to say ([`Dsp`]). The
//! ops that only a whole layer's graph has are not worked out: their outputs have the right sizes, and are all
//! [`MADE`].

use super::ggml::{Alloc, BufType, Buffer, Ctx, F16, F32, Fns, Ggml, Graph, InitParams, T, Xf};
use std::cell::Cell;
use std::collections::VecDeque;
use std::ffi::{CStr, c_void};
use std::sync::Mutex;

/// What happens when a graph is waited for.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Act {
    Done,
    /// it is never answered
    Silent,
    /// ggml ends the process over it
    Abort,
    /// ggml throws
    #[cfg(npu_guard)]
    Throw,
}

/// The NPU: the backend, its buffer type and its buffers are all a pointer to one of these. Leaked by `dsp`, since a
/// thread left waiting for a silent one outlives the test.
pub struct Dsp {
    /// what each wait does, in order; Done once it is empty
    pub acts: Mutex<VecDeque<Act>>,
    /// what queueing a graph returns (0: it was queued)
    pub refuse: Mutex<i32>,
    /// no memory is left for a graph
    pub full: Mutex<bool>,
    /// the calls made, in order
    pub log: Mutex<Vec<&'static str>>,
    queued: Mutex<Option<usize>>,
}

pub fn dsp(acts: &[Act]) -> &'static Dsp {
    Box::leak(Box::new(Dsp {
        acts: Mutex::new(acts.iter().copied().collect()),
        refuse: Mutex::new(0),
        full: Mutex::new(false),
        log: Mutex::default(),
        queued: Mutex::default(),
    }))
}

impl Dsp {
    /// How often a call was made.
    pub fn count(&self, what: &str) -> usize {
        self.log.lock().unwrap().iter().filter(|&&s| s == what).count()
    }

    fn at(p: *mut c_void) -> &'static Dsp {
        // SAFETY: every backend, buffer type, buffer and allocator given out here is a leaked Dsp's address
        unsafe { &*p.cast::<Dsp>() }
    }

    fn note(p: *mut c_void, what: &'static str) -> &'static Dsp {
        let d = Dsp::at(p);
        d.log.lock().unwrap().push(what);
        d
    }
}

/// A session on `d`.
pub fn open(d: &'static Dsp) -> Ggml {
    let p = std::ptr::from_ref(d).cast_mut().cast::<c_void>();
    // SAFETY: find's functions have the signatures ggml.rs declares
    let (f, x) = unsafe { (Fns::load(&find).unwrap(), Xf::load(&find)) };
    Ggml { f, be: p, buft: p, get_data: Some(get_data), tensor_alloc: Some(tensor_alloc), x, xe: None }
}

/// What a layer graph's own ops give.
pub const MADE: f32 = 1.0;

thread_local! {
    static CONTEXTS: Cell<isize> = const { Cell::new(0) };
    static THROWS: Cell<&'static str> = const { Cell::new("") };
}

/// Has this thread's next call of this kind throw, once: "buffer" (a buffer is made), "reserve" (a graph's memory is
/// planned), "set" and "get" (a tensor's copy in and out) or "queue".
#[cfg(npu_guard)]
pub fn throws(what: &'static str) {
    THROWS.set(what);
}

fn may_throw(what: &str) {
    if THROWS.get() == what {
        THROWS.set("");
        super::ggml::test_throw();
    }
}

/// The contexts this thread has made and not freed.
pub fn contexts() -> isize {
    CONTEXTS.get()
}

#[derive(Clone, Copy)]
enum Op {
    Leaf,
    MulMat,
    Scale(f32),
    Tanh,
    Add,
    Mul,
    Swiglu,
    /// one of a layer graph's own ops (MADE)
    Made,
}

const NONE: T = std::ptr::null_mut();

struct Tensor {
    /// ggml's four sizes; rows is all but the first of them
    ne: [i64; 4],
    cols: usize,
    rows: usize,
    op: Op,
    src: [T; 2],
    data: Vec<f32>,
    /// its place in a buffer, when it was given one (null: data)
    put: *mut f32,
}

#[derive(Default)]
struct Context {
    tensors: Vec<*mut Tensor>,
    graphs: Vec<*mut Vec<T>>,
}

/// The tensor at t.
///
/// # Safety
/// t was made by `tensor` and its context is not freed; no other reference to it is in use.
unsafe fn at<'a>(t: T) -> &'a mut Tensor {
    // SAFETY: within this function's contract
    unsafe { &mut *t.cast::<Tensor>() }
}

/// # Safety
/// c is a live context.
unsafe fn tensor(c: Ctx, cols: usize, rows: usize, op: Op, src: [T; 2]) -> T {
    // SAFETY: passed on
    unsafe { tensor4(c, [cols as i64, rows as i64, 1, 1], op, src) }
}

/// # Safety
/// c is a live context.
unsafe fn tensor4(c: Ctx, ne: [i64; 4], op: Op, src: [T; 2]) -> T {
    let (cols, rows) = (ne[0] as usize, ne[1..].iter().product::<i64>() as usize);
    let t = Box::into_raw(Box::new(Tensor {
        ne,
        cols,
        rows,
        op,
        src,
        data: vec![0.0; cols * rows],
        put: std::ptr::null_mut(),
    }));
    // SAFETY: a live context, by the contract
    unsafe { (*c.cast::<Context>()).tensors.push(t) };
    t.cast()
}

/// An op with its first source's shape.
///
/// # Safety
/// As `tensor`, and a (and b, unless null) are live tensors.
unsafe fn like(c: Ctx, a: T, b: T, op: Op) -> T {
    // SAFETY: within this function's contract
    unsafe { tensor4(c, at(a).ne, op, [a, b]) }
}

/// Computes one node from its sources.
///
/// # Safety
/// t and its sources are live tensors.
unsafe fn compute(t: T) {
    // SAFETY: within this function's contract; a node is never its own source
    unsafe {
        let y = at(t);
        let [a, b] = y.src;
        // a source that has a place in a buffer is read there
        for s in [a, b].into_iter().filter(|s| !s.is_null()).map(|s| at(s)).filter(|s| !s.put.is_null()) {
            std::ptr::copy_nonoverlapping(s.put, s.data.as_mut_ptr(), s.data.len());
        }
        let of = |f: &dyn Fn(usize) -> f32| (0..y.cols * y.rows).map(f).collect::<Vec<f32>>();
        let (a, b) = (at(a), if b.is_null() { None } else { Some(at(b)) });
        // (a smaller b is used again and again along a, as ggml repeats it)
        let two = |f: fn(f32, f32) -> f32| {
            let b = &b.as_ref().unwrap().data;
            of(&|i| f(a.data[i], b[i % b.len()]))
        };
        let v = match y.op {
            Op::Leaf => return,
            Op::Made => of(&|_| MADE),
            Op::Scale(s) => of(&|i| a.data[i] * s),
            Op::Tanh => of(&|i| a.data[i].tanh()),
            Op::Add => two(|p, q| p + q),
            Op::Mul => two(|p, q| p * q),
            Op::Swiglu => two(|g, u| g / (1.0 + (-g).exp()) * u),
            Op::MulMat => {
                let x = b.as_ref().unwrap();
                of(&|i| {
                    let (w, x) = (&a.data[i % y.cols * a.cols..], &x.data[i / y.cols * a.cols..]);
                    (0..a.cols).map(|k| w[k] * x[k]).sum()
                })
            }
        };
        // in place: its address was given out when the graph was made
        y.data.copy_from_slice(&v);
        if !y.put.is_null() {
            std::ptr::copy_nonoverlapping(v.as_ptr(), y.put, v.len());
        }
    }
}

fn find(name: &CStr) -> *const c_void {
    macro_rules! of {
        ($($f:ident)*) => {
            match name.to_str().unwrap() {
                $(stringify!($f) => $f as *const c_void,)*
                _ => not_faked as *const c_void,
            }
        };
    }
    of!(ggml_init ggml_free ggml_tensor_overhead ggml_graph_overhead_custom ggml_new_graph_custom
        ggml_build_forward_expand ggml_new_tensor_2d ggml_set_input ggml_set_output ggml_mul ggml_add ggml_scale
        ggml_mul_mat ggml_tanh ggml_swiglu_split ggml_row_size ggml_nbytes ggml_backend_free
        ggml_graph_n_nodes ggml_rms_norm ggml_cont ggml_view_3d ggml_permute ggml_reshape_2d ggml_flash_attn_ext
        ggml_prec_set_acc ggml_ssm_conv ggml_gated_delta_net_ext ggml_softplus ggml_sigmoid ggml_silu ggml_concat
        ggml_transpose ggml_view_4d ggml_reshape_4d ggml_new_tensor_4d ggml_graph_node ggml_op_desc
        ggml_dsv4_hc_pre_gated ggml_dsv4_hc_post
        ggml_backend_alloc_ctx_tensors_from_buft ggml_backend_buffer_set_usage ggml_backend_buffer_free
        ggml_backend_tensor_set ggml_backend_tensor_get ggml_backend_graph_compute_async ggml_backend_synchronize
        ggml_backend_supports_op ggml_gallocr_new ggml_gallocr_reserve ggml_gallocr_alloc_graph ggml_gallocr_free)
}

extern "C-unwind" fn not_faked() {
    eprintln!("a ggml call that fake.rs does not have");
    std::process::abort()
}

// SAFETY (all of these): called through Fns by split.rs, with the contexts, tensors and graphs made here
extern "C-unwind" fn ggml_init(_: InitParams) -> Ctx {
    CONTEXTS.set(CONTEXTS.get() + 1);
    Box::into_raw(Box::<Context>::default()).cast()
}
unsafe extern "C-unwind" fn ggml_free(c: Ctx) {
    CONTEXTS.set(CONTEXTS.get() - 1);
    unsafe {
        let c = Box::from_raw(c.cast::<Context>());
        c.tensors.iter().for_each(|&t| drop(Box::from_raw(t)));
        c.graphs.iter().for_each(|&g| drop(Box::from_raw(g)));
    }
}
extern "C-unwind" fn ggml_tensor_overhead() -> usize {
    1
}
extern "C-unwind" fn ggml_graph_overhead_custom(_: usize, _: bool) -> usize {
    1
}
unsafe extern "C-unwind" fn ggml_new_graph_custom(c: Ctx, _: usize, _: bool) -> Graph {
    let g = Box::into_raw(Box::<Vec<T>>::default());
    unsafe { (*c.cast::<Context>()).graphs.push(g) };
    g.cast()
}
unsafe extern "C-unwind" fn ggml_build_forward_expand(g: Graph, t: T) {
    unsafe {
        let nodes = &mut *g.cast::<Vec<T>>();
        if t.is_null() || nodes.contains(&t) {
            return;
        }
        let src = at(t).src;
        src.into_iter().for_each(|s| ggml_build_forward_expand(g, s));
        (*g.cast::<Vec<T>>()).push(t);
    }
}
unsafe extern "C-unwind" fn ggml_new_tensor_2d(c: Ctx, ty: i32, cols: i64, rows: i64) -> T {
    // (a half-precision tensor gets room for as many f32)
    assert!(ty == F32 || ty == F16);
    unsafe { tensor(c, cols as usize, rows as usize, Op::Leaf, [NONE; 2]) }
}
unsafe extern "C-unwind" fn ggml_new_tensor_4d(c: Ctx, ty: i32, d0: i64, d1: i64, d2: i64, d3: i64) -> T {
    assert_eq!(ty, F32);
    unsafe { tensor4(c, [d0, d1, d2, d3], Op::Leaf, [NONE; 2]) }
}
extern "C-unwind" fn ggml_set_input(_: T) {}
extern "C-unwind" fn ggml_set_output(_: T) {}
unsafe extern "C-unwind" fn ggml_mul(c: Ctx, a: T, b: T) -> T {
    unsafe { like(c, a, b, Op::Mul) }
}
unsafe extern "C-unwind" fn ggml_add(c: Ctx, a: T, b: T) -> T {
    unsafe { like(c, a, b, Op::Add) }
}
unsafe extern "C-unwind" fn ggml_scale(c: Ctx, a: T, s: f32) -> T {
    unsafe { like(c, a, std::ptr::null_mut(), Op::Scale(s)) }
}
unsafe extern "C-unwind" fn ggml_mul_mat(c: Ctx, w: T, x: T) -> T {
    unsafe {
        let (rows, n) = (at(w).rows, at(x).rows);
        tensor(c, rows, n, Op::MulMat, [w, x])
    }
}
unsafe extern "C-unwind" fn ggml_tanh(c: Ctx, a: T) -> T {
    unsafe { like(c, a, std::ptr::null_mut(), Op::Tanh) }
}
unsafe extern "C-unwind" fn ggml_swiglu_split(c: Ctx, a: T, b: T) -> T {
    unsafe { like(c, a, b, Op::Swiglu) }
}
// a layer graph's own ops: each keeps two sources, so that they are in the graph, and has ggml's sizes
unsafe fn made(c: Ctx, ne: [i64; 4], a: T, b: T) -> T {
    unsafe { tensor4(c, ne, Op::Made, [a, b]) }
}
/// The ops whose output has their input's sizes.
macro_rules! same_size {
    ($($f:ident($($rest:ty),*))*) => {
        $(unsafe extern "C-unwind" fn $f(c: Ctx, a: T $(, _: $rest)*) -> T {
            unsafe { made(c, at(a).ne, a, NONE) }
        })*
    };
}
same_size!(ggml_rms_norm(f32) ggml_cont() ggml_softplus() ggml_sigmoid() ggml_silu());
/// The ops that say their output's sizes (then a view's strides and offset).
macro_rules! given_size {
    ($($f:ident($($d:ident)*; $($rest:ty),*))*) => {
        $(#[allow(clippy::too_many_arguments)]
        unsafe extern "C-unwind" fn $f(c: Ctx, a: T $(, $d: i64)* $(, _: $rest)*) -> T {
            let mut ne = [1; 4];
            ne.iter_mut().zip([$($d),*]).for_each(|(n, d)| *n = d);
            unsafe { made(c, ne, a, NONE) }
        })*
    };
}
given_size!(ggml_view_3d(d0 d1 d2; usize, usize, usize) ggml_view_4d(d0 d1 d2 d3; usize, usize, usize, usize)
    ggml_reshape_2d(d0 d1;) ggml_reshape_4d(d0 d1 d2 d3;));
unsafe extern "C-unwind" fn ggml_transpose(c: Ctx, a: T) -> T {
    unsafe { ggml_permute(c, a, 1, 0, 2, 3) }
}
unsafe extern "C-unwind" fn ggml_permute(c: Ctx, a: T, p0: i32, p1: i32, p2: i32, p3: i32) -> T {
    let mut ne = [0; 4];
    unsafe {
        for (i, p) in [p0, p1, p2, p3].into_iter().enumerate() {
            ne[p as usize] = at(a).ne[i];
        }
        made(c, ne, a, NONE)
    }
}
unsafe extern "C-unwind" fn ggml_concat(c: Ctx, a: T, b: T, dim: i32) -> T {
    unsafe {
        let mut ne = at(a).ne;
        ne[dim as usize] += at(b).ne[dim as usize];
        made(c, ne, a, b)
    }
}
unsafe extern "C-unwind" fn ggml_ssm_conv(c: Ctx, x: T, taps: T) -> T {
    unsafe {
        let ([len, channels, ..], [k, ..]) = (at(x).ne, at(taps).ne);
        made(c, [channels, len - k + 1, 1, 1], x, taps)
    }
}
/// The outputs, then the new state, in one row (rec.rs takes both as views of it).
#[allow(clippy::too_many_arguments)]
#[rustfmt::skip]
unsafe extern "C-unwind" fn ggml_gated_delta_net_ext(
    c: Ctx, _: T, _: T, v: T, g: T, _: T, s: T, _: T, _: T, _: T, _: T, _: bool,
) -> T {
    unsafe { made(c, [(at(v).data.len() + at(s).data.len()) as i64, 1, 1, 1], g, s) }
}
#[allow(clippy::too_many_arguments)]
#[rustfmt::skip]
unsafe extern "C-unwind" fn ggml_flash_attn_ext(
    c: Ctx, q: T, k: T, v: T, mask: T, _: f32, _: f32, _: f32,
) -> T {
    unsafe {
        let ([hd, n, nh, _], [_, cells, ..]) = (at(q).ne, at(k).ne);
        assert_eq!((at(v).ne, at(mask).ne), (at(k).ne, [cells, n, 1, 1]));
        made(c, [hd, nh, n, 1], q, k)
    }
}
extern "C-unwind" fn ggml_prec_set_acc(_: T, _: i32) -> bool {
    true
}
unsafe extern "C-unwind" fn ggml_dsv4_hc_pre_gated(c: Ctx, x: T, gate: T, _: f32) -> T {
    unsafe {
        let [dm, _, n, _] = at(x).ne;
        made(c, [dm, n, 1, 1], x, gate)
    }
}
unsafe extern "C-unwind" fn ggml_dsv4_hc_post(c: Ctx, y: T, res: T, _: T, _: T) -> T {
    unsafe { made(c, at(res).ne, res, y) }
}
unsafe extern "C-unwind" fn ggml_graph_n_nodes(g: Graph) -> i32 {
    unsafe { (&*g.cast::<Vec<T>>()).len() as i32 }
}
unsafe extern "C-unwind" fn ggml_graph_node(g: Graph, i: i32) -> T {
    unsafe { (&*g.cast::<Vec<T>>())[i as usize] }
}
extern "C-unwind" fn ggml_op_desc(_: T) -> *const std::ffi::c_char {
    c"an op".as_ptr()
}
extern "C-unwind" fn ggml_row_size(_: i32, cols: i64) -> usize {
    cols as usize * 4
}
unsafe extern "C-unwind" fn ggml_nbytes(t: T) -> usize {
    unsafe { at(t).data.len() * 4 }
}
unsafe extern "C-unwind" fn get_data(t: T) -> *mut c_void {
    unsafe {
        let t = at(t);
        if t.put.is_null() { t.data.as_mut_ptr().cast() } else { t.put.cast() }
    }
}
unsafe extern "C-unwind" fn tensor_alloc(_: Buffer, t: T, p: *mut c_void) -> i32 {
    unsafe { at(t).put = p.cast() };
    0
}
unsafe extern "C-unwind" fn ggml_backend_tensor_set(t: T, p: *const c_void, off: usize, len: usize) {
    may_throw("set");
    unsafe { std::ptr::copy_nonoverlapping(p.cast::<u8>(), get_data(t).cast::<u8>().add(off), len) }
}
unsafe extern "C-unwind" fn ggml_backend_tensor_get(t: T, p: *mut c_void, off: usize, len: usize) {
    may_throw("get");
    unsafe { std::ptr::copy_nonoverlapping(get_data(t).cast::<u8>().add(off), p.cast::<u8>(), len) }
}
extern "C-unwind" fn ggml_backend_free(be: *mut c_void) {
    Dsp::note(be, "close");
}
extern "C-unwind" fn ggml_backend_alloc_ctx_tensors_from_buft(_: Ctx, buft: BufType) -> Buffer {
    may_throw("buffer");
    Dsp::note(buft, "buffer");
    buft
}
extern "C-unwind" fn ggml_backend_buffer_set_usage(_: Buffer, _: i32) {}
extern "C-unwind" fn ggml_backend_buffer_free(b: Buffer) {
    Dsp::note(b, "free buffer");
}
extern "C-unwind" fn ggml_backend_supports_op(_: *mut c_void, _: T) -> bool {
    true
}
extern "C-unwind" fn ggml_gallocr_new(buft: BufType) -> Alloc {
    buft
}
extern "C-unwind" fn ggml_gallocr_reserve(a: Alloc, _: Graph) -> bool {
    may_throw("reserve");
    let d = Dsp::note(a, "reserve");
    !*d.full.lock().unwrap()
}
extern "C-unwind" fn ggml_gallocr_alloc_graph(a: Alloc, _: Graph) -> bool {
    Dsp::note(a, "place");
    true
}
extern "C-unwind" fn ggml_gallocr_free(a: Alloc) {
    Dsp::note(a, "free allocator");
}
extern "C-unwind" fn ggml_backend_graph_compute_async(be: *mut c_void, g: Graph) -> i32 {
    may_throw("queue");
    let d = Dsp::note(be, "queue");
    *d.queued.lock().unwrap() = Some(g as usize);
    *d.refuse.lock().unwrap()
}
extern "C-unwind" fn ggml_backend_synchronize(be: *mut c_void) {
    let d = Dsp::note(be, "wait");
    let act = d.acts.lock().unwrap().pop_front().unwrap_or(Act::Done);
    match act {
        Act::Done => {}
        Act::Silent => super::wait::park(),
        Act::Abort => super::ggml::test_abort(),
        #[cfg(npu_guard)]
        Act::Throw => return super::ggml::test_throw(),
    }
    let g = d.queued.lock().unwrap().take();
    if let Some(g) = g {
        // SAFETY: the graph queued last, which its owner keeps until this wait is over
        unsafe { (*(g as *const Vec<T>)).iter().for_each(|&t| compute(t)) }
    }
}
