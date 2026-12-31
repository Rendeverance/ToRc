//! ggml.rs - ggml (MIT, ggml-org) as the GenieX CLI ships it, loaded at run time: the graph API and its Hexagon (HTP)
//! backend, for running whole models on the NPU (TORC_NPU=pure). Only the functions a model graph needs are used,
//! called through pointers taken from GenieX's ggml.dll / ggml-base.dll, so nothing of ggml is linked, and a machine
//! without GenieX simply reports the NPU as missing. The signatures are as ggml.h (llama.cpp b11700) declares them.

use super::wait;
use std::ffi::{CStr, CString, c_char, c_void};

/// Opaque ggml objects.
pub type Ctx = *mut c_void;
pub type T = *mut c_void;
pub type Graph = *mut c_void;
pub type Backend = *mut c_void;
pub type Buffer = *mut c_void;
pub type BufType = *mut c_void;
pub type Alloc = *mut c_void;

/// The ggml_type values used here.
pub const F32: i32 = 0;
pub const F16: i32 = 1;
pub const Q4_0: i32 = 2;
pub const Q8_0: i32 = 8;
pub const Q6_K: i32 = 14;
pub const I32: i32 = 26;
pub const I64: i32 = 27;
/// rope mode: NeoX (rotate the two halves)
pub const ROPE_NEOX: i32 = 2;
pub const PREC_F32: i32 = 10;
/// ggml_backend_buffer_usage: weights (the HTP repacks them as they are set)
pub const USAGE_WEIGHTS: i32 = 1;

#[repr(C)]
#[derive(Clone, Copy)]
pub struct InitParams {
    pub mem_size: usize,
    pub mem_buffer: *mut c_void,
    pub no_alloc: bool,
}

type LogCb = unsafe extern "C" fn(level: i32, text: *const c_char, user: *mut c_void);

macro_rules! fns {
    ($($name:ident : ($($a:ty),*) $(-> $r:ty)?;)*) => {
        #[allow(non_snake_case)]
        // "C-unwind": an exception thrown inside ggml may pass back through Rust to the C++ guard (guarded)
        pub struct Fns { $(pub $name: unsafe extern "C-unwind" fn($($a),*) $(-> $r)?,)* }
        impl Fns {
            /// Every pointer from `get`, or the name of the first one that is missing.
            pub(super) unsafe fn load(get: &dyn Fn(&CStr) -> *const c_void) -> Result<Fns, String> {
                Ok(Fns { $($name: {
                    let n = CString::new(stringify!($name)).unwrap();
                    let p = get(&n);
                    if p.is_null() {
                        return Err(format!("{} missing from GenieX's ggml", stringify!($name)));
                    }
                    // SAFETY: the export has the signature ggml.h declares for it
                    unsafe { std::mem::transmute::<*const c_void, unsafe extern "C-unwind" fn($($a),*) $(-> $r)?>(p) }
                },)* })
            }
        }
    };
}

fns! {
    ggml_init: (InitParams) -> Ctx;
    ggml_free: (Ctx);
    ggml_tensor_overhead: () -> usize;
    ggml_graph_overhead_custom: (usize, bool) -> usize;
    ggml_new_graph_custom: (Ctx, usize, bool) -> Graph;
    ggml_build_forward_expand: (Graph, T);
    ggml_graph_n_nodes: (Graph) -> i32;
    ggml_new_tensor_1d: (Ctx, i32, i64) -> T;
    ggml_new_tensor_2d: (Ctx, i32, i64, i64) -> T;
    ggml_new_tensor_3d: (Ctx, i32, i64, i64, i64) -> T;
    ggml_set_input: (T);
    ggml_set_output: (T);
    ggml_set_name: (T, *const c_char) -> T;
    ggml_get_rows: (Ctx, T, T) -> T;
    ggml_rms_norm: (Ctx, T, f32) -> T;
    ggml_mul: (Ctx, T, T) -> T;
    ggml_add: (Ctx, T, T) -> T;
    ggml_div: (Ctx, T, T) -> T;
    ggml_scale: (Ctx, T, f32) -> T;
    ggml_mul_mat: (Ctx, T, T) -> T;
    ggml_mul_mat_id: (Ctx, T, T, T) -> T;
    ggml_rope_ext: (Ctx, T, T, T, i32, i32, i32, f32, f32, f32, f32, f32, f32) -> T;
    ggml_flash_attn_ext: (Ctx, T, T, T, T, f32, f32, f32) -> T;
    ggml_prec_set_acc: (T, i32) -> bool;
    ggml_set_rows: (Ctx, T, T, T) -> T;
    ggml_soft_max: (Ctx, T) -> T;
    ggml_argsort_top_k: (Ctx, T, i32) -> T;
    ggml_reshape_2d: (Ctx, T, i64, i64) -> T;
    ggml_reshape_3d: (Ctx, T, i64, i64, i64) -> T;
    ggml_view_2d: (Ctx, T, i64, i64, usize, usize) -> T;
    ggml_view_3d: (Ctx, T, i64, i64, i64, usize, usize, usize) -> T;
    ggml_permute: (Ctx, T, i32, i32, i32, i32) -> T;
    ggml_cont: (Ctx, T) -> T;
    ggml_tanh: (Ctx, T) -> T;
    ggml_geglu_split: (Ctx, T, T) -> T;
    ggml_swiglu_split: (Ctx, T, T) -> T;
    ggml_sum_rows: (Ctx, T) -> T;
    ggml_repeat_4d: (Ctx, T, i64, i64, i64, i64) -> T;
    ggml_row_size: (i32, i64) -> usize;
    ggml_nbytes: (T) -> usize;
    ggml_log_set: (Option<LogCb>, *mut c_void);
    ggml_backend_dev_count: () -> usize;
    ggml_backend_dev_get: (usize) -> *mut c_void;
    ggml_backend_dev_name: (*mut c_void) -> *const c_char;
    ggml_backend_dev_init: (*mut c_void, *const c_char) -> Backend;
    ggml_backend_dev_buffer_type: (*mut c_void) -> BufType;
    ggml_backend_free: (Backend);
    ggml_backend_alloc_ctx_tensors_from_buft: (Ctx, BufType) -> Buffer;
    ggml_backend_buffer_set_usage: (Buffer, i32);
    ggml_backend_buffer_clear: (Buffer, u8);
    ggml_backend_buffer_free: (Buffer);
    ggml_backend_buffer_get_size: (Buffer) -> usize;
    ggml_backend_tensor_set: (T, *const c_void, usize, usize);
    ggml_backend_tensor_get: (T, *mut c_void, usize, usize);
    ggml_backend_graph_compute: (Backend, Graph) -> i32;
    ggml_backend_graph_compute_async: (Backend, Graph) -> i32;
    ggml_backend_synchronize: (Backend);
    ggml_backend_supports_op: (Backend, T) -> bool;
    ggml_gallocr_new: (BufType) -> Alloc;
    ggml_gallocr_reserve: (Alloc, Graph) -> bool;
    ggml_gallocr_alloc_graph: (Alloc, Graph) -> bool;
    ggml_gallocr_free: (Alloc);
}

#[cfg(windows)]
#[allow(non_snake_case)]
unsafe extern "system" {
    fn LoadLibraryExW(name: *const u16, file: *mut c_void, flags: u32) -> *mut c_void;
    fn GetProcAddress(module: *mut c_void, name: *const c_char) -> *const c_void;
    fn GetModuleHandleW(name: *const u16) -> *mut c_void;
    fn SetDllDirectoryW(path: *const u16) -> i32;
    fn GetLastError() -> u32;
}

#[cfg(windows)]
unsafe extern "C" {
    fn _putenv_s(name: *const c_char, value: *const c_char) -> i32;
}

#[cfg(windows)]
fn wide(s: &str) -> Vec<u16> {
    s.encode_utf16().chain(std::iter::once(0)).collect()
}

#[cfg(not(windows))]
#[link(name = "dl")]
unsafe extern "C" {
    fn dlopen(file: *const c_char, mode: i32) -> *mut c_void;
    fn dlsym(handle: *mut c_void, name: *const c_char) -> *const c_void;
    fn dlerror() -> *const c_char;
}

/// Where ggml is when TORC_NPU_DIR is not set: GenieX's folder on Windows; on Linux, the usual install prefix of a
/// llama.cpp build with its Hexagon backend (set TORC_NPU_DIR where yours is).
fn default_dir() -> Result<String, String> {
    #[cfg(windows)]
    {
        let base = std::env::var("LOCALAPPDATA").map_err(|_| "LOCALAPPDATA not set")?;
        Ok(format!("{base}\\GenieX CLI\\llama_cpp"))
    }
    #[cfg(not(windows))]
    {
        Ok("/usr/local/lib".to_string())
    }
}

/// Loads ggml from `dir` and returns a lookup for its exports: ggml.dll (which pulls in ggml-base and the backends
/// from its own folder) on Windows; libggml-base.so then libggml.so on Linux, both global so the backends find them.
#[cfg(windows)]
fn load_lib(dir: &str) -> Result<impl Fn(&CStr) -> *const c_void, String> {
    let wdir = wide(dir);
    let dll = wide(&format!("{dir}\\ggml.dll"));
    // SAFETY: valid wide strings; ggml.dll pulls in ggml-base, ggml-cpu and ggml-hexagon from its own folder
    let (m, base) = unsafe {
        SetDllDirectoryW(wdir.as_ptr());
        let m = LoadLibraryExW(dll.as_ptr(), std::ptr::null_mut(), 0x100 | 0x1000);
        let base = if m.is_null() { m } else { GetModuleHandleW(wide("ggml-base.dll").as_ptr()) };
        SetDllDirectoryW(std::ptr::null());
        (m, base)
    };
    if m.is_null() || base.is_null() {
        // SAFETY: a plain call
        return Err(format!("cannot load {dir}\\ggml.dll (error {})", unsafe { GetLastError() }));
    }
    Ok(move |n: &CStr| {
        // SAFETY: valid module handles and a NUL-terminated name
        let p = unsafe { GetProcAddress(m, n.as_ptr()) };
        if p.is_null() {
            // SAFETY: as above, for the base module
            unsafe { GetProcAddress(base, n.as_ptr()) }
        } else {
            p
        }
    })
}

#[cfg(not(windows))]
fn load_lib(dir: &str) -> Result<impl Fn(&CStr) -> *const c_void, String> {
    const RTLD_NOW: i32 = 2;
    const RTLD_GLOBAL: i32 = 0x100;
    let open = |name: &str| -> Result<*mut c_void, String> {
        let path = CString::new(format!("{dir}/{name}")).map_err(|e| e.to_string())?;
        // SAFETY: a NUL-terminated path; the library stays loaded for the life of the process
        let h = unsafe { dlopen(path.as_ptr(), RTLD_NOW | RTLD_GLOBAL) };
        if h.is_null() {
            // SAFETY: dlerror's message is NUL-terminated (or null)
            let why = unsafe { dlerror() };
            let why =
                if why.is_null() { String::new() } else { unsafe { CStr::from_ptr(why) }.to_string_lossy().into() };
            return Err(format!("cannot load {dir}/{name} ({why})"));
        }
        Ok(h)
    };
    // the plain name is a development symlink a runtime-only install may not have: then the soname
    let base = open("libggml-base.so").or_else(|e| open("libggml-base.so.0").map_err(|_| e))?;
    let m = open("libggml.so").or_else(|e| open("libggml.so.0").map_err(|_| e))?;
    Ok(move |n: &CStr| {
        // SAFETY: valid library handles and a NUL-terminated name
        let p = unsafe { dlsym(m, n.as_ptr()) };
        if p.is_null() { unsafe { dlsym(base, n.as_ptr()) } } else { p }
    })
}

/// With the NPU tier or economy mode on, sets two of the Hexagon backend's options, each unless its variable is set
/// already. Called with set_dsp_path, first thing in main, for the same reason.
///
/// GGML_HEXAGON_MM_SELECT=2: its FP16 matrix products, which are closer to the CPU path than its default (8-bit weights
/// and activations) and faster on a long prompt. (abliter8's Qwen4Snap35B runs the backend this way; MIT.)
///
/// GGML_HEXAGON_OPPOLL=0: the thread that waits for a graph sleeps until the NPU is done. By default it polls, which
/// takes CPU time from the experts the CPU computes meanwhile.
pub fn set_options() {
    if !crate::switches::on("TORC_NPU") && !crate::switches::on("TORC_ECONOMY") {
        return;
    }
    #[cfg(target_os = "linux")]
    let defaults: &[(&str, &str)] = &[
        ("GGML_HEXAGON_MM_SELECT", "2"),
        ("GGML_HEXAGON_OPPOLL", "0"),
        // burst keeps peak HTP clocks and avoids CDSP sleep-stats SSR faults on session close
        ("GGML_HEXAGON_POWER_MODE", "burst"),
        // 256 MiB mbufs prevent 1024-token warmup graphs from failing on Linux FastRPC
        ("GGML_HEXAGON_MBUF", "256,256"),
    ];
    #[cfg(not(target_os = "linux"))]
    let defaults: &[(&str, &str)] = &[("GGML_HEXAGON_MM_SELECT", "2"), ("GGML_HEXAGON_OPPOLL", "0")];
    for &(name, value) in defaults {
        if std::env::var_os(name).is_some() {
            continue;
        }
        // SAFETY: called before the program starts a thread
        unsafe { std::env::set_var(name, value) };
        // Windows: the C runtime keeps its own copy of the environment, which the backend's getenv reads
        #[cfg(windows)]
        {
            let (n, v) = (CString::new(name).unwrap(), CString::new(value).unwrap());
            // SAFETY: two valid C strings, which the C runtime copies
            unsafe { _putenv_s(n.as_ptr(), v.as_ptr()) };
        }
    }
}

/// Points ADSP_LIBRARY_PATH at the NPU's ggml folder (TORC_NPU_DIR, else the default), unless it is set already: the
/// DSP side of the Hexagon backend (libggml-htp-v73.so) is found through it, read with the C runtime's getenv. Each
/// program calls this first thing in main, while it has one thread: changing the environment once other threads run
/// can crash on Linux (setenv racing a getenv), and the NPU opens long after the thread pools start.
pub fn set_dsp_path() {
    if std::env::var_os("ADSP_LIBRARY_PATH").is_some() {
        return;
    }
    let Ok(dir) = crate::switches::get("TORC_NPU_DIR").map_or_else(default_dir, Ok) else {
        return;
    };
    let adsp = if cfg!(target_os = "linux") { format!("{dir};/usr/lib/dsp/cdsp") } else { dir };
    // SAFETY: called before the program starts a thread (open_dev's call finds it set and does nothing)
    unsafe { std::env::set_var("ADSP_LIBRARY_PATH", &adsp) };
    // Windows: the C runtime keeps its own copy of the environment, which getenv reads
    #[cfg(windows)]
    if let Ok(v) = CString::new(adsp) {
        let n = CString::new("ADSP_LIBRARY_PATH").unwrap();
        // SAFETY: two valid C strings, which the C runtime copies
        unsafe { _putenv_s(n.as_ptr(), v.as_ptr()) };
    }
}

#[cfg(npu_guard)]
unsafe extern "C-unwind" {
    fn torc_npu_guard(
        f: unsafe extern "C-unwind" fn(*mut c_void),
        arg: *mut c_void,
        err: *mut c_char,
        len: usize,
    ) -> i32;
    fn torc_npu_guard_throw(arg: *mut c_void);
}

/// Runs body, whose calls go into ggml, so that a C++ exception thrown inside ggml comes back as Err rather than ending
/// the process (Rust cannot catch one): with its message on Linux, where ggml and the guard (guard.cpp) share the C++
/// runtime, and with a general one on Windows on ARM (guard_win.c). On Windows the unwinding passes over Rust's own
/// frames without running their drops, so what body holds across a call is leaked: it should hold nothing. In a build
/// without a guard (build.rs) body runs as it is.
pub fn guarded<R>(body: impl FnOnce() -> R) -> Result<R, String> {
    #[cfg(npu_guard)]
    {
        unsafe extern "C-unwind" fn call<F: FnOnce()>(p: *mut c_void) {
            // SAFETY: p is run's Option<F>, alive for this call
            if let Some(f) = unsafe { &mut *p.cast::<Option<F>>() }.take() {
                f();
            }
        }
        fn run<F: FnOnce()>(f: F) -> Result<(), String> {
            let mut slot = Some(f);
            let mut err = [0 as c_char; 256];
            // SAFETY: call::<F> takes slot's closure; err is a buffer of err.len() bytes
            let rc = unsafe { torc_npu_guard(call::<F>, (&raw mut slot).cast(), err.as_mut_ptr(), err.len()) };
            if rc == 0 {
                return Ok(());
            }
            // SAFETY: the guard leaves a NUL-terminated message
            Err(unsafe { CStr::from_ptr(err.as_ptr()) }.to_string_lossy().into_owned())
        }
        let mut out = None;
        run(|| out = Some(body()))?;
        out.ok_or_else(|| "the NPU call did not finish".to_string())
    }
    #[cfg(not(npu_guard))]
    Ok(body())
}

/// Throws, as ggml does when a buffer cannot be mapped, for TORC_NPU_TEST_FAIL=throw:N and the tests. Without a guard
/// it ends the process, as the real one would.
pub(super) fn test_throw() {
    #[cfg(npu_guard)]
    // SAFETY: takes no argument, and is only called inside `guarded`
    unsafe {
        torc_npu_guard_throw(std::ptr::null_mut())
    }
    #[cfg(not(npu_guard))]
    {
        eprintln!("npu: this build has no guard against an exception in ggml");
        std::process::abort()
    }
}

/// guarded, for a call that can reach the driver on the engine's own thread: the process ends when it has not returned
/// within TORC_NPU_WAIT_S (wait.rs). `what` completes "no answer while ...".
pub fn call<R>(what: &'static str, body: impl FnOnce() -> R) -> Result<R, String> {
    wait::watched(what, wait::limit(), || guarded(body))
}

/// call, for what is done once at load or at the end: it may take wait::LOAD times as long.
pub fn load_call<R>(what: &'static str, body: impl FnOnce() -> R) -> Result<R, String> {
    wait::watched(what, wait::limit().map(|s| s.saturating_mul(wait::LOAD)), || guarded(body))
}

static VERBOSE: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

unsafe extern "C" fn log_cb(level: i32, text: *const c_char, _: *mut c_void) {
    // ggml's log levels: 4 is an error, and the rest only print with TORC_NPU_VERBOSE
    if (level >= 4 || VERBOSE.load(std::sync::atomic::Ordering::Relaxed)) && !text.is_null() {
        // SAFETY: ggml passes a NUL-terminated message
        eprint!("{}", unsafe { CStr::from_ptr(text) }.to_string_lossy());
    }
}

/// Called by ggml with its last message (GGML_ABORT, GGML_ASSERT: a DSP that returned an error, a queue that could not
/// be written), just before it calls abort(). On the thread that waits for a graph, the failure goes to the engine and
/// this never returns, so the process lives and the CPU takes over (wait::hand_back). On any other thread the process
/// ends, and this says so, since ggml prints nothing itself once a callback is set.
unsafe extern "C" fn abort_cb(text: *const c_char) {
    let msg = if text.is_null() {
        std::borrow::Cow::from("ggml gave no message")
    } else {
        // SAFETY: ggml passes a NUL-terminated message
        unsafe { CStr::from_ptr(text) }.to_string_lossy()
    };
    let msg = msg.trim();
    wait::hand_back(msg);
    eprintln!("npu: ggml ends the process: {msg}\n{}", std::backtrace::Backtrace::force_capture());
}

/// What ggml does when it gives up on a graph, for TORC_NPU_TEST_FAIL=abort:N.
pub(super) fn test_abort() -> ! {
    // SAFETY: a NUL-terminated message, as ggml passes
    unsafe { abort_cb(c"ggml gave up (the TORC_NPU_TEST_FAIL test)".as_ptr()) };
    std::process::abort()
}

/// The ops of a whole recurrent (DeltaNet) layer that a model graph needs beyond Fns (TORC_NPU_LAYER, split.rs
/// rec_layer): looked up apart from Fns, so a ggml without them still opens and only that layer graph is off.
#[allow(non_snake_case)]
pub struct Xf {
    pub ggml_ssm_conv: unsafe extern "C-unwind" fn(Ctx, T, T) -> T,
    pub ggml_gated_delta_net_ext: unsafe extern "C-unwind" fn(Ctx, T, T, T, T, T, T, T, T, T, T, bool) -> T,
    pub ggml_softplus: unsafe extern "C-unwind" fn(Ctx, T) -> T,
    pub ggml_sigmoid: unsafe extern "C-unwind" fn(Ctx, T) -> T,
    pub ggml_silu: unsafe extern "C-unwind" fn(Ctx, T) -> T,
    pub ggml_concat: unsafe extern "C-unwind" fn(Ctx, T, T, i32) -> T,
    pub ggml_transpose: unsafe extern "C-unwind" fn(Ctx, T) -> T,
    pub ggml_view_4d: unsafe extern "C-unwind" fn(Ctx, T, i64, i64, i64, i64, usize, usize, usize, usize) -> T,
    pub ggml_reshape_4d: unsafe extern "C-unwind" fn(Ctx, T, i64, i64, i64, i64) -> T,
    pub ggml_new_tensor_4d: unsafe extern "C-unwind" fn(Ctx, i32, i64, i64, i64, i64) -> T,
    pub ggml_graph_node: unsafe extern "C-unwind" fn(Graph, i32) -> T,
    pub ggml_op_desc: unsafe extern "C-unwind" fn(T) -> *const c_char,
    /// the hyper-connection ops (GenieX's ggml has them; upstream ggml may not), for the mixes in a layer graph
    pub hc_pre_gated: Option<unsafe extern "C-unwind" fn(Ctx, T, T, f32) -> T>,
    pub hc_post: Option<unsafe extern "C-unwind" fn(Ctx, T, T, T, T) -> T>,
}

/// The ops of a whole-NPU Qwen4 graph (economy mode, npu_hc.rs) beyond Fns and Xf: looked up apart, so a ggml without
/// them only lacks that mode.
#[allow(non_snake_case)]
pub struct Xe {
    pub ggml_cpy: unsafe extern "C-unwind" fn(Ctx, T, T) -> T,
    pub ggml_cast: unsafe extern "C-unwind" fn(Ctx, T, i32) -> T,
    pub ggml_fill: unsafe extern "C-unwind" fn(Ctx, T, f32) -> T,
    pub ggml_sub: unsafe extern "C-unwind" fn(Ctx, T, T) -> T,
    pub ggml_abs: unsafe extern "C-unwind" fn(Ctx, T) -> T,
    pub ggml_sgn: unsafe extern "C-unwind" fn(Ctx, T) -> T,
    pub ggml_sqrt: unsafe extern "C-unwind" fn(Ctx, T) -> T,
    pub ggml_relu: unsafe extern "C-unwind" fn(Ctx, T) -> T,
    pub ggml_clamp: unsafe extern "C-unwind" fn(Ctx, T, f32, f32) -> T,
    pub ggml_scale_bias: unsafe extern "C-unwind" fn(Ctx, T, f32, f32) -> T,
    pub ggml_top_k: unsafe extern "C-unwind" fn(Ctx, T, i32) -> T,
    pub ggml_gated_delta_net: unsafe extern "C-unwind" fn(Ctx, T, T, T, T, T, T, i64) -> T,
    pub ggml_quantize_chunk:
        unsafe extern "C-unwind" fn(i32, *const f32, *mut c_void, i64, i64, i64, *const f32) -> usize,
}

/// The function at p as the signature the caller gives it (a field of Xf or Xe).
///
/// # Safety
/// F is a function pointer type, and p points at a function of that signature.
unsafe fn entry<F: Copy>(p: *const c_void) -> F {
    const { assert!(size_of::<F>() == size_of::<*const c_void>()) };
    // SAFETY: a function pointer and p have the same size and representation; the signature is the caller's word
    unsafe { std::mem::transmute_copy(&p) }
}

impl Xf {
    /// Every pointer from `get`, or None if one is missing.
    pub(super) unsafe fn load(get: &dyn Fn(&CStr) -> *const c_void) -> Option<Xf> {
        let p = |n: &str| {
            let c = CString::new(n).unwrap();
            let p = get(&c);
            (!p.is_null()).then_some(p)
        };
        // SAFETY: each export has the signature ggml.h (llama.cpp 56354d, GenieX v0.13.0) declares for it
        unsafe {
            Some(Xf {
                ggml_ssm_conv: entry(p("ggml_ssm_conv")?),
                ggml_gated_delta_net_ext: entry(p("ggml_gated_delta_net_ext")?),
                ggml_softplus: entry(p("ggml_softplus")?),
                ggml_sigmoid: entry(p("ggml_sigmoid")?),
                ggml_silu: entry(p("ggml_silu")?),
                ggml_concat: entry(p("ggml_concat")?),
                ggml_transpose: entry(p("ggml_transpose")?),
                ggml_view_4d: entry(p("ggml_view_4d")?),
                ggml_reshape_4d: entry(p("ggml_reshape_4d")?),
                ggml_new_tensor_4d: entry(p("ggml_new_tensor_4d")?),
                ggml_graph_node: entry(p("ggml_graph_node")?),
                ggml_op_desc: entry(p("ggml_op_desc")?),
                hc_pre_gated: p("ggml_dsv4_hc_pre_gated").map(|q| entry(q)),
                hc_post: p("ggml_dsv4_hc_post").map(|q| entry(q)),
            })
        }
    }
}

impl Xe {
    /// Every pointer from `get`, or None if one is missing.
    unsafe fn load(get: &dyn Fn(&CStr) -> *const c_void) -> Option<Xe> {
        let p = |n: &CStr| Some(get(n)).filter(|p| !p.is_null());
        // SAFETY: each export has the signature ggml.h (llama.cpp 56354d, GenieX v0.13.0) declares for it
        unsafe {
            Some(Xe {
                ggml_cpy: entry(p(c"ggml_cpy")?),
                ggml_cast: entry(p(c"ggml_cast")?),
                ggml_fill: entry(p(c"ggml_fill")?),
                ggml_sub: entry(p(c"ggml_sub")?),
                ggml_abs: entry(p(c"ggml_abs")?),
                ggml_sgn: entry(p(c"ggml_sgn")?),
                ggml_sqrt: entry(p(c"ggml_sqrt")?),
                ggml_relu: entry(p(c"ggml_relu")?),
                ggml_clamp: entry(p(c"ggml_clamp")?),
                ggml_scale_bias: entry(p(c"ggml_scale_bias")?),
                ggml_top_k: entry(p(c"ggml_top_k")?),
                ggml_gated_delta_net: entry(p(c"ggml_gated_delta_net")?),
                ggml_quantize_chunk: entry(p(c"ggml_quantize_chunk")?),
            })
        }
    }
}

/// GenieX's ggml, with an HTP0 session open.
pub struct Ggml {
    pub f: Fns,
    pub be: Backend,
    pub buft: BufType,
    /// ggml_get_data (a tensor's host address), when the library exports it: split.rs's parallel copies use it
    pub get_data: Option<unsafe extern "C-unwind" fn(T) -> *mut c_void>,
    /// ggml_backend_tensor_alloc (a tensor given a place in a buffer), when the library exports it: Npu::arena
    pub tensor_alloc: Option<unsafe extern "C-unwind" fn(Buffer, T, *mut c_void) -> i32>,
    /// the recurrent layer's extra ops (Xf), when this ggml has them all
    pub x: Option<Xf>,
    /// economy mode's extra ops (Xe), when this ggml has them all
    pub xe: Option<Xe>,
}

// SAFETY: one model owns it and calls it from one thread at a time
unsafe impl Send for Ggml {}
unsafe impl Sync for Ggml {}

impl Ggml {
    /// Loads ggml from TORC_NPU_DIR (by default %LOCALAPPDATA%\GenieX CLI\llama_cpp) and opens an HTP0 session.
    pub fn open() -> Result<Ggml, String> {
        // TORC_NPU_DEV: the ggml device to open, by name (default HTP0, the Snapdragon's Hexagon), so another
        // backend's NPU (an OpenVINO build's, say) can be tried by name without a new loader
        let dev = crate::switches::get("TORC_NPU_DEV").unwrap_or_else(|| "HTP0".to_string());
        Self::open_dev(&dev)
    }

    /// As open, on device `name` (HTP1.. exist when GGML_HEXAGON_NDEV asks for more sessions on the one NPU).
    pub fn open_dev(name: &str) -> Result<Ggml, String> {
        let dir = match crate::switches::get("TORC_NPU_DIR") {
            Some(d) => d,
            None => default_dir()?,
        };
        VERBOSE.store(
            crate::switches::get("TORC_NPU_VERBOSE").is_some_and(|v| v != "0"),
            std::sync::atomic::Ordering::Relaxed,
        );
        // the programs set this first thing in main (set_dsp_path); this covers code that opens the NPU without them
        set_dsp_path();
        let get = load_call("ggml was loading", || load_lib(&dir))??;
        // SAFETY: the pointers are ggml's exports
        let f = unsafe { Fns::load(&get)? };
        // SAFETY: calls into the ggml just loaded, each through the export of the signature ggml.h declares (Fns);
        // the device names it returns are NUL-terminated strings it owns; ggml_backend_load_all_from_path, when there,
        // is declared void ggml_backend_load_all_from_path(const char *) and gets a NUL-terminated path
        unsafe {
            (f.ggml_log_set)(Some(log_cb), std::ptr::null_mut());
            // when the library has it (ggml.h: ggml_abort_callback_t ggml_set_abort_callback(ggml_abort_callback_t),
            // the callback being void (*)(const char *))
            type AbortCb = unsafe extern "C" fn(*const c_char);
            let p = get(c"ggml_set_abort_callback");
            if !p.is_null() {
                type Set = unsafe extern "C-unwind" fn(Option<AbortCb>) -> Option<AbortCb>;
                std::mem::transmute::<*const c_void, Set>(p)(Some(abort_cb));
            }
            let find = |f: &Fns| {
                (0..(f.ggml_backend_dev_count)())
                    .map(|i| (f.ggml_backend_dev_get)(i))
                    .find(|&d| CStr::from_ptr((f.ggml_backend_dev_name)(d)).to_bytes() == name.as_bytes())
            };
            let mut dev = load_call("ggml looked for the NPU", || find(&f))?;
            // a ggml built with its backends as separate libraries (GGML_BACKEND_DL) lists them only once they are
            // loaded: load the folder's and look again
            if dev.is_none() {
                let n = CString::new("ggml_backend_load_all_from_path").unwrap();
                let p = get(&n);
                if !p.is_null() {
                    let load = std::mem::transmute::<*const c_void, unsafe extern "C-unwind" fn(*const c_char)>(p);
                    let d = CString::new(dir.as_str()).map_err(|e| e.to_string())?;
                    load_call("ggml loaded its backends", || load(d.as_ptr()))?;
                    dev = load_call("ggml looked for the NPU", || find(&f))?;
                }
            }
            let Some(dev) = dev else {
                return Err(format!("no {name} device in the ggml at {dir}"));
            };
            let max_attempts = if cfg!(target_os = "linux") { 8u32 } else { 1u32 };
            let mut be: Backend = std::ptr::null_mut();
            let mut open_err = String::new();
            for attempt in 1..=max_attempts {
                match load_call("the NPU was opening", || (f.ggml_backend_dev_init)(dev, std::ptr::null())) {
                    Ok(p) if !p.is_null() => {
                        be = p;
                        break;
                    }
                    Ok(_) => open_err = "null backend".to_string(),
                    Err(e) => open_err = e,
                }
                if attempt < max_attempts {
                    eprintln!(
                        "npu: {name} session open attempt {attempt}/{max_attempts} failed ({open_err}); retrying in 1 s..."
                    );
                    std::thread::sleep(std::time::Duration::from_secs(1));
                }
            }
            if be.is_null() {
                return Err(format!("{name} session failed to open: {open_err}"));
            }
            let buft = (f.ggml_backend_dev_buffer_type)(dev);
            let n = CString::new("ggml_get_data").unwrap();
            let p = get(&n);
            // SAFETY: ggml.h declares void * ggml_get_data(const struct ggml_tensor *)
            let get_data = (!p.is_null())
                .then(|| std::mem::transmute::<*const c_void, unsafe extern "C-unwind" fn(T) -> *mut c_void>(p));
            let p = get(c"ggml_backend_tensor_alloc");
            // SAFETY: ggml-backend.h declares enum ggml_status ggml_backend_tensor_alloc(ggml_backend_buffer_t,
            // struct ggml_tensor *, void *)
            let tensor_alloc = (!p.is_null()).then(|| {
                std::mem::transmute::<*const c_void, unsafe extern "C-unwind" fn(Buffer, T, *mut c_void) -> i32>(p)
            });
            // SAFETY: the lookup of this ggml's exports
            let (x, xe) = (Xf::load(&get), Xe::load(&get));
            Ok(Ggml { f, be, buft, get_data, tensor_alloc, x, xe })
        }
    }

    /// A context for tensor and graph metadata only (no data), with room for `tensors` tensors and a graph of that
    /// size.
    pub fn meta_ctx(&self, tensors: usize, graph: bool) -> Ctx {
        // SAFETY: plain calls
        unsafe {
            let mut size = (self.f.ggml_tensor_overhead)() * tensors;
            if graph {
                size += (self.f.ggml_graph_overhead_custom)(tensors, false);
            }
            (self.f.ggml_init)(InitParams { mem_size: size, mem_buffer: std::ptr::null_mut(), no_alloc: true })
        }
    }
}

impl Drop for Ggml {
    fn drop(&mut self) {
        // guarded and watched like every call that can reach the driver (see call)
        let (free, be) = (self.f.ggml_backend_free, self.be);
        let _ = load_call("the NPU was closing", || {
            // SAFETY: the session this struct opened, freed once (here); the DLLs stay loaded, since their threads may
            // outlive it
            unsafe { free(be) }
        });
    }
}

#[cfg(all(test, npu_guard))]
mod tests {
    use super::*;

    #[test]
    fn an_exception_comes_back_as_an_error() {
        let r = guarded(test_throw);
        let want = if cfg!(windows) { "a C++ exception in ggml" } else { "buffer mapping failed (test)" };
        assert!(r.as_ref().is_err_and(|e| e.starts_with(want)), "{r:?}");
        // and a call that returns gives its value
        assert_eq!(guarded(|| 7), Ok(7));
    }

    /// The exceptions ggml throws, from the runtime it throws them with: msvcp140.dll's own std::length_error and
    /// std::runtime_error, on the engine's thread and on one like the helper's.
    #[cfg(windows)]
    #[test]
    fn microsofts_exceptions_are_caught() {
        // SAFETY: a DLL of Microsoft's by name; the call takes a NUL-terminated string
        let m = unsafe { LoadLibraryExW(wide("msvcp140.dll").as_ptr(), std::ptr::null_mut(), 0) };
        if m.is_null() {
            eprintln!("skipped: no msvcp140.dll here (nor could GenieX's ggml load without it)");
            return;
        }
        // SAFETY: its exports void std::_Xlength_error(const char *) and _Xruntime_error
        let throwers = unsafe {
            [c"?_Xlength_error@std@@YAXPEBD@Z", c"?_Xruntime_error@std@@YAXPEBD@Z"].map(|n| {
                let p = GetProcAddress(m, n.as_ptr());
                assert!(!p.is_null(), "{n:?}");
                std::mem::transmute::<*const c_void, unsafe extern "C-unwind" fn(*const c_char)>(p)
            })
        };
        let catch = move || {
            for _ in 0..100 {
                for f in throwers {
                    let mut before = 0;
                    // SAFETY: a NUL-terminated message
                    let r = guarded(|| unsafe {
                        before += 1;
                        f(c"fastrpc_mmap failed".as_ptr());
                        before += 1;
                    });
                    assert!(r.is_err_and(|e| e.starts_with("a C++ exception in ggml")));
                    assert_eq!(before, 1, "nothing after the throw ran");
                }
            }
        };
        catch();
        std::thread::spawn(catch).join().unwrap();
        // the process's own unwinding still works afterwards
        assert!(std::panic::catch_unwind(|| std::panic::resume_unwind(Box::new(1))).is_err());
    }
}
