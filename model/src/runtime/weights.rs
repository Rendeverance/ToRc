//! weights.rs - the model file, memory-mapped.
//!
//! Resident tensors and expert slots are slices of the page cache, read without a copy. A token of the 35B touches
//! about 360 expert slots, so copying them would mean hundreds of MB of memcpy a token.
//!
//! While any mapping of the file is alive, Windows slows every unbuffered read of that file, wherever it lands, the
//! expert cache's included. Dropping the mapping clears it at once. So when the expert cache streams the experts
//! from the file, the load copies every resident tensor into its own memory and then drops the mapping
//! (TORC_MAPLESS=0 keeps it).

use format::read::Model as File;
use format::{Experts, Pack, Result, Tensor, err};
use memmap2::Mmap;
use std::fs;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

pub struct Weights {
    pub file: File,
    /// the model file's mapping; None once a mapless load has copied the resident tensors out and dropped it
    map: Option<Mmap>,
    /// the routed experts go through the expert cache when the file is bigger than RAM (ecache.rs)
    pub cache: Option<crate::ecache::ExpertCache>,
    /// tensor name -> index in file.tensors (the directory would otherwise be searched for every token)
    index: std::collections::HashMap<String, usize>,
    warm: Option<Warm>,
    /// resident tensors copied into the process's own memory (tensor index -> bytes), see `own_resident`
    own: std::collections::HashMap<usize, Owned>,
    /// TORC_KLAY=1: for each MoE layer's experts, whether their K-quant matrices have been laid out yet (klay_group;
    /// empty when off)
    klay: Vec<std::sync::OnceLock<()>>,
    #[cfg_attr(not(target_arch = "aarch64"), allow(dead_code))]
    /// TORC_KLAY=1: every layer's pages of the laid-out types have been handed back once (on klay_group's first call)
    klay_all: std::sync::OnceLock<()>,
    /// TORC_EXPERTS_LARGE=1: for each MoE layer, its packs' copy on large pages and the file offset it starts at
    /// (None: read from the mapping; empty when off)
    exl: Vec<Option<(&'static [u8], usize)>>,
    /// a mapless load: the tables read a row at a time that are not copied (Flash Next's n-gram table), by tensor
    /// index, read from the file (rows.rs)
    tables: std::collections::HashMap<usize, crate::runtime::rows::RowReader>,
    /// the mapped n-gram table when it is not held in memory: its rows are asked for ahead (table_ahead)
    #[cfg_attr(not(windows), allow(dead_code))]
    cold_table: Option<(usize, usize)>,
    /// a mapless load: the model file's path, and the experts asked for by name (`expert`: the NPU's hot experts),
    /// each read from the file once and kept for the life of the weights
    path: String,
    direct: std::sync::Mutex<std::collections::HashMap<(u32, u32), Owned>>,
}

/// Bytes in 64-byte aligned storage, as the file's tensors are (the kernels read them as u16, f32 or blocks).
struct Owned {
    buf: Vec<A64>,
    len: usize,
    /// the copy is in a large-page block instead (own_resident with TORC_OWN_LARGE=1); buf is then empty
    large: Option<&'static [u8]>,
}

#[repr(C, align(64))]
#[derive(Clone, Copy)]
struct A64([u8; 64]);

impl Owned {
    fn copy(src: &[u8]) -> Owned {
        let mut buf = vec![A64([0; 64]); src.len().div_ceil(64)];
        // SAFETY: buf holds at least src.len() bytes
        unsafe { std::ptr::copy_nonoverlapping(src.as_ptr(), buf.as_mut_ptr() as *mut u8, src.len()) };
        Owned { buf, len: src.len(), large: None }
    }

    fn bytes(&self) -> &[u8] {
        if let Some(l) = self.large {
            return l;
        }
        // SAFETY: the first len bytes of buf were written by copy
        unsafe { std::slice::from_raw_parts(self.buf.as_ptr() as *const u8, self.len) }
    }
}

impl Drop for Weights {
    // the warm-up reads the mapping, so stop it and wait for it before the fields (the map) are dropped
    fn drop(&mut self) {
        if let Some(w) = self.warm.as_mut() {
            w.stop.store(true, Ordering::Relaxed);
            if let Some(t) = w.thread.take() {
                let _ = t.join();
            }
        }
    }
}

/// One resident tensor: its entry and its bytes.
pub struct TensorRef<'a> {
    pub t: &'a Tensor,
    pub data: &'a [u8],
}

impl TensorRef<'_> {
    /// The row length in weights (ggml's dims[0]) and the row count (the product of the rest).
    pub fn shape(&self) -> (usize, usize) {
        let cols = self.t.dims[0] as usize;
        let rows = self.t.dims[1..self.t.n_dims as usize].iter().product::<u64>() as usize;
        (cols, rows.max(1))
    }

    pub fn row_bytes(&self) -> usize {
        self.data.len() / self.shape().1
    }

    /// The tensor as f32: F32 as it is, and BF16 (type 30: the MTP block's router and shared gate) widened exactly.
    pub fn f32s(&self) -> Result<Vec<f32>> {
        match self.t.ty {
            0 => Ok(self.data.chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect()),
            30 => Ok(self
                .data
                .chunks_exact(2)
                .map(|c| f32::from_bits((u16::from_le_bytes([c[0], c[1]]) as u32) << 16))
                .collect()),
            // F16 widened exactly (the qwen3next shared-expert gate)
            1 => Ok(self.data.chunks_exact(2).map(|c| kernels::f16_to_f32(u16::from_le_bytes([c[0], c[1]]))).collect()),
            ty => err(format!("{}: wanted F32, F16 or BF16, file has type {ty}", self.t.name)),
        }
    }
}

/// Reads one byte of every 4 KiB page of p[..n], until stop is set.
fn touch(p: *const u8, n: usize, stop: &AtomicBool) {
    let mut s = 0u8;
    for i in (0..n).step_by(4096) {
        if i % (64 << 20) == 0 && stop.load(Ordering::Relaxed) {
            break;
        }
        // SAFETY: i < n, inside the mapping, which outlives the warm-up (Weights joins it before unmapping)
        s = s.wrapping_add(unsafe { std::ptr::read_volatile(p.add(i)) });
    }
    std::hint::black_box(s);
}

/// Takes the whole pages inside d out of the process's working set (on Windows, VirtualUnlock on pages that were never
/// locked does that). Mapped file pages go to the standby list, where they are free for anything else but can be read
/// back without the disk if touched.
#[cfg(target_arch = "aarch64")]
fn drop_pages(d: &[u8]) {
    #[cfg(windows)]
    {
        unsafe extern "system" {
            fn VirtualUnlock(addr: *const u8, size: usize) -> i32;
        }
        const PAGE: usize = 4096;
        let a = (d.as_ptr() as usize).next_multiple_of(PAGE);
        let b = (d.as_ptr() as usize + d.len()) / PAGE * PAGE;
        if b > a {
            // SAFETY: [a, b) lies inside d, a live mapping, and the call only changes residency, never the contents
            unsafe { VirtualUnlock(a as *const u8, b - a) };
        }
    }
    #[cfg(not(windows))]
    let _ = d;
}

/// The physical memory installed, in bytes (None where it is not known). Where it is not known a model is taken not to
/// fit, and runs through a small expert cache: several times slower than mapped whole.
pub(crate) fn total_phys() -> Option<u64> {
    #[cfg(windows)]
    {
        #[repr(C)]
        struct Status {
            len: u32,
            load: u32,
            total_phys: u64,
            avail_phys: u64,
            rest: [u64; 5],
        }
        unsafe extern "system" {
            fn GlobalMemoryStatusEx(s: *mut Status) -> i32;
        }
        let mut s =
            Status { len: std::mem::size_of::<Status>() as u32, load: 0, total_phys: 0, avail_phys: 0, rest: [0; 5] };
        // SAFETY: s is a Status with its length set, as GlobalMemoryStatusEx asks, and lives through the call
        if unsafe { GlobalMemoryStatusEx(&mut s) } != 0 {
            return Some(s.total_phys);
        }
    }
    #[cfg(target_os = "linux")]
    if let Some(b) = meminfo("MemTotal:") {
        return Some(b);
    }
    #[cfg(target_os = "macos")]
    {
        unsafe extern "C" {
            fn sysctlbyname(
                name: *const std::ffi::c_char,
                old: *mut std::ffi::c_void,
                old_len: *mut usize,
                new: *mut std::ffi::c_void,
                new_len: usize,
            ) -> i32;
        }
        let (mut b, mut len) = (0u64, std::mem::size_of::<u64>());
        // SAFETY: hw.memsize is a u64, and b and len are that size
        let r = unsafe { sysctlbyname(c"hw.memsize".as_ptr(), (&raw mut b).cast(), &mut len, std::ptr::null_mut(), 0) };
        if r == 0 && b > 0 {
            return Some(b);
        }
    }
    avail_phys()
}

/// ggml's name for a weight type, for the messages (the types a .torc file can hold that have no kernel here, and
/// the common ones).
/// The first weight of `file` (a tensor or an expert piece) whose type ToRc has no kernel for, with that type.
pub fn unsupported_weight(file: &File) -> Option<(String, u32)> {
    let pieces = file.experts.iter().flat_map(|x| x.pack.pieces().map(|p| (&p.name, p.ty)));
    file.tensors
        .iter()
        .map(|t| (&t.name, t.ty))
        .chain(pieces)
        .find(|&(_, ty)| kernels::dequant::block_geometry(ty).is_none())
        .map(|(name, ty)| (name.clone(), ty))
}

/// What the load and the preflight say about such a weight.
pub fn unsupported_message(name: &str, ty: u32) -> String {
    format!(
        "{name} is {}, a type ToRc has no kernel for yet. Use a file of this model without it (a Q4_K_M or Q4_0, say)",
        type_name(ty)
    )
}

pub(crate) fn type_name(ty: u32) -> String {
    let n = match ty {
        0 => "F32",
        1 => "F16",
        2 => "Q4_0",
        3 => "Q4_1",
        6 => "Q5_0",
        7 => "Q5_1",
        8 => "Q8_0",
        10 => "Q2_K",
        11 => "Q3_K",
        12 => "Q4_K",
        13 => "Q5_K",
        14 => "Q6_K",
        15 => "Q8_K",
        16 => "IQ2_XXS",
        17 => "IQ2_XS",
        18 => "IQ3_XXS",
        20 => "IQ4_NL",
        21 => "IQ3_S",
        22 => "IQ2_S",
        23 => "IQ4_XS",
        29 => "IQ1_M",
        30 => "BF16",
        39 => "MXFP4",
        _ => return format!("ggml type {ty}"),
    };
    format!("{n} (ggml type {ty})")
}

/// A line of /proc/meminfo ("MemTotal:", "MemAvailable:"), in bytes.
#[cfg(target_os = "linux")]
fn meminfo(key: &str) -> Option<u64> {
    let s = std::fs::read_to_string("/proc/meminfo").ok()?;
    let kb: u64 = s.lines().find_map(|l| l.strip_prefix(key))?.trim().strip_suffix("kB")?.trim().parse().ok()?;
    Some(kb << 10)
}

/// Room kept for the NPU tier's weights when TORC_NPU is above 0 (they are uploaded after the expert cache is sized):
/// 2 GB.
fn npu_room() -> u64 {
    if crate::switches::num::<i32>("TORC_NPU").is_some_and(|v| v > 0) { 2u64 << 30 } else { 0 }
}

/// The physical memory free now, in bytes (None where it is not known).
fn avail_phys() -> Option<u64> {
    #[cfg(windows)]
    {
        #[repr(C)]
        struct Status {
            len: u32,
            load: u32,
            total_phys: u64,
            avail_phys: u64,
            rest: [u64; 5],
        }
        unsafe extern "system" {
            fn GlobalMemoryStatusEx(s: *mut Status) -> i32;
        }
        let mut s =
            Status { len: std::mem::size_of::<Status>() as u32, load: 0, total_phys: 0, avail_phys: 0, rest: [0; 5] };
        // SAFETY: as in total_phys
        if unsafe { GlobalMemoryStatusEx(&mut s) } != 0 {
            return Some(s.avail_phys);
        }
    }
    // Linux: what the kernel says can be had without swapping (free memory and the file cache it would give back)
    #[cfg(target_os = "linux")]
    if let Some(b) = meminfo("MemAvailable:") {
        return Some(b);
    }
    None
}

/// TORC_OWN=1: the resident tensors that every token reads are copied into the process's own memory at load. Read
/// through the mapping, they are file pages, which are the first pages Windows takes back when memory is tight (with a
/// big expert cache), and decoding then re-reads them from the disk every token. Tables used one row per token (the
/// token embedding, Flash Next's n-gram table) are not copied. Only with TORC_OWN=1 (see below), or `all`: every
/// resident tensor, the token embedding included, for a load that drops the mapping afterwards (`mapless`).
fn own_resident(file: &File, map: &Mmap, all: bool) -> Result<std::collections::HashMap<usize, Owned>> {
    let mut own = std::collections::HashMap::new();
    // opt-in only: an owned copy is counted against the cache budget as well as the mapping, so the mapped file is
    // the default
    if !all && crate::switches::get("TORC_OWN").as_deref() != Some("1") && !crate::switches::on("TORC_OWN_LARGE") {
        return Ok(own);
    }
    let t0 = std::time::Instant::now();
    let r0 = file.resident.offset as usize;
    let mut bytes = 0usize;
    // with all, only the n-gram table stays in the file (tens of GB; rows.rs reads its rows)
    let skip = |t: &format::Tensor| t.name == "per_layer_token_embd.weight" || (!all && t.name == "token_embd.weight");
    // TORC_OWN_LARGE=1: the copies go in one block of large pages, each 64-aligned within it, and the
    // mapped pages are handed back (the copy is what the products read, so only one copy is held, as klay_group does).
    // Otherwise, or if the system refuses, each copy gets a buffer from the allocator. The bytes are the same either
    // way.
    let mut arena = if crate::switches::on("TORC_OWN_LARGE") {
        let need: usize = file.tensors.iter().filter(|t| !skip(t)).map(|t| (t.bytes as usize).div_ceil(64) * 64).sum();
        let a = crate::ecache_own::large_leak(need);
        eprintln!(
            "resident tensors: {} MB on large pages: {}",
            need >> 20,
            if a.is_some() { "yes" } else { "no (allocator)" }
        );
        a
    } else {
        None
    };
    for (i, t) in file.tensors.iter().enumerate() {
        if skip(t) {
            continue;
        }
        let (a, b) = (r0 + t.offset as usize, r0 + (t.offset + t.bytes) as usize);
        let o = match arena.take() {
            Some(ar) => {
                let (mine, rest) = ar.split_at_mut((b - a).div_ceil(64) * 64);
                arena = Some(rest);
                mine[..b - a].copy_from_slice(&map[a..b]);
                #[cfg(target_arch = "aarch64")]
                drop_pages(&map[a..b]);
                Owned { buf: Vec::new(), len: b - a, large: Some(&mine[..b - a]) }
            }
            None => Owned::copy(&map[a..b]),
        };
        own.insert(i, o);
        bytes += b - a;
    }
    eprintln!("resident tensors in own memory: {:.0} MB in {:.1} s", bytes as f64 / 1e6, t0.elapsed().as_secs_f64());
    Ok(own)
}

/// The background warm-up: a thread that takes the mapping's first-touch page faults before decoding needs the pages
/// (each process pays them once per page). It only runs when the file fits in 80% of free memory: a bigger model
/// streams its experts, and touching all of it would evict them.
struct Warm {
    stop: Arc<AtomicBool>,
    #[cfg_attr(not(target_arch = "aarch64"), allow(dead_code))]
    /// the warm-up has touched everything (klay_group waits for it, because pages it hands back must stay handed back)
    done: Arc<AtomicBool>,
    thread: Option<std::thread::JoinHandle<()>>,
}

/// The n-gram table's place in the file, as (first byte, one past its last): `per_layer_token_embd.weight`, Qwen4's
/// 11.5 GB and Flash Next's 28.8 GB. A token reads a few rows of it, so nothing that asks whether a model fits in
/// memory counts it, and no warm-up touches it unless the whole file fits anyway.
fn ngram_table(file: &File) -> Option<(usize, usize)> {
    let t = file.tensors.iter().find(|t| t.name == "per_layer_token_embd.weight")?;
    let a = (file.resident.offset + t.offset) as usize;
    Some((a, a + t.bytes as usize))
}

/// fit_room's answer at the process's first load.
static ROOM: std::sync::OnceLock<u64> = std::sync::OnceLock::new();

/// What the fit test leaves of the free memory (and the NPU tier's room, npu_room, on top) for the chat's own state,
/// the buffers and the system.
const SPARE: u64 = 2 << 30;

/// What the expert cache leaves of it (and the NPU tier's room on top): enough that a load does not page by itself, and
/// that another program opened beside the model leaves both usable.
const CACHE_SPARE: u64 = 4 << 30;

/// The expert cache's budget where nothing sets one: the `free` memory less the weights that stay in memory beside it
/// (`own`), CACHE_SPARE and the NPU tier's room `npu`; at least 2 GB, and never more than the experts take (a small
/// model can need less than that).
fn cache_budget(free: u64, own: u64, npu: u64, experts: u64) -> u64 {
    free.saturating_sub(own + CACHE_SPARE + npu).max(2 << 30).min(experts)
}

/// The most of a model this machine holds in memory: 8 tenths of what is installed, and never more than what is free
/// now less SPARE and the NPU tier's room (npu_room); 0 where the installed memory is not known. "Free" is what the
/// system can hand out without paging a program out: the file cache counts as free (Windows' available memory is its
/// free and standby lists; Linux's MemAvailable), so a model read a moment ago by a process that has ended still fits,
/// while memory another program holds does not count. Without the second limit a 96 GB machine with 80 GB in use would
/// map a 78 GB model and page. The flag: the free limit is the smaller one.
///
/// The first load's answer is kept in ROOM: what is laid out later (iq3_room) goes by it too.
fn fit_room() -> (u64, bool) {
    room_of(total_phys(), avail_phys(), npu_room())
}

/// fit_room for a machine with `total` installed and `free` of it free.
fn room_of(total: Option<u64>, free: Option<u64>, npu: u64) -> (u64, bool) {
    let by_total = total.map_or(0, |a| a / 10 * 8);
    match free.map(|a| a.saturating_sub(SPARE + npu)) {
        Some(f) if f < by_total => (f, true),
        _ => (by_total, false),
    }
}

/// What the load says about a model that only the memory other programs hold keeps out of memory (the app reads the
/// line's start, notices.js). `experts`: it is a mixture of experts.
fn short_line(need: u64, room: u64, npu: u64, experts: bool) -> String {
    let gb = |b: u64| b as f64 / (1u64 << 30) as f64;
    let then = if experts {
        "so its experts are read from the disk as they are needed, which is slower"
    } else {
        "so parts of it may be read from the disk again and again, which is slower"
    };
    format!(
        "memory: this model needs {:.1} GB held in memory and {:.1} GB is free now (other programs hold the rest), \
         {} GB of it kept spare, {then}",
        gb(need),
        gb(room + SPARE + npu),
        (SPARE + npu) >> 30
    )
}

/// What one machine's fit test asks of memory for the whole model, and what it allows now: the file less its n-gram
/// table, against fit_room (None where the installed memory is not known). The load's own rule (load_with: `fits`),
/// here for what speaks about a file without loading it (torc plan).
pub(crate) fn fit_need(file: &File) -> (u64, Option<u64>) {
    let table = ngram_table(file).map_or(0, |(a, b)| (b - a) as u64);
    (file.header.file_bytes.saturating_sub(table), total_phys().map(|_| fit_room().0))
}

/// The nibble copies of the IQ3_S matrices (repack::iq3_nibbles), and of the IQ2_XXS, IQ2_XS, IQ2_S, IQ1_M and IQ3_XXS
/// ones (iq2_nibbles, iq3xxs_nibbles), when their switches are unset: made only if what this machine touches, with the
/// copies in place of those matrices, still fits the way the mapping is judged to (80% of the installed memory), the
/// IQ3_S ones first. A pipeline machine (pipe::own_layers) counts its own layers: their matrices, and their share of
/// the file plus 1 GB for the embeddings and the head, as the expert cache's budget does. The same file gives the same
/// answer at any point of the load.
#[cfg(target_arch = "aarch64")]
struct Iq3Room {
    /// the bytes of IQ3_S matrices that would be copied, how many more the copies take, and whether they fit
    s3: u64,
    extra: u64,
    room: bool,
    /// the same for the other grid types, with the IQ3_S copies in place
    s2: u64,
    extra2: u64,
    room2: bool,
    own: Option<(usize, usize)>,
}

#[cfg(target_arch = "aarch64")]
fn iq3_room(file: &File) -> Iq3Room {
    let nl = file.blocks.iter().map(|b| b.layer + 1).max().unwrap_or(1).max(1) as usize;
    let own = crate::pipe::own_layers(nl).filter(|&(a, b)| b > a && b - a < nl);
    let mine = |layer: u32| own.is_none_or(|(a, b)| (a..b).contains(&(layer as usize)));
    // less the n-gram table, as the load's own fit test counts (ngram_table)
    let table = ngram_table(file).map_or(0, |(a, b)| (b - a) as u64);
    let touched = match own {
        None => file.header.file_bytes - table,
        Some((a, b)) => {
            let k = (b - a) as u64;
            (file.resident.bytes - table + file.expert_region.bytes) * k / nl as u64 + (1 << 30)
        }
    };
    // the bytes of this machine's expert matrices of type ty (bb bytes a block)
    let of = |ty: u32, bb: usize| -> u64 {
        file.experts
            .iter()
            .filter(|x| mine(x.layer))
            .map(|x| {
                let one: u64 = x
                    .pack
                    .pieces()
                    .into_iter()
                    .filter(|m| m.ty == ty && m.rows % 4 == 0)
                    .map(|m| m.rows as u64 * (m.cols as u64 / kernels::QK as u64) * bb as u64)
                    .sum();
                one * x.n_expert as u64
            })
            .sum()
    };
    // and the layers' own matrices of type ty, which get the same copies (klay_dense_mats: every layer's, on a
    // pipeline machine too, unless TORC_KLAY_DENSE=0)
    let dense_on = !crate::switches::is("TORC_KLAY_DENSE", "0");
    let dense = |ty: u32| -> u64 {
        file.tensors
            .iter()
            .filter(|t| dense_on && t.ty == ty && t.name.starts_with("blk."))
            .filter(|t| t.dims[1..t.n_dims as usize].iter().product::<u64>() % 4 == 0)
            .map(|t| t.bytes)
            .sum()
    };
    // (the bytes of type ty's matrices, sb bytes a block, and how many more their copies take, lb a block)
    let copies = |ty: u32, sb: usize, lb: usize| -> (u64, u64) {
        let b = of(ty, sb) + dense(ty);
        (b, b / sb as u64 * (lb - sb) as u64)
    };
    use kernels::neon::{IQ2_LAY_BLOCK, IQ3S_LAY_BLOCK};
    let (s3, extra) = copies(21, kernels::IQ3_S_BLOCK, IQ3S_LAY_BLOCK);
    // against the room the model itself was judged by at its load (ROOM), so the answer is one for the whole process
    let most = ROOM.get().copied().or_else(|| total_phys().map(|t| t / 10 * 8));
    let fits = |extra: u64| most.is_some_and(|m| touched + extra <= m);
    let room = fits(extra);
    // the others, but for the ones switched off
    let (mut s2, mut extra2) = (0, 0);
    for ty in [16u32, 17, 22, 29, 18] {
        let (set, lb) = match ty {
            18 => (crate::repack::iq3_set(), IQ3S_LAY_BLOCK),
            _ => (crate::repack::iq2_set(), IQ2_LAY_BLOCK),
        };
        if set != Some(false) {
            let (b, e) = copies(ty, kernels::iqg_block_bytes(ty), lb);
            (s2, extra2) = (s2 + b, extra2 + e);
        }
    }
    let room2 = fits(extra2 + if crate::repack::iq3_set().unwrap_or(room) { extra } else { 0 });
    Iq3Room { s3, extra, room, s2, extra2, room2, own }
}

impl Weights {
    /// The path the file was loaded from.
    pub fn path(&self) -> &str {
        &self.path
    }

    pub fn load(path: &str) -> Result<Weights> {
        Weights::load_with(path, true)
    }

    /// `cache`: false means never use an expert cache, whatever TORC_CACHE_MB says (for the MTP draft file, which is
    /// small and mapped whole, and must not get a cache of its own from the main model's TORC_CACHE_MB).
    pub fn load_with(path: &str, cache: bool) -> Result<Weights> {
        let file = File::open(path)?;
        // a weight of a type ToRc has no kernel for stops the load here, named, rather than panicking in the first
        // reply that reaches it (a file holding Q8_K weights, say: the format can carry it, the engine cannot read it)
        if let Some((name, ty)) = unsupported_weight(&file) {
            return err(format!("{path}: {}", unsupported_message(&name, ty)));
        }
        let handle = fs::File::open(path)?;
        // SAFETY: the model file is not modified while it is mapped (it is only read, and model files do not change)
        let map = unsafe { Mmap::map(&handle) }.map_err(|e| format::Error(format!("cannot map {path}: {e}")))?;
        if map.len() as u64 != file.header.file_bytes {
            return err("file size changed since it was opened");
        }
        // TORC_WARM=0 turns the warm-up off, 1 forces it on, and wait does it before returning (a benchmark's steady
        // state: a server stays loaded, so its warm-up is long done) "fits" means within 80% of the installed memory
        // and within what is free now (fit_room: the file cache counts as free there, so a model that was in memory a
        // moment ago is not turned into a streamed one)
        // A TORC_CACHE_MB above 0 asks for the expert cache, so the experts are streamed through it even when the file
        // would fit: mapping the whole file as well would hold the model twice.
        let streamed = cache && crate::switches::num_or_say::<u64>("TORC_CACHE_MB").is_some_and(|mb| mb > 0);
        // The n-gram table is left out of the count (ngram_table): a token reads a few of its rows, so its pages come
        // and go with use and it never has to be in memory whole. `whole`: the table fits as well, and is then
        // warmed with the rest, unless TORC_NGRAM_RAM=0 asks for it to be left on the disk all the same.
        let table = ngram_table(&file);
        let on_disk = table.is_some() && crate::switches::is("TORC_NGRAM_RAM", "0");
        // The process's first file only: a later one is a draft block's, its own small file or the main model's a
        // second time, and by then the model has taken the free memory
        static FIRST: AtomicBool = AtomicBool::new(true);
        static MAIN: std::sync::OnceLock<String> = std::sync::OnceLock::new();
        // the main model's file once more, for its own draft block
        let again = !cache && MAIN.get().is_some_and(|m| m == path);
        let (room, by_free) = if FIRST.swap(false, Ordering::Relaxed) {
            let _ = MAIN.set(path.to_string());
            fit_room()
        } else {
            (total_phys().map_or(0, |a| a / 10 * 8), false)
        };
        let _ = ROOM.set(room);
        // Where laid-out copies are made, a table is only held with 4 GB to spare: the copies, the attention cache and
        // the draft block come on top
        let spare = if table.is_some() && crate::repack::klay_on() { 4 << 30 } else { 0 };
        let whole = !streamed && !on_disk && map.len() as u64 + spare <= room;
        // A pipeline machine (pipe::own_layers) reads its own layers' part of the file and no more, so that part is
        // what has to fit: the ranges a shard of those layers would hold (format::shard::ranges), without the table.
        let nl = file.blocks.iter().map(|b| b.layer + 1).max().unwrap_or(1).max(1) as usize;
        let own = crate::pipe::own_layers(nl).filter(|&(a, b)| b > a && b - a < nl);
        let part: Option<Vec<(usize, usize)>> = own.map(|(a, b)| {
            let rs = format::shard::ranges(&file, a as u32, b as u32, None);
            rs.into_iter().map(|(o, n)| (o as usize, (o + n) as usize)).collect()
        });
        let need = match &part {
            Some(rs) => rs.iter().map(|&(a, b)| (b - a) as u64).sum(),
            None => map.len() as u64 - table.map_or(0, |(a, b)| (b - a) as u64),
        };
        // Where no laid-out copies are made (all but ARM), a file that fits only without its table is held in the
        // expert cache instead of the mapping: the same experts in memory, but as the process's own pages, which load
        // and read faster
        let in_cache = cfg!(not(target_arch = "aarch64"))
            && cache
            && !crate::switches::given("TORC_CACHE_MB")
            && file.expert_region.bytes > 0
            && part.is_none()
            && !whole
            && avail_phys().is_some()
            && need <= room;
        let fits = !streamed && need <= room && !in_cache;
        // held only because the other machine takes the rest: the split must not move past what was counted here
        if let Some((a, b)) = own
            && fits
            && map.len() as u64 - table.map_or(0, |(a, b)| (b - a) as u64) > room
        {
            crate::pipe::set_held(a, b);
        }
        if cache && !streamed && !fits && !in_cache && by_free && total_phys().is_some_and(|a| need <= a / 10 * 8) {
            // (a dense model's feed-forwards are kept as one expert a layer)
            eprintln!("{}", short_line(need, room, npu_room(), file.experts.iter().any(|x| x.n_expert > 1)));
        }
        // TORC_KLAY_LARGE=1: the laid-out copies' large pages are reserved now, before the warm-up breaks up free
        // memory (repack::klay_reserve)
        #[cfg(target_arch = "aarch64")]
        if crate::repack::klay_large()
            && crate::repack::klay_on()
            && fits
            && cache
            && !crate::switches::given("TORC_CACHE_MB")
        {
            // the IQ3 room rule first (iq3_room), so each layer's bytes count the nibble copies klay_group will make: a
            // reserved block is taken only by a batch of exactly its size
            let r = iq3_room(&file);
            crate::repack::set_iq3_room(r.room);
            crate::repack::set_iq2_room(r.room2);
            // each layer's bytes, as klay_group will ask for them; a pipeline machine lays out its own layers only
            let needs: Vec<usize> = file
                .experts
                .iter()
                .filter(|x| own.is_none_or(|(a, b)| (a..b).contains(&(x.layer as usize))))
                .map(|x| {
                    let one: usize = x
                        .pack
                        .pieces()
                        .into_iter()
                        .filter(|m| crate::repack::klay_type_on(m.ty) && m.rows % 4 == 0)
                        .map(|m| crate::repack::klay_bytes(m.rows as usize, m.cols as usize, m.ty))
                        .sum();
                    one * x.n_expert as usize
                })
                .collect();
            let total: usize = needs.iter().sum();
            if total > 0 {
                let t0 = std::time::Instant::now();
                let got = crate::repack::klay_reserve(&needs);
                eprintln!(
                    "klay: large pages reserved for {got} of {} layers ({} MB asked, {:.1} s)",
                    needs.iter().filter(|&&b| b > 0).count(),
                    total >> 20,
                    t0.elapsed().as_secs_f64()
                );
            }
        }
        let economy = cache && crate::npu_hc::held().is_some();
        // mapless: the expert cache will stream the experts from this file (the same test as the budget below), so the
        // mapping is dropped once the resident tensors are copied out (Flash Next's n-gram table, tens of GB read a row
        // a token, is not copied: rows.rs reads its rows from the file). TORC_MAPLESS=0 keeps the mapping. The GPU's
        // attention tier reads none of the file, so a build with it drops the mapping too. Two loads keep it: a shard
        // (`<model>.layers`), whose resident section is mostly holes that a copy would fill at full size, and Gemma's
        // whole-NPU tier (TORC_NPU=pure), which reads every expert once to upload it and would otherwise keep a copy
        let will_cache = cache
            && file.expert_region.bytes > 0
            && match crate::switches::num_or_say::<u64>("TORC_CACHE_MB") {
                Some(mb) => mb > 0,
                // economy mode's NPU holds its layers' experts: no cache beside it unless asked for
                None => !fits && !economy,
            };
        let shard_file = std::path::Path::new(&format!("{path}.layers")).exists();
        let mapless = will_cache
            && !crate::switches::is("TORC_MAPLESS", "0")
            && !shard_file
            && !crate::switches::is("TORC_NPU", "pure");
        let mode = crate::switches::get("TORC_WARM");
        let warm = match mode.as_deref() {
            // the warm-up touches the mapping, which a mapless load is about to drop
            _ if mapless => false,
            Some("0") => false,
            Some("1") | Some("wait") => true,
            // economy mode: the NPU's layers are read once to upload them, and leave memory again (drop_layer)
            _ if economy => false,
            // a second mapping of the main model's file is not warmed: either the first one shares its pages, or the
            // experts are in the cache already and the whole file would be read into memory beside them
            _ => fits && !again,
        };
        // a file bigger than RAM (with the warm-up forced on): only the resident section, less the n-gram table (Flash
        // Next's 28.8 GB, looked up one row per token); its experts stream (ecache.rs)
        // A file that fits only with its n-gram table left out: everything but the table. A pipeline machine's part
        // that fits where the whole file does not: that part.
        let ranges: Vec<(usize, usize)> = if whole {
            vec![(0, map.len())]
        } else if let (true, Some(rs)) = (fits, &part) {
            rs.clone()
        } else {
            let r = &file.resident;
            let (a, b) = if fits { (0, map.len()) } else { (r.offset as usize, (r.offset + r.bytes) as usize) };
            match table {
                Some((t0, t1)) => vec![(a, t0), (t1, b)],
                None => vec![(a, b)],
            }
        };
        if warm && mode.as_deref() == Some("wait") {
            let t = std::time::Instant::now();
            for &(a, b) in &ranges {
                touch(map[a..].as_ptr(), b - a, &AtomicBool::new(false));
            }
            eprintln!("warm-up: {:.1} s", t.elapsed().as_secs_f64());
        }
        let warm = (warm && mode.as_deref() != Some("wait")).then(|| {
            let stop = Arc::new(AtomicBool::new(false));
            let done = Arc::new(AtomicBool::new(false));
            let (p, s, d) = (map.as_ptr() as usize, stop.clone(), done.clone());
            let rs = ranges.clone();
            let thread = std::thread::spawn(move || {
                for (a, b) in rs {
                    touch((p + a) as *const u8, b - a, &s);
                }
                d.store(true, Ordering::Release);
            });
            Warm { stop, done, thread: Some(thread) }
        });
        let index = file.tensors.iter().enumerate().map(|(i, t)| (t.name.clone(), i)).collect();
        let own = own_resident(&file, &map, mapless)?;
        let mut w = Weights {
            file,
            map: Some(map),
            index,
            warm,
            cache: None,
            own,
            klay: Vec::new(),
            klay_all: std::sync::OnceLock::new(),
            exl: Vec::new(),
            tables: std::collections::HashMap::new(),
            cold_table: table.filter(|_| !whole && !mapless),
            path: path.to_string(),
            direct: std::sync::Mutex::new(std::collections::HashMap::new()),
        };
        // TORC_RECIPE: the main model's chosen matrices requantised (recipe.rs), before anything else looks at them
        if cache {
            w.requantise()?;
        }
        // a region hash of zero is not checked. A shard (`<model>.layers`, written by torc check --layers once every
        // tensor and pack it holds has passed its CRC) has holes in the region, so its hash cannot match, and it is not
        // checked here
        let shard = shard_file;
        if shard {
            eprintln!("shard: resident section hash not checked (torc check --layers verified this box's tensors)");
        }
        let check = |w: &Weights| -> Result<()> {
            // `again`: the main model's load has hashed the same file
            if !shard && !again && w.file.resident.hash != [0; 32] {
                // An n-gram table that is not to be held (`whole` is false) leaves the working set as it is hashed:
                // Qwen4's 11.5 GB of it would stay there, and memory for the experts' copies and the first reply would
                // then have to be taken back from it page by page
                let mut h = blake3::Hasher::new();
                for part in w.resident().chunks(16 << 20) {
                    h.update_rayon(part);
                    #[cfg(target_arch = "aarch64")]
                    if let Some((t0, t1)) = table.filter(|_| !whole) {
                        let at = part.as_ptr() as usize - w.mapped().as_ptr() as usize;
                        let (a, b) = (t0.max(at), t1.min(at + part.len()));
                        if a < b {
                            drop_pages(&w.mapped()[a..b]);
                        }
                    }
                }
                if *h.finalize().as_bytes() != w.file.resident.hash {
                    return err("resident section hash mismatch");
                }
            }
            Ok(())
        };
        // mapless: every resident tensor is in own memory now, so after the hash check (the mapping's last reader) the
        // mapping goes, before the expert cache opens and warms itself from the file at full speed
        if mapless {
            check(&w)?;
            // the tables own_resident left in the file: their rows are read from it directly
            for (i, t) in w.file.tensors.iter().enumerate() {
                if w.own.contains_key(&i) {
                    continue;
                }
                let rows = (t.dims[1..t.n_dims as usize].iter().product::<u64>()).max(1);
                let rb = (t.bytes / rows) as usize;
                let base = w.file.resident.offset + t.offset;
                let r = crate::runtime::rows::RowReader::new(path, base, rb)
                    .map_err(|e| format::Error(format!("{path}: {}: {e}", t.name)))?;
                w.tables.insert(i, r);
            }
            w.map = None;
            eprintln!(
                "mapless: resident tensors in own memory, the model file no longer mapped (TORC_MAPLESS=0 keeps it)"
            );
        }
        // the expert cache: TORC_CACHE_MB, or by default, when the file does not fit, the free memory less the
        // resident weights and a margin
        let budget = match crate::switches::num_or_say::<u64>("TORC_CACHE_MB") {
            _ if !cache => 0,
            // never more than the experts take: a bigger cache holds nothing more, and on large pages it would lock
            // memory away from the system for nothing (issue #15: 98304 MB for 68 GB of experts starved a 112 GB box)
            Some(mb) => (mb << 20).min(w.file.expert_region.bytes.max(2 << 30)),
            None if !fits && !economy && w.file.expert_region.bytes > 0 => {
                let ple =
                    w.file.tensors.iter().find(|t| t.name == "per_layer_token_embd.weight").map_or(0, |t| t.bytes);
                let res = w.file.resident.bytes - ple;
                // a pipeline machine (pipe::own_layers) only touches its own layers' resident weights: their share
                // (+ 1 GB for the embeddings and the head); a single machine touches all of them
                let nl = w.file.blocks.iter().map(|b| b.layer + 1).max().unwrap_or(1).max(1) as u64;
                let span = crate::pipe::own_layers(nl as usize)
                    .map(|(a, b)| (b as u64).min(nl).saturating_sub(a as u64))
                    .filter(|&k| k > 0 && k < nl);
                let mut own = span.map_or(res, |k| res * k / nl + (1 << 30));
                // a mapless load has already copied the resident tensors, all of them, pipeline or not: the free
                // memory read now is short by that copy, which is what `own` stands for, so it is counted once
                let mut avail = avail_phys().unwrap_or(0);
                if mapless {
                    let copied: u64 = w.own.values().map(|o| o.len as u64).sum();
                    avail += copied;
                    own = own.max(copied);
                }
                // (the NPU's weights come in after this, so their room is kept too)
                cache_budget(avail, own, npu_room(), w.file.expert_region.bytes)
            }
            None => 0,
        };
        if budget > 0 && w.file.expert_region.bytes > 0 {
            // the most of the cache that may be locked on large pages (ecache_own::set_lock_cap): the machine's memory
            // less the resident weights, the NPU's room and 4 GB for the system, and never more than is free now less
            // the same 4 GB, since other programs (a GPU's shared memory, say) hold memory the total doesn't show; the
            // rest of the cache goes on ordinary pages the system can trim
            let resident: u64 =
                if mapless { w.own.values().map(|o| o.len as u64).sum() } else { w.file.resident.bytes };
            if let Some(total) = total_phys() {
                let by_total = total.saturating_sub(resident + npu_room() + (4u64 << 30));
                let by_free = avail_phys().map_or(by_total, |a| a.saturating_sub(npu_room() + (4u64 << 30)));
                crate::ecache_own::set_lock_cap(by_total.min(by_free));
            }
            let n_layer = w.file.blocks.iter().map(|b| b.layer + 1).max().unwrap_or(0);
            // the widest layer's: a model whose first layers are dense (one expert) keeps its usage rows that wide
            let n_expert = w.file.experts.iter().map(|x| x.n_expert).max().unwrap_or(0);
            let tc = std::time::Instant::now();
            // I/O threads: TORC_IO_THREADS, else up to 8, one per CPU, for more reads in flight at once
            let nio = crate::switches::num::<i32>("TORC_IO_THREADS")
                .filter(|&n| n > 0)
                .unwrap_or_else(|| std::thread::available_parallelism().map_or(4, |n| n.get().min(8) as i32));
            let c = crate::ecache::ExpertCache::open(path, budget, nio, w.file.header.model_id, n_layer, n_expert)?;
            if crate::switches::get("TORC_PROF").is_some_and(|v| v != "0") {
                eprintln!("load: expert cache opened in {:.1} s", tc.elapsed().as_secs_f64());
            }
            eprintln!("expert cache: {} MB", budget >> 20);
            if in_cache && budget < w.file.expert_region.bytes {
                eprintln!(
                    "expert cache: {:.1} GB of the {:.1} GB of experts fit in the memory that is free now; the rest \
                     are read from the disk as they are needed",
                    budget as f64 / (1u64 << 30) as f64,
                    w.file.expert_region.bytes as f64 / (1u64 << 30) as f64
                );
            }
            w.cache = Some(c);
        }
        // TORC_Q4X4=1: the resident Q4_0 matrices are also repacked for SMMLA (repack.rs)
        #[cfg(target_arch = "aarch64")]
        if crate::repack::on() {
            let t0 = std::time::Instant::now();
            let mut bytes = 0usize;
            let names: Vec<(String, usize, usize)> = w
                .file
                .tensors
                .iter()
                .filter(|t| {
                    t.ty == kernels::GGML_Q4_0 && t.n_dims == 2 && t.dims[1] % 4 == 0 && !t.name.contains("token_embd")
                })
                .map(|t| (t.name.clone(), t.dims[0] as usize, t.dims[1] as usize))
                .collect();
            for (name, cols, rows) in &names {
                if let Some(r) = w.tensor(name) {
                    bytes += crate::repack::register(r.data, *rows, *cols);
                }
            }
            eprintln!(
                "q4x4: {} matrices repacked, {:.0} MB in {:.1} s",
                names.len(),
                bytes as f64 / 1e6,
                t0.elapsed().as_secs_f64()
            );
            // TORC_Q4X4_EXPERTS=1 (no expert cache): the experts' Q4_0 matrices are repacked too (their mapped pages
            // are read once here, and then only the copy). The bits are the same. Off by default: the experts see 1-2
            // vectors and are bound by bandwidth
            if w.cache.is_none() && crate::switches::on("TORC_Q4X4_EXPERTS") {
                let t0 = std::time::Instant::now();
                let mut mats = Vec::new();
                for g in 0..w.file.experts.len() as u32 {
                    for e in 0..w.layer_experts(g).n_expert {
                        let (pack, shape) = w.expert(g, e)?;
                        for m in shape.pieces() {
                            if m.ty == kernels::GGML_Q4_0 && m.rows % 4 == 0 {
                                mats.push((m.of(pack), m.rows as usize, m.cols as usize));
                            }
                        }
                    }
                }
                let b = crate::repack::register_many(&mats);
                eprintln!(
                    "q4x4: {} expert matrices repacked, {:.0} MB in {:.1} s",
                    mats.len(),
                    b as f64 / 1e6,
                    t0.elapsed().as_secs_f64()
                );
            }
        }
        // TORC_KLAY=1 (no expert cache): the experts' Q4_K / Q5_K matrices are also laid out for SMMLA (repack.rs,
        // klay_on), each layer's experts at their first use (klay_group), so on two machines each one lays out only the
        // layers it runs, wherever the split moves to
        if crate::repack::klay_on() && w.cache.is_none() {
            w.klay = (0..w.file.experts.len()).map(|_| std::sync::OnceLock::new()).collect();
            eprintln!("klay: on, each layer's experts laid out at its first use");
            // the grid types as nibbles: the room rule (iq3_room), decided here or already at the large-page
            // reservation, with the same answer
            #[cfg(target_arch = "aarch64")]
            {
                let r = iq3_room(&w.file);
                crate::repack::set_iq3_room(r.room);
                crate::repack::set_iq2_room(r.room2);
                let on2 = crate::repack::iq2_nibbles() || crate::repack::iq3xxs_nibbles();
                let kinds = [
                    ("IQ3_S", r.s3, r.extra, r.room, crate::repack::iq3_nibbles()),
                    ("IQ2 and IQ3_XXS", r.s2, r.extra2, r.room2, on2),
                ];
                for (kind, bytes, extra, room, on) in kinds.into_iter().filter(|k| k.1 > 0) {
                    eprintln!(
                        "klay: {kind} as nibbles {} ({} MB more than the {} MB of {kind}{}{})",
                        if on { "on" } else { "off" },
                        extra >> 20,
                        bytes >> 20,
                        r.own.map_or(String::new(), |(a, b)| format!(" in layers {a}-{b}")),
                        if room { "" } else { "; no room for it" }
                    );
                }
            }
        }
        // a Q6_K output head is laid out like the experts' Q6_K (repack.rs, q6_lay4; the same size, and the mapped
        // pages are handed back), so its products go through q6_lay_matmul for one vector and gemm_q6_lay from 2
        // (moe.rs form_of), with the same bits: every token of a pass with drafts has its row of logits. Not for a
        // draft file's own mapping (`cache` is false there). TORC_KLAY_HEAD=0 leaves it out
        #[cfg(target_arch = "aarch64")]
        if cache
            && w.cache.is_none()
            && crate::repack::klay_on()
            && crate::repack::klay_type_on(14)
            && !crate::switches::is("TORC_KLAY_HEAD", "0")
            && let Ok(t) = w.head()
        {
            let (cols, rows) = t.shape();
            if t.t.ty == 14 && rows % 4 == 0 {
                let t0 = std::time::Instant::now();
                let b = crate::repack::register_many_klay(&[(t.data, rows, cols, 14)]);
                drop_pages(t.data);
                eprintln!("klay: the head laid out, {} MB in {:.1} s", b >> 20, t0.elapsed().as_secs_f64());
            }
        }
        // TORC_EXPERTS_LARGE=1 (no expert cache, with the file in RAM): each layer's expert packs are copied into a
        // block of large pages and their mapped pages handed back (only one copy is held), so a token's experts cost a
        // few TLB entries instead of one per 4 KiB page. Not for the layers laid out by klay (their copies are what the
        // products read, and they are already on large pages with TORC_KLAY_LARGE). The bytes are the same, so the bits
        // are the same. (not with TORC_Q4X4's repacked experts, which are found by their address in the mapping)
        if crate::switches::on("TORC_EXPERTS_LARGE") && w.cache.is_none() && fits && !crate::repack::on() {
            let t0 = std::time::Instant::now();
            if let Some(wm) = w.warm.as_ref() {
                // a background warm-up would touch the handed-back pages again
                while !wm.done.load(Ordering::Acquire) {
                    std::thread::sleep(std::time::Duration::from_millis(10));
                }
            }
            let (mut n_large, mut bytes) = (0usize, 0usize);
            let mut exl = Vec::with_capacity(w.file.experts.len());
            // TORC_LARGE_LAYERS=a-b: only layers a..b (a machine of a two-machine Inkling, which runs only some layers:
            // the others are never touched, so they never come into RAM)
            let only: Option<(u32, u32)> = crate::switches::get("TORC_LARGE_LAYERS").and_then(|v| {
                let r = v.split_once('-').and_then(|(a, b)| Some((a.trim().parse().ok()?, b.trim().parse().ok()?)));
                if r.is_none() {
                    eprintln!("TORC_LARGE_LAYERS={v}: not a-b (layers a up to b), so every layer is copied");
                }
                r
            });
            for g in 0..w.file.experts.len() {
                let x = &w.file.experts[g];
                if only.is_some_and(|(a, b)| x.layer < a || x.layer >= b) {
                    exl.push(None);
                    continue;
                }
                #[cfg(target_arch = "aarch64")]
                let laid = !w.klay.is_empty() && x.pack.pieces().iter().any(|m| crate::repack::klay_type_on(m.ty));
                #[cfg(not(target_arch = "aarch64"))]
                let laid = false;
                if laid {
                    exl.push(None);
                    continue;
                }
                // a layer's packs are one run of whole pages, so each pack keeps its alignment in the copy
                let (at, n) = x.span();
                let base = (w.file.expert_region.offset + at) as usize;
                let end = base + n as usize;
                match crate::ecache_own::large_leak(end - base) {
                    Some(a) => {
                        a[..end - base].copy_from_slice(&w.mapped()[base..end]);
                        #[cfg(target_arch = "aarch64")]
                        drop_pages(&w.mapped()[base..end]);
                        n_large += 1;
                        bytes += end - base;
                        let a: &'static [u8] = a;
                        exl.push(Some((&a[..end - base], base)));
                    }
                    None => exl.push(None),
                }
            }
            eprintln!(
                "experts on large pages: {n_large} of {} layers, {} MB in {:.1} s",
                w.file.experts.len(),
                bytes >> 20,
                t0.elapsed().as_secs_f64()
            );
            w.exl = exl;
        }
        if !mapless {
            check(&w)?;
            // economy mode: what the hash has just read into the working set makes room for the NPU's copies; the CPU
            // reads what it needs again
            #[cfg(target_arch = "aarch64")]
            if economy {
                drop_pages(w.resident());
            }
        }
        Ok(w)
    }

    /// TORC_RECIPE: puts the requantised copies of the matrices it names in the file's place (recipe.rs).
    fn requantise(&mut self) -> Result<()> {
        let t0 = std::time::Instant::now();
        let mut done = Vec::new();
        for (i, ty) in crate::recipe::plan(&self.file.tensors)? {
            let name = self.file.tensors[i].name.clone();
            let t = self.need(&name)?;
            let ((cols, rows), from, was) = (t.shape(), t.t.ty, t.data.len() as u64);
            let new = Owned::copy(&crate::recipe::requant(from, t.data, cols, rows, ty));
            #[cfg(target_arch = "aarch64")]
            if !self.own.contains_key(&i) {
                drop_pages(t.data);
            }
            let bytes = new.len as u64;
            self.own.insert(i, new);
            (self.file.tensors[i].ty, self.file.tensors[i].bytes) = (ty, bytes);
            done.push((name, from, ty, was, bytes));
        }
        if !done.is_empty() {
            crate::recipe::report(&done, t0.elapsed().as_secs_f64());
        }
        Ok(())
    }

    /// Takes layer l's mapped pages (its tensors, and its routed experts in record g) out of the working set, once
    /// economy mode's NPU has its copy of them. Read again they come back; nothing changes a byte.
    pub fn drop_layer(&self, l: u32, g: u32) {
        #[cfg(target_arch = "aarch64")]
        if let Some(m) = &self.map {
            let pre = format!("blk.{l}.");
            for t in self.file.tensors.iter().filter(|t| t.name.starts_with(&pre)) {
                self.tensor(&t.name).iter().for_each(|r| drop_pages(r.data));
            }
            let (x, at) = (self.layer_experts(g), self.file.expert_region.offset);
            for e in 0..x.n_expert {
                let a = (at + x.pack_at(e)) as usize;
                drop_pages(&m[a..a + x.pack.bytes as usize]);
            }
        }
        #[cfg(not(target_arch = "aarch64"))]
        let _ = (l, g);
    }

    /// The mapping, for the paths that only run with it alive (no expert cache, so never mapless).
    fn mapped(&self) -> &Mmap {
        self.map.as_ref().expect("weights: the mapping is needed here but a mapless load dropped it")
    }

    /// Whether the model file is still mapped (false after a mapless load).
    pub fn is_mapped(&self) -> bool {
        self.map.is_some()
    }

    fn resident(&self) -> &[u8] {
        let r = &self.file.resident;
        &self.mapped()[r.offset as usize..(r.offset + r.bytes) as usize]
    }

    pub fn tensor(&self, name: &str) -> Option<TensorRef<'_>> {
        let i = *self.index.get(name)?;
        let t = &self.file.tensors[i];
        if let Some(v) = self.own.get(&i) {
            return Some(TensorRef { t, data: v.bytes() });
        }
        // a mapless load: the tables it left in the file have no bytes in memory (table_rows reads them)
        self.map.as_ref()?;
        Some(TensorRef { t, data: &self.resident()[t.offset as usize..(t.offset + t.bytes) as usize] })
    }

    /// A tensor's directory entry (type, shape), whether or not its bytes are in memory.
    pub fn entry(&self, name: &str) -> Option<&Tensor> {
        self.index.get(name).map(|&i| &self.file.tensors[i])
    }

    /// Rows of a table looked up a row per token (the n-gram table), row_bytes each, in the order asked: from memory
    /// when the tensor is there, else read from the file (a mapless load, rows.rs).
    pub fn table_rows(&self, name: &str, rows: &[u32]) -> Result<Vec<u8>> {
        let &i = self.index.get(name).ok_or_else(|| format::Error(format!("missing tensor {name}")))?;
        if let Some(r) = self.tables.get(&i) {
            return r.read(rows).map_err(|e| format::Error(format!("{name}: rows from the file: {e}")));
        }
        let t = self.need(name)?;
        let rb = t.row_bytes();
        let mut out = Vec::with_capacity(rows.len() * rb);
        for &r in rows {
            let r = r as usize;
            if (r + 1) * rb > t.data.len() {
                return err(format!("{name}: row {r} out of range"));
            }
            out.extend_from_slice(&t.data[r * rb..(r + 1) * rb]);
        }
        Ok(out)
    }

    /// Asks the system for the pages of these rows of the mapped n-gram table (rb bytes each) before they are read.
    /// Left to be read in as each row is touched, 64 KiB at a time, they hold up a new prompt by seconds. A hint: it
    /// changes no byte. Only on Windows, and only where the table is not in memory (cold_table).
    pub fn table_ahead(&self, rows: &[u32], rb: usize) {
        #[cfg(windows)]
        if let (Some((t0, t1)), Some(map)) = (self.cold_table, &self.map) {
            #[repr(C)]
            struct Range {
                at: *const u8,
                bytes: usize,
            }
            unsafe extern "system" {
                fn GetCurrentProcess() -> *mut core::ffi::c_void;
                fn PrefetchVirtualMemory(h: *mut core::ffi::c_void, n: usize, ranges: *const Range, flags: u32) -> i32;
            }
            const PAGE: usize = 4096;
            let mut pages: Vec<usize> = Vec::with_capacity(rows.len());
            for &r in rows {
                let a = t0 + r as usize * rb;
                if a + rb <= t1 {
                    pages.extend(a / PAGE..=(a + rb - 1) / PAGE);
                }
            }
            pages.sort_unstable();
            pages.dedup();
            // 128 pages a call, the calls spread over the pool
            let parts: Vec<&[usize]> = pages.chunks(128).collect();
            crate::pool::par_for(parts.len(), &|i| {
                let ranges: Vec<Range> = parts[i]
                    .iter()
                    .map(|&p| Range { at: map[p * PAGE..].as_ptr(), bytes: PAGE.min(map.len() - p * PAGE) })
                    .collect();
                // SAFETY: every range lies inside the live mapping, and the call reads pages in without changing them
                unsafe { PrefetchVirtualMemory(GetCurrentProcess(), ranges.len(), ranges.as_ptr(), 0) };
            });
        }
        #[cfg(not(windows))]
        let _ = (rows, rb);
    }

    pub fn need(&self, name: &str) -> Result<TensorRef<'_>> {
        self.tensor(name).ok_or_else(|| format::Error(format!("missing tensor {name}")))
    }

    /// The output head: output.weight, or the token embeddings for a model that ties the two (the small Qwen3.5s), as
    /// llama.cpp does.
    pub fn head(&self) -> Result<TensorRef<'_>> {
        self.tensor("output.weight")
            .or_else(|| self.tensor("token_embd.weight"))
            .ok_or_else(|| format::Error("missing tensor output.weight (and no token_embd.weight to tie it to)".into()))
    }

    /// The layer's tensor `blk.<l>.<suffix>`.
    pub fn layer(&self, l: u32, suffix: &str) -> Result<TensorRef<'_>> {
        self.need(&format!("blk.{l}.{suffix}"))
    }

    /// The routed experts of MoE record g (file.experts[g]).
    pub fn layer_experts(&self, g: u32) -> &Experts {
        &self.file.experts[g as usize]
    }

    /// Experts ids of layer l (MoE record g): their packs and the packs' shape, through the expert cache when there is
    /// one (they are then only valid until the next call, so the caller computes on them first), else slices of the
    /// mapping.
    pub fn experts_of(&self, l: u32, g: u32, ids: &[u32]) -> Result<Vec<(&[u8], &Pack)>> {
        let Some(c) = &self.cache else {
            self.klay_group(g)?;
            return ids.iter().map(|&e| self.expert(g, e)).collect();
        };
        let x = self.layer_experts(g);
        let ptrs = c.take(l, ids)?;
        ids.iter()
            .zip(ptrs)
            .map(|(&e, p)| {
                if e >= x.n_expert {
                    return Err(format::Error(format!("expert {e} out of range")));
                }
                // SAFETY: the cache's slot holds the expert's whole pack and stays live until the cache is asked again
                Ok((unsafe { std::slice::from_raw_parts(p, x.pack.bytes as usize) }, &x.pack))
            })
            .collect()
    }

    /// experts_of in two steps (the cache's ask / settle): the packs, and whether each is in RAM now; the others may
    /// only be read after experts_settle. Without a cache, every pack is the mapping's and all count as in RAM.
    pub fn experts_ask(&self, l: u32, g: u32, ids: &[u32]) -> Result<(Vec<(&[u8], &Pack)>, Vec<bool>)> {
        let Some(c) = &self.cache else {
            self.klay_group(g)?;
            return Ok((ids.iter().map(|&e| self.expert(g, e)).collect::<Result<_>>()?, vec![true; ids.len()]));
        };
        let x = self.layer_experts(g);
        let (ptrs, ready) = c.ask(l, ids)?;
        let packs = ids
            .iter()
            .zip(ptrs)
            .map(|(&e, p)| {
                if e >= x.n_expert {
                    return Err(format::Error(format!("expert {e} out of range")));
                }
                // SAFETY: the cache's slot holds the expert's whole pack and stays live until the next request; the
                // caller only reads a pack that was not in RAM after experts_settle
                Ok((unsafe { std::slice::from_raw_parts(p, x.pack.bytes as usize) }, &x.pack))
            })
            .collect::<Result<_>>()?;
        Ok((packs, ready))
    }

    /// Tells the expert cache every expert a block will ask for on layer l (ExpertCache::plan); nothing without one.
    pub fn experts_plan(&self, l: u32, ids: &[u32]) {
        if let Some(c) = &self.cache {
            c.plan(l, ids);
        }
    }

    /// Completes the reads of the last experts_ask (nothing to do without a cache).
    pub fn experts_settle(&self) -> Result<()> {
        match &self.cache {
            Some(c) => c.settle(),
            None => Ok(()),
        }
    }

    /// TORC_KLAY=1: MoE record g's matrices of the laid-out types (repack::klay_type_on), as (bytes, rows, cols, type).
    #[cfg(target_arch = "aarch64")]
    fn klay_mats(&self, g: u32) -> Result<Vec<(&[u8], usize, usize, u32)>> {
        let mut mats = Vec::new();
        for e in 0..self.layer_experts(g).n_expert {
            let (pack, shape) = self.expert(g, e)?;
            for m in shape.pieces() {
                if crate::repack::klay_type_on(m.ty) && m.rows % 4 == 0 {
                    mats.push((m.of(pack), m.rows as usize, m.cols as usize, m.ty));
                }
            }
        }
        Ok(mats)
    }

    /// TORC_KLAY=1: the layers' own matrices of the laid-out types (repack::klay_type_on; and a Q3_K output head), as
    /// (bytes, rows, cols, type), for the same layout as the experts'. TORC_KLAY_DENSE=0 keeps it to Q3_K. Not the
    /// token embeddings, which are looked up a row at a time, nor a Q6_K head (TORC_KLAY_HEAD's).
    #[cfg(target_arch = "aarch64")]
    fn klay_dense_mats(&self) -> Vec<(&[u8], usize, usize, u32)> {
        static ALL: std::sync::LazyLock<bool> =
            std::sync::LazyLock::new(|| !crate::switches::is("TORC_KLAY_DENSE", "0"));
        let mut mats = Vec::new();
        for t in &self.file.tensors {
            let kind = crate::repack::klay_type_on(t.ty) && (t.ty == 11 || *ALL);
            // (and TORC_RECIPE's head, so that its time is what a K-quant head can do; a Q6_K one is laid out at the
            // load already, and is not laid out a second time here)
            let head = t.name == "output.weight" && (t.ty == 11 || (crate::recipe::on() && t.ty != 14));
            if !kind || !(t.name.starts_with("blk.") || head) {
                continue;
            }
            // economy mode's NPU has its own copy
            let layer = t.name.strip_prefix("blk.").and_then(|r| r.split('.').next()?.parse().ok());
            if layer.is_some_and(crate::npu_hc::holds) {
                continue;
            }
            if let Some(r) = self.tensor(&t.name) {
                let (cols, rows) = r.shape();
                if rows % 4 == 0 {
                    mats.push((r.data, rows, cols, t.ty));
                }
            }
        }
        mats
    }

    /// TORC_KLAY=1: lays out this machine's layers now (every layer on one machine; a pipeline machine's own,
    /// pipe::own_layers), so the layout costs load time rather than the first prompt. Any other layer is still laid out
    /// at its first use. Returns the seconds it took (0 when off).
    pub fn klay_all_now(&self) -> Result<f64> {
        if self.klay.is_empty() {
            return Ok(0.0);
        }
        let t0 = std::time::Instant::now();
        let nl = self.file.blocks.iter().map(|b| b.layer + 1).max().unwrap_or(1).max(1) as usize;
        let own = crate::pipe::own_layers(nl);
        for g in 0..self.klay.len() as u32 {
            let layer = self.file.experts[g as usize].layer as usize;
            if own.is_none_or(|(a, b)| (a..b).contains(&layer)) && !crate::npu_hc::holds(layer) {
                self.klay_group(g)?;
            }
        }
        Ok(t0.elapsed().as_secs_f64())
    }

    /// TORC_KLAY=1: lays out MoE record g's matrices of the laid-out types (repack::register_many_klay) the first time
    /// it is asked for, then takes their mapped pages out of the working set (to the standby list: the copy is what the
    /// products read now, so the machine holds one copy, not two). The first call hands back every layer's such pages,
    /// since the warm-up touched them all and, on two machines, this one never runs the other machine's layers (a
    /// layer's pages come back from the standby list, or the disk, when it is laid out). Does nothing when off or
    /// already done.
    fn klay_group(&self, g: u32) -> Result<()> {
        let Some(once) = self.klay.get(g as usize) else { return Ok(()) };
        if once.get().is_some() {
            return Ok(());
        }
        #[allow(unused_mut)]
        let mut failed = None;
        once.get_or_init(|| {
            #[cfg(target_arch = "aarch64")]
            {
                let t0 = std::time::Instant::now();
                // a background warm-up still running would touch the pages again after they are handed back
                while self.warm.as_ref().is_some_and(|w| !w.done.load(Ordering::Acquire)) {
                    std::thread::sleep(std::time::Duration::from_millis(10));
                }
                self.klay_all.get_or_init(|| {
                    for h in 0..self.klay.len() as u32 {
                        if let Ok(ms) = self.klay_mats(h) {
                            for (d, ..) in &ms {
                                drop_pages(d);
                            }
                        }
                    }
                    // the layers' own K-quant matrices too (the DeltaNet gates and the like), whose products otherwise
                    // unpack every block on every call: laid out once, their mapped pages handed back
                    let dense = self.klay_dense_mats();
                    if !dense.is_empty() {
                        let t1 = std::time::Instant::now();
                        let b = crate::repack::register_many_klay(&dense);
                        for (d, ..) in &dense {
                            drop_pages(d);
                        }
                        eprintln!(
                            "klay: {} of the layers' own K-quant matrices, {:.0} MB in {:.0} ms",
                            dense.len(),
                            b as f64 / 1e6,
                            t1.elapsed().as_secs_f64() * 1e3
                        );
                    }
                });
                let mats = match self.klay_mats(g) {
                    Ok(m) => m,
                    Err(x) => {
                        failed = Some(x);
                        return;
                    }
                };
                let b = crate::repack::register_many_klay(&mats);
                for (d, ..) in &mats {
                    drop_pages(d);
                }
                eprintln!(
                    "klay: layer record {g}: {} matrices, {:.0} MB in {:.0} ms",
                    mats.len(),
                    b as f64 / 1e6,
                    t0.elapsed().as_secs_f64() * 1e3
                );
            }
        });
        failed.map_or(Ok(()), Err)
    }

    /// Expert e of MoE record g: its pack (a slice of the mapping, or of its large-page copy) and the pack's shape.
    /// After a mapless load the routed experts go through the expert cache, and an expert asked for here by name (the
    /// NPU's hot experts, read once at load) is read from the file into memory of its own, kept with the weights.
    pub fn expert(&self, g: u32, e: u32) -> Result<(&[u8], &Pack)> {
        let x = self.layer_experts(g);
        if e >= x.n_expert {
            return err(format!("expert {e} out of range"));
        }
        let at = (self.file.expert_region.offset + x.pack_at(e)) as usize;
        let n = x.pack.bytes as usize;
        if let Some(Some((a, base))) = self.exl.get(g as usize) {
            return Ok((&a[at - base..at - base + n], &x.pack));
        }
        if let Some(m) = &self.map {
            return Ok((&m[at..at + n], &x.pack));
        }
        let mut direct = self.direct.lock().unwrap_or_else(|p| p.into_inner());
        let o = match direct.entry((g, e)) {
            std::collections::hash_map::Entry::Occupied(o) => o.into_mut(),
            std::collections::hash_map::Entry::Vacant(v) => {
                let read = || -> std::io::Result<Owned> {
                    use std::io::{Read, Seek, SeekFrom};
                    let mut f = fs::File::open(&self.path)?;
                    f.seek(SeekFrom::Start(at as u64))?;
                    let mut bytes = vec![0u8; n];
                    f.read_exact(&mut bytes)?;
                    Ok(Owned::copy(&bytes))
                };
                let o =
                    read().map_err(|err| format::Error(format!("{}: expert {e} of record {g}: {err}", self.path)))?;
                v.insert(o)
            }
        };
        let (p, len) = (o.buf.as_ptr() as *const u8, o.len);
        // SAFETY: an entry is never removed or changed once in `direct`, and its bytes live in the entry's own heap
        // block, which stays put when the map moves the entry; so they last as long as `self`
        Ok((unsafe { std::slice::from_raw_parts(p, len) }, &x.pack))
    }
}

#[cfg(all(test, any(windows, target_os = "linux", target_os = "macos")))]
mod mem_tests {
    #[test]
    fn the_machines_memory_is_known() {
        let total = super::total_phys().expect("installed memory");
        assert!(total >= 1 << 28, "{total}");
        // free memory is known on Windows and Linux, and is never more than what is installed
        #[cfg(any(windows, target_os = "linux"))]
        {
            let avail = super::avail_phys().expect("free memory");
            assert!(avail > 0 && avail <= total, "{avail} of {total}");
        }
    }
}

#[cfg(test)]
mod room_tests {
    use super::{CACHE_SPARE, SPARE, cache_budget, room_of, short_line};

    const GB: u64 = 1 << 30;

    /// On machines of 16 to 64 GB, with more or less of it free: a model that just fits is held whole, one that misses
    /// by half a GB gets a cache short of its experts by that and what the cache leaves more than the fit test, and
    /// what is left free is the same however big the model is.
    #[test]
    fn a_model_that_just_misses_gets_a_cache_that_just_misses() {
        for total in [16, 24, 32, 64] {
            for (held, npu) in [(4, 0), (6, 0), (6, 2), (20, 0)] {
                let free = (total * GB).saturating_sub(held * GB).max(9 * GB);
                let (room, by_free) = room_of(Some(total * GB), Some(free), npu * GB);
                assert!(room <= total * GB / 10 * 8 && room + SPARE + npu * GB <= free);
                // the weights that stay in memory beside the experts
                let own = 2 * GB;
                let budget = |need: u64| cache_budget(free, own, npu * GB, need - own);
                if by_free {
                    let missed = room + GB / 2;
                    let short = (missed - own).saturating_sub(GB / 2 + CACHE_SPARE - SPARE).max(2 * GB);
                    assert_eq!(budget(missed), short, "{total} GB, {free} free");
                }
                let left = free - own - npu * GB;
                assert_eq!(budget(200 * GB), (left - CACHE_SPARE).max(2 * GB), "{total} GB, {free} free");
            }
        }
        // the free memory decides on a small machine, the installed memory on a big one with little else running
        assert_eq!(room_of(Some(16 * GB), Some(12 * GB), 0), (10 * GB, true));
        assert_eq!(room_of(Some(64 * GB), Some(60 * GB), 0), (64 * GB / 10 * 8, false));
        // free memory unknown (a Mac), or almost none: the least a cache gets
        assert_eq!(cache_budget(0, 3 * GB, 0, 20 * GB), 2 * GB);
        assert_eq!(cache_budget(4 * GB, 3 * GB, 0, 20 * GB), 2 * GB);
        assert_eq!(cache_budget(30 * GB, 3 * GB, 0, GB), GB);
    }

    /// A model without experts gets the message too, and both start as the app looks for (notices.js).
    #[test]
    fn a_model_short_of_memory_says_so_with_experts_or_without() {
        let say = |experts| short_line(12 * GB, 10 * GB, 0, experts);
        for s in [say(true), say(false)] {
            assert!(s.starts_with("memory: this model needs 12.0 GB held in memory and 12.0 GB is free now"), "{s}");
        }
        assert!(say(true).contains("its experts") && !say(false).contains("expert"));
    }
}

#[cfg(test)]
mod type_tests {
    use format::write::{plan, write};
    use format::*;

    /// A file whose experts' gate is Q8_K (no kernel here) is refused at load, naming the weight and its type, and
    /// the same file with Q8_0 there loads. IQ2_S, which this used to be about, is a weight ToRc can run now, so the
    /// same file with IQ2_S there is now asserted to load.
    #[test]
    fn a_type_with_no_kernel_is_refused_at_load() {
        let dir = std::env::temp_dir().join(format!("torc-types-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let tiny = |gate_ty: u32, name: &str| {
            let path = dir.join(name).to_str().unwrap().to_string();
            let piece = |name: &str, ty: u32, rows: u32, cols: u32, at| Piece {
                name: name.into(),
                ty,
                rows,
                cols,
                at,
                bytes: matrix_bytes(ty, rows as u64, cols as u64).unwrap(),
                origin: Origin::default(),
                stride: 0,
            };
            let gate = piece("blk.0.ffn_gate_exps.weight", gate_ty, 64, 256, 0);
            let up = piece("blk.0.ffn_up_exps.weight", 8, 64, 256, page_up(gate.bytes));
            let down = piece("blk.0.ffn_down_exps.weight", 8, 256, 64, page_up(up.at + up.bytes));
            let pack_bytes = page_up(down.at + down.bytes);
            let t = |name: &str, dims: [u64; 4]| Tensor {
                name: name.into(),
                ty: 0,
                n_dims: 2,
                dims,
                bytes: 4 * dims[0] * dims[1],
                ..Default::default()
            };
            let d = Directory {
                metadata: 0u64.to_le_bytes().to_vec(),
                source: None,
                tensors: vec![
                    t("token_embd.weight", [256, 10, 1, 1]),
                    t("blk.0.ffn_gate_inp.weight", [256, 3, 1, 1]),
                    t("blk.0.attn_q.weight", [256, 256, 1, 1]),
                ],
                experts: vec![Experts {
                    layer: 0,
                    n_expert: 3,
                    n_used: 2,
                    d_in: 256,
                    width: 64,
                    first: 0,
                    pack: Pack { bytes: pack_bytes, gate, up, down },
                    crcs: vec![],
                }],
            };
            write(&path, plan(d, "qwen35moe").unwrap(), |_, _, _| Ok(()), |_, _, _| Ok(())).unwrap();
            path
        };
        let bad = tiny(15, "q8k.torc");
        match super::Weights::load_with(&bad, false) {
            Ok(_) => panic!("a Q8_K weight was loaded"),
            Err(e) => assert!(
                e.0.contains("blk.0.ffn_gate_exps.weight is Q8_K (ggml type 15), a type ToRc has no kernel for"),
                "{}",
                e.0
            ),
        }
        assert!(super::Weights::load_with(&tiny(8, "q8.torc"), false).is_ok());
        // the IQ2_S file this test used to be written about: a kernel for it is what makes the model runnable at all,
        // so the load gate has to let it through.
        assert!(super::Weights::load_with(&tiny(22, "iq2s.torc"), false).is_ok());
        std::fs::remove_dir_all(&dir).ok();
    }
}
