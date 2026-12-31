//! pool.rs - one compute pool for everything.
//!
//! Pinned workers spin between runs, the caller acts as thread 0, and items are split statically (tid, tid + n, ...).
//! TORC_POOL=rayon swaps in rayon, for comparison. ToRc's attention runs on the same pool, so no second set of threads
//! competes for the cores.

#[cfg(windows)]
use std::ffi::c_void;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicBool, AtomicPtr, AtomicU64, Ordering};
use std::time::{Duration, Instant};

#[cfg(windows)]
unsafe extern "system" {
    fn GetCurrentThread() -> *mut c_void;
    fn SetThreadAffinityMask(h: *mut c_void, mask: usize) -> usize;
    fn GetCurrentProcess() -> *mut c_void;
    fn SetProcessAffinityMask(h: *mut c_void, mask: usize) -> i32;
    fn GetProcessAffinityMask(h: *mut c_void, process: *mut usize, system: *mut usize) -> i32;
}

pub struct Pool {
    pub threads: usize,
    rayon: bool,
    own: Option<OwnPool>,
    /// each thread's CPU when pinned (thread 0 is the caller)
    cpus: Vec<i32>,
    /// whether the threads are pinned now (set_pin changes it)
    pinned: AtomicBool,
    /// the CPUs the process was started on, which an unpinned pool on Linux and a pinned one on Windows go back to
    home: Home,
}

/// The CPUs a process may run on: Windows' affinity mask (processor group 0), Linux's CPU set.
#[cfg(windows)]
type Home = usize;
#[cfg(not(windows))]
type Home = [u64; 16];

/// The CPUs this process (on Linux, this thread) may run on now.
fn home() -> Home {
    #[cfg(windows)]
    {
        let (mut p, mut s) = (0usize, 0usize);
        // SAFETY: a Win32 call on this process's pseudo-handle, writing two locals
        unsafe { GetProcessAffinityMask(GetCurrentProcess(), &mut p, &mut s) };
        p
    }
    #[cfg(target_os = "linux")]
    {
        unsafe extern "C" {
            fn sched_getaffinity(pid: i32, size: usize, mask: *mut u64) -> i32;
        }
        let mut set = [0u64; 16];
        // SAFETY: pid 0 is this thread, and the set is a whole cpu_set_t
        unsafe { sched_getaffinity(0, std::mem::size_of_val(&set), set.as_mut_ptr()) };
        set
    }
    #[cfg(not(any(windows, target_os = "linux")))]
    {
        [0; 16]
    }
}

// SAFETY: the pool is driven from one thread at a time, which is how the forward pass uses it
unsafe impl Send for Pool {}
unsafe impl Sync for Pool {}

static POOL: OnceLock<Pool> = OnceLock::new();

/// The logical CPUs of the fastest core class (processor group 0), in order: the P-cores of a hybrid part (both
/// threads of each), every CPU of a uniform one (on ARM the clocks decide, see fast_cores). Every thread of a pool
/// split takes an equal share, so one slow core sets the pace. None where this is not known.
pub fn fast_cpus() -> Option<Vec<i32>> {
    let mut cpus: Vec<i32> = fast_cores()?.into_iter().flatten().collect();
    cpus.sort_unstable();
    Some(cpus)
}

/// The cores of the fastest class, each as its logical CPUs (two on a core with SMT), in order.
fn fast_cores() -> Option<Vec<Vec<i32>>> {
    #[cfg(windows)]
    {
        const RELATION_PROCESSOR_CORE: u32 = 0;
        let bytes = processor_info(RELATION_PROCESSOR_CORE)?;
        // SYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX: Relationship u32 @0, Size u32 @4, then PROCESSOR_RELATIONSHIP: Flags
        // u8 @8, EfficiencyClass u8 @9, GroupCount u16 @30, GroupMask[] @32 (GROUP_AFFINITY: Mask usize, Group u16, 16
        // bytes on 64-bit)
        let mut cores: Vec<(u8, Vec<i32>)> = Vec::new();
        let mut off = 0usize;
        while off + 32 <= bytes.len() {
            let rd32 = |o: usize| u32::from_le_bytes(bytes[o..o + 4].try_into().unwrap());
            let size = rd32(off + 4) as usize;
            if size == 0 {
                break;
            }
            let class = bytes[off + 9];
            let groups = u16::from_le_bytes([bytes[off + 30], bytes[off + 31]]) as usize;
            let mut ids = Vec::new();
            for g in 0..groups {
                let ga = off + 32 + 16 * g;
                let mask = u64::from_le_bytes(bytes[ga..ga + 8].try_into().unwrap());
                let group = u16::from_le_bytes([bytes[ga + 8], bytes[ga + 9]]);
                if group == 0 {
                    ids.extend((0..64).filter(|i| mask >> i & 1 == 1));
                }
            }
            if !ids.is_empty() {
                cores.push((class, ids));
            }
            off += size;
        }
        let top = cores.iter().map(|c| c.0).max()?;
        // on ARM the class alone does not say it: some parts report their clusters as different efficiency classes
        // though the cores are the same design (a Snapdragon X, 4 and 4). There the top class is taken alone only
        // where it is the faster one (a Snapdragon X2 Elite, 12 and 6)
        let all = cfg!(target_arch = "aarch64") && {
            let mhz = max_mhz();
            let of = |top_class: bool| -> Vec<u32> {
                cores.iter().filter(|c| (c.0 == top) == top_class).map(|c| mhz_of(&mhz, &c.1)).collect()
            };
            !top_is_faster(&of(true), &of(false))
        };
        let mut cores: Vec<Vec<i32>> = cores.into_iter().filter(|c| all || c.0 == top).map(|c| c.1).collect();
        cores.sort_unstable();
        Some(cores)
    }
    #[cfg(target_os = "linux")]
    {
        fast_cores_linux()
    }
    #[cfg(target_os = "macos")]
    {
        fast_cores_macos()
    }
    #[cfg(not(any(windows, target_os = "linux", target_os = "macos")))]
    {
        None
    }
}

/// Parses a Linux kernel CPU list (e.g. "0-3,6,8-9") into sorted, unique logical CPU ids.
#[cfg(any(target_os = "linux", test))]
fn parse_cpu_list(s: &str) -> Vec<i32> {
    let mut out = Vec::new();
    for part in s.trim().split(',') {
        let part = part.trim();
        if part.is_empty() {
            continue;
        }
        if let Some((a, b)) = part.split_once('-') {
            if let (Ok(lo), Ok(hi)) = (a.trim().parse::<i32>(), b.trim().parse::<i32>())
                && lo >= 0
                && hi >= lo
            {
                out.extend(lo..=hi);
            }
        } else if let Ok(v) = part.parse::<i32>()
            && v >= 0
        {
            out.push(v);
        }
    }
    out.sort_unstable();
    out.dedup();
    out
}

/// Splits physical cores by their max clock and keeps only the top class when it beats the rest (top_is_faster).
#[cfg(any(target_os = "linux", test))]
fn select_fast_cores_by_freq(cores: Vec<(Vec<i32>, u32)>) -> Vec<Vec<i32>> {
    let max_f = cores.iter().map(|(_, f)| *f).max().unwrap_or(0);
    if max_f > 0 {
        let is_top = |f: u32| f as u64 * 100 >= max_f as u64 * 95;
        let top_f: Vec<u32> = cores.iter().filter(|(_, f)| is_top(*f)).map(|(_, f)| *f).collect();
        let rest_f: Vec<u32> = cores.iter().filter(|(_, f)| !is_top(*f)).map(|(_, f)| *f).collect();
        if top_is_faster(&top_f, &rest_f) {
            let mut out: Vec<Vec<i32>> = cores.into_iter().filter(|(_, f)| is_top(*f)).map(|(c, _)| c).collect();
            out.sort_unstable();
            return out;
        }
    }
    let mut out: Vec<Vec<i32>> = cores.into_iter().map(|(c, _)| c).collect();
    out.sort_unstable();
    out
}

/// The online CPUs that are also allowed ones. All of them where that leaves none, or where the allowed ones are not
/// known (an empty list).
#[cfg(any(target_os = "linux", test))]
fn only_allowed(online: Vec<i32>, allowed: &[i32]) -> Vec<i32> {
    let left: Vec<i32> = online.iter().copied().filter(|c| allowed.contains(c)).collect();
    if left.is_empty() { online } else { left }
}

/// The first of these cores that have at most `most` logical CPUs between them. Cores are kept or dropped whole, but
/// there is always one: a first core with more CPUs than that keeps `most` of them.
#[cfg(any(target_os = "linux", test))]
fn cap_cores(mut cores: Vec<Vec<i32>>, most: usize) -> Vec<Vec<i32>> {
    let mut cpus = 0;
    let whole = cores
        .iter()
        .take_while(|c| {
            cpus += c.len();
            cpus <= most
        })
        .count();
    cores.truncate(whole.max(1));
    if whole == 0
        && let Some(c) = cores.first_mut()
    {
        c.truncate(most.max(1));
    }
    cores
}

/// What this process was started with on Linux: the CPUs it may run on (taskset, a container's cpuset; empty where the
/// kernel does not say) and how many it may keep busy, which a container's CPU quota lowers too. Read once, before the
/// pool pins any thread (init asks for the cores first): afterwards both would give a pinned thread's one CPU.
#[cfg(target_os = "linux")]
fn start_limits() -> &'static (Vec<i32>, usize) {
    static L: OnceLock<(Vec<i32>, usize)> = OnceLock::new();
    L.get_or_init(|| {
        let allowed = std::fs::read_to_string("/proc/self/status")
            .ok()
            .and_then(|s| s.lines().find_map(|l| l.strip_prefix("Cpus_allowed_list:")).map(parse_cpu_list))
            .unwrap_or_default();
        (allowed, std::thread::available_parallelism().map_or(usize::MAX, |n| n.get()))
    })
}

/// Physical cores of the fastest class on Linux, from sysfs: Intel hybrid P-cores (/sys/devices/cpu_core/cpus) where
/// exposed, else physical core grouping (topology/core_cpus_list) filtered by cpufreq/cpuinfo_max_freq. Only CPUs this
/// process may run on, and no more of them than it may keep busy (start_limits). The CPUs it may not use go before the
/// class is chosen, so a process held to the slow cores gets those.
#[cfg(target_os = "linux")]
fn fast_cores_linux() -> Option<Vec<Vec<i32>>> {
    let (allowed, most) = start_limits();
    let online = std::fs::read_to_string("/sys/devices/system/cpu/online")
        .ok()
        .map(|s| only_allowed(parse_cpu_list(&s), allowed))
        .filter(|v| !v.is_empty())?;
    let mut seen = std::collections::BTreeSet::new();
    let mut cores: Vec<Vec<i32>> = Vec::new();
    for &c in &online {
        if !seen.insert(c) {
            continue;
        }
        let base = format!("/sys/devices/system/cpu/cpu{c}/topology");
        let sibs = std::fs::read_to_string(format!("{base}/core_cpus_list"))
            .or_else(|_| std::fs::read_to_string(format!("{base}/thread_siblings_list")))
            .ok()
            .map(|s| parse_cpu_list(&s))
            .map(|v| v.into_iter().filter(|id| online.contains(id)).collect::<Vec<_>>())
            .filter(|v| !v.is_empty())
            .unwrap_or_else(|| vec![c]);
        for &id in &sibs {
            seen.insert(id);
        }
        cores.push(sibs);
    }
    if cores.is_empty() {
        return None;
    }
    // Hybrid Intel parts expose their P-cores here on bare-metal Linux.
    if let Ok(s) = std::fs::read_to_string("/sys/devices/cpu_core/cpus") {
        let p_cpus = parse_cpu_list(&s);
        let p_cores: Vec<Vec<i32>> =
            cores.iter().filter(|c| c.first().is_some_and(|id| p_cpus.contains(id))).cloned().collect();
        if !p_cores.is_empty() {
            let mut out = p_cores;
            out.sort_unstable();
            return Some(cap_cores(out, *most));
        }
    }
    let with_freq: Vec<(Vec<i32>, u32)> = cores
        .into_iter()
        .map(|c| {
            let f = c
                .first()
                .and_then(|id| {
                    std::fs::read_to_string(format!("/sys/devices/system/cpu/cpu{id}/cpufreq/cpuinfo_max_freq")).ok()
                })
                .and_then(|s| s.trim().parse::<u32>().ok())
                .unwrap_or(0);
            (c, f)
        })
        .collect();
    Some(cap_cores(select_fast_cores_by_freq(with_freq), *most))
}

/// Physical cores of the fastest class on macOS: performance cores on Apple Silicon (hw.perflevel0.physicalcpu),
/// falling back to total physical cores (hw.physicalcpu) where perflevels are not reported.
#[cfg(target_os = "macos")]
fn fast_cores_macos() -> Option<Vec<Vec<i32>>> {
    fn sysctl_u32(name: &std::ffi::CStr) -> Option<u32> {
        use std::ffi::{c_char, c_void};
        unsafe extern "C" {
            fn sysctlbyname(
                name: *const c_char,
                oldp: *mut c_void,
                oldlenp: *mut usize,
                newp: *mut c_void,
                newlen: usize,
            ) -> i32;
        }
        let mut val = 0u32;
        let mut len = std::mem::size_of::<u32>();
        // SAFETY: val holds len bytes and sysctlbyname writes at most len bytes into it.
        let r = unsafe {
            sysctlbyname(name.as_ptr(), std::ptr::from_mut(&mut val).cast(), &mut len, std::ptr::null_mut(), 0)
        };
        (r == 0 && len == std::mem::size_of::<u32>() && val > 0).then_some(val)
    }
    let n = sysctl_u32(c"hw.perflevel0.physicalcpu").or_else(|| sysctl_u32(c"hw.physicalcpu"))? as i32;
    Some((0..n).map(|c| vec![c]).collect())
}

/// What GetLogicalProcessorInformationEx says of one relationship, as its bytes.
#[cfg(windows)]
fn processor_info(rel: u32) -> Option<Vec<u8>> {
    unsafe extern "system" {
        fn GetLogicalProcessorInformationEx(rel: u32, buf: *mut u8, len: *mut u32) -> i32;
    }
    let mut len = 0u32;
    // SAFETY: with a null buffer the call only writes the size it needs into len
    unsafe { GetLogicalProcessorInformationEx(rel, std::ptr::null_mut(), &mut len) };
    if len == 0 {
        return None;
    }
    let mut buf = vec![0u64; (len as usize).div_ceil(8)];
    let b = buf.as_mut_ptr().cast::<u8>();
    // SAFETY: b is buf, at least len bytes (len rounded up to whole u64s); a call that would need more fails instead
    if unsafe { GetLogicalProcessorInformationEx(rel, b, &mut len) } == 0 {
        return None;
    }
    // SAFETY: the call wrote len bytes into buf, which holds at least that many
    Some(unsafe { std::slice::from_raw_parts(b, len as usize) }.to_vec())
}

/// The CPUs that share each second level cache, as masks (processor group 0): the clusters of an ARM part.
#[cfg(all(windows, target_arch = "aarch64"))]
fn l2_masks() -> Vec<u64> {
    const RELATION_CACHE: u32 = 2;
    let bytes = processor_info(RELATION_CACHE).unwrap_or_default();
    let (mut out, mut off) = (Vec::new(), 0usize);
    // Relationship u32 @0, Size u32 @4, then CACHE_RELATIONSHIP: Level u8 @8, GroupMask @40 (Mask u64, Group u16)
    while off + 50 <= bytes.len() {
        let size = u32::from_le_bytes(bytes[off + 4..off + 8].try_into().unwrap()) as usize;
        if size == 0 {
            break;
        }
        if bytes[off + 8] == 2 && bytes[off + 48..off + 50] == [0, 0] {
            out.push(u64::from_le_bytes(bytes[off + 40..off + 48].try_into().unwrap()));
        }
        off += size;
    }
    out
}

/// The CPUs that share each second level cache, as masks on Linux ARM64 (the L2 clusters of an ARM part).
#[cfg(all(target_os = "linux", target_arch = "aarch64"))]
fn l2_masks() -> Vec<u64> {
    let mut out = Vec::new();
    let online =
        std::fs::read_to_string("/sys/devices/system/cpu/online").ok().map(|s| parse_cpu_list(&s)).unwrap_or_default();
    for c in online {
        let dir = format!("/sys/devices/system/cpu/cpu{c}/cache");
        let Ok(entries) = std::fs::read_dir(&dir) else { continue };
        for e in entries.flatten() {
            let p = e.path();
            let lvl = std::fs::read_to_string(p.join("level")).ok().and_then(|s| s.trim().parse::<u8>().ok());
            if lvl != Some(2) {
                continue;
            }
            if let Ok(s) = std::fs::read_to_string(p.join("shared_cpu_list")) {
                let m = parse_cpu_list(&s).into_iter().filter(|&id| id < 64).fold(0u64, |acc, id| acc | (1u64 << id));
                if m != 0 && !out.contains(&m) {
                    out.push(m);
                }
            }
        }
    }
    out.sort_unstable();
    out
}

/// n of these CPUs, as many from each cluster as from the next, in order: 8 on a Snapdragon X2 Elite are four and four,
/// so each cluster's cache and its way to memory serve four and not six. The first n where the clusters do not cover
/// them.
#[cfg_attr(
    not(any(all(windows, target_arch = "aarch64"), all(target_os = "linux", target_arch = "aarch64"))),
    allow(dead_code)
)]
fn over_clusters(cpus: &[i32], clusters: &[u64], n: usize) -> Vec<i32> {
    let sets: Vec<Vec<i32>> =
        clusters.iter().map(|m| cpus.iter().copied().filter(|&c| c < 64 && m >> c & 1 == 1).collect()).collect();
    if sets.iter().map(|s| s.len()).sum::<usize>() != cpus.len() {
        return cpus[..n].to_vec();
    }
    let mut out: Vec<i32> = (0..cpus.len()).flat_map(|k| sets.iter().filter_map(move |s| s.get(k).copied())).collect();
    out.truncate(n);
    out.sort_unstable();
    out
}

/// Whether the cores of the top class are the faster ones: at least half of all the cores, and the slowest of them more
/// than 5% above the fastest of the rest, by the highest clock Windows gives for each. A clock it does not give is 0.
/// (Some Snapdragon X Elite parts let two cores alone go higher: those are not a class to run on by themselves.)
#[cfg(any(windows, target_os = "linux", test))]
fn top_is_faster(top: &[u32], rest: &[u32]) -> bool {
    let (Some(&slowest), Some(&fastest)) = (top.iter().min(), rest.iter().max()) else { return false };
    top.len() >= rest.len() && fastest > 0 && slowest as u64 * 100 > fastest as u64 * 105
}

/// The highest clock of a core, by its first CPU.
#[cfg(windows)]
fn mhz_of(mhz: &[u32], cpus: &[i32]) -> u32 {
    cpus.first().and_then(|&c| mhz.get(c as usize)).copied().unwrap_or(0)
}

/// Each logical CPU's highest clock in MHz, in CPU order; empty where Windows does not say.
#[cfg(windows)]
fn max_mhz() -> Vec<u32> {
    #[link(name = "powrprof")]
    unsafe extern "system" {
        fn CallNtPowerInformation(level: i32, i: *const u8, il: u32, o: *mut u8, ol: u32) -> i32;
    }
    const PROCESSOR_INFORMATION: i32 = 11;
    // PROCESSOR_POWER_INFORMATION: Number, MaxMhz, CurrentMhz, MhzLimit, MaxIdleState, CurrentIdleState, all u32
    let n = std::thread::available_parallelism().map_or(1, |n| n.get()).max(64);
    let mut buf = vec![[0u32; 6]; n];
    // SAFETY: the call writes at most ol bytes into buf, which is that long
    let r = unsafe {
        let ol = std::mem::size_of_val(&buf[..]) as u32;
        CallNtPowerInformation(PROCESSOR_INFORMATION, std::ptr::null(), 0, buf.as_mut_ptr().cast(), ol)
    };
    if r != 0 {
        return Vec::new();
    }
    let mut out = vec![0; n];
    for e in &buf {
        if e[1] > 0 && (e[0] as usize) < n {
            out[e[0] as usize] = e[1];
        }
    }
    out
}

/// The first n CPUs of the fastest class, one per core before any core's second (SMT) thread, so n threads land on as
/// many cores as there are. CPUs 0..n would put them on n / 2 cores of an SMT part, and a decode step is bound by how
/// much each core can have in flight from memory. With n = all of them the order still puts each core's first thread
/// first, so a narrower width (set_width, the decode threads) lands on whole cores. On ARM fewer threads than cores are
/// shared out over the clusters (over_clusters). None where the cores are not known or n is above their CPU count.
/// TORC_SPREAD=0 uses CPUs 0..n.
fn spread_cpus(n: usize) -> Option<Vec<i32>> {
    if crate::switches::is("TORC_SPREAD", "0") {
        return None;
    }
    let cores = fast_cores()?;
    let deepest = cores.iter().map(|c| c.len()).max()?;
    let cpus: Vec<i32> = (0..deepest).flat_map(|t| cores.iter().filter_map(move |c| c.get(t).copied())).collect();
    #[cfg(any(all(windows, target_arch = "aarch64"), all(target_os = "linux", target_arch = "aarch64")))]
    if n < cpus.len() {
        return Some(over_clusters(&cpus, &l2_masks(), n));
    }
    (n <= cpus.len()).then(|| cpus[..n].to_vec())
}

/// The cores of the fastest class (their count, not their threads), or None where not known.
pub fn fast_core_count() -> Option<usize> {
    fast_cores().map(|c| c.len())
}

/// How many of the pool's threads a run uses (0: all). Set around the decode steps (set_width / Width) so a reply can
/// run on fewer threads than a prompt read: on an SMT part the prompt gains from both threads of each core, while one
/// token at a time is bound by memory and the second thread of a core only competes for it. The threads past the width
/// sit the run out; the items and bits are the same.
static WIDTH: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

/// Sets the width (0: all threads) and returns the previous one.
pub fn set_width(w: usize) -> usize {
    WIDTH.swap(w, Ordering::Relaxed)
}

/// The decode width: TORC_DECODE_THREADS, else the tuned "decode_threads" (torc-tune), else 0 (all threads).
pub fn decode_width() -> usize {
    static W: OnceLock<usize> = OnceLock::new();
    *W.get_or_init(|| {
        crate::switches::num("TORC_DECODE_THREADS")
            .or_else(|| crate::tune::get("decode_threads").map(|v| v as usize))
            .unwrap_or(0)
    })
}

/// A decode width that overrides decode_width() (usize::MAX: none), for torc-tune, which measures each width in turn.
static FORCED: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(usize::MAX);

/// Forces the decode width (usize::MAX lifts it).
pub fn force_decode_width(w: usize) {
    FORCED.store(w, Ordering::Relaxed);
}

/// Holds the decode width for its lifetime (a decode step), then puts the previous width back.
pub struct Width(usize);

impl Width {
    pub fn decode() -> Width {
        let w = match FORCED.load(Ordering::Relaxed) {
            usize::MAX => decode_width(),
            w => w,
        };
        Width(set_width(w))
    }
}

impl Drop for Width {
    fn drop(&mut self) {
        set_width(self.0);
    }
}

/// Creates the pool (once): `n` threads on [`spread_cpus`] (else CPUs 0..n), or, with n = 0, one thread per CPU of
/// [`fast_cpus`]. The caller is thread 0, pinned to the first CPU. There are never more threads than CPUs: a thread
/// pinned to a CPU that doesn't exist slows every step of the pool down badly.
pub fn init(n: usize) -> &'static Pool {
    POOL.get_or_init(|| {
        let ncpu = std::thread::available_parallelism().map_or(n, |p| p.get());
        let n = if n > ncpu {
            eprintln!("threads: {n} asked, this machine has {ncpu} CPUs: using {ncpu}");
            ncpu
        } else {
            n
        };
        let cpus: Vec<i32> = match (n, fast_cpus()) {
            (0, Some(c)) => spread_cpus(c.len()).unwrap_or(c),
            (0, None) => (0..std::thread::available_parallelism().map_or(8, |p| p.get()) as i32).collect(),
            _ => spread_cpus(n).unwrap_or_else(|| (0..n as i32).collect()),
        };
        let n = cpus.len();
        let home = home();
        let rayon = crate::switches::is("TORC_POOL", "rayon");
        if rayon {
            #[cfg(target_os = "macos")]
            user_initiated();
            crate::init_threads(n);
            return Pool { threads: n, rayon, own: None, cpus, pinned: AtomicBool::new(false), home };
        }
        // TORC_PIN=0: no thread is pinned, and the process is held to the fastest class's CPUs instead,
        // so the OS can move a worker off a core that something else (a scanner, a sensor poller) takes for a moment.
        // Pinned, every sweep waits for that one worker.
        // Pinned by default on Windows only: there the engine reads the core classes and pins to the right CPUs. On
        // Linux and macOS it can't see them yet, so pinning would place workers blind (slow cores on a big.LITTLE
        // part), and the OS's scheduler does better. TORC_PIN=1 pins on Linux too (CPUs 0..n); macOS has no way to pin
        // a thread to a core, so there it changes nothing.
        let pin = match crate::switches::get("TORC_PIN") {
            Some(v) => v != "0",
            None => cfg!(windows),
        };
        let own = Some(OwnPool::new(pin.then_some(&cpus[..]), n));
        #[cfg(windows)]
        // SAFETY: Win32 affinity calls on this thread's and this process's pseudo-handles, with masks of real CPUs
        unsafe {
            if pin {
                if let Some(m) = mask(cpus[0]) {
                    SetThreadAffinityMask(GetCurrentThread(), m);
                }
            } else if let Some(f) = fast_cpus() {
                SetProcessAffinityMask(GetCurrentProcess(), f.iter().filter_map(|&c| mask(c)).fold(0, |m, b| m | b));
            }
        }
        #[cfg(target_os = "linux")]
        if pin {
            pin_linux(cpus[0]);
        }
        Pool { threads: n, rayon, own, cpus, pinned: AtomicBool::new(pin), home }
    })
}

/// Pins the pool's threads to their CPUs, or frees them, while it runs: what TORC_PIN chooses at the start, with the
/// same result. For torc-tune, which measures both, and for apply_tuned_pin. Returns false where there is nothing to
/// change: rayon's pool, or macOS, which has no way to pin a thread.
pub fn set_pin(pin: bool) -> bool {
    let p = get();
    let Some(o) = &p.own else { return false };
    if !cfg!(any(windows, target_os = "linux")) {
        return false;
    }
    // every thread sets its own CPUs, so all of them must take part
    let was = set_width(0);
    #[cfg(windows)]
    // SAFETY: as in init: Win32 affinity calls on pseudo-handles, with masks of real CPUs
    unsafe {
        // unpinned, the process is held to the fastest class's CPUs (as init does); pinned, it has the CPUs it started
        // with, since a thread can only be pinned inside its process's set
        let fast = fast_cpus().map(|f| f.iter().filter_map(|&c| mask(c)).fold(0, |m, b| m | b)).filter(|&m| m != 0);
        let all = if pin { p.home } else { fast.unwrap_or(p.home) };
        if all != 0 {
            SetProcessAffinityMask(GetCurrentProcess(), all);
        }
        o.run(&|t, _| {
            let m = if pin { mask(p.cpus[t]) } else { Some(all) };
            if let Some(m) = m.filter(|&m| m != 0) {
                SetThreadAffinityMask(GetCurrentThread(), m);
            }
        });
    }
    #[cfg(target_os = "linux")]
    o.run(&|t, _| {
        if pin {
            pin_linux(p.cpus[t]);
        } else {
            unsafe extern "C" {
                fn sched_setaffinity(pid: i32, size: usize, mask: *const u64) -> i32;
            }
            // SAFETY: pid 0 is this thread, and the set is a whole cpu_set_t
            unsafe { sched_setaffinity(0, std::mem::size_of_val(&p.home), p.home.as_ptr()) };
        }
    });
    #[cfg(not(any(windows, target_os = "linux")))]
    let _ = (o, &p.cpus, &p.home);
    set_width(was);
    p.pinned.store(pin, Ordering::Relaxed);
    true
}

/// Gives the calling thread what the pool gave the thread that made it (its thread 0, which takes a share of every
/// job): the same CPU when the pool is pinned, and on macOS the same class. A server's slot threads (TORC_SLOTS) call
/// the pool in the main thread's place, so their share of each job runs where the main thread's always did.
pub fn adopt_caller() {
    let p = get();
    if p.own.is_none() {
        return;
    }
    #[cfg(target_os = "macos")]
    user_initiated();
    // (macOS has no pinning)
    #[cfg(not(target_os = "macos"))]
    if !pinned() {
        return;
    }
    #[cfg(windows)]
    if let Some(m) = mask(p.cpus[0]) {
        // SAFETY: the calling thread's own mask, inside the process's set (the pool pinned to the same CPU)
        unsafe { SetThreadAffinityMask(GetCurrentThread(), m) };
    }
    #[cfg(target_os = "linux")]
    pin_linux(p.cpus[0]);
}

/// Whether the pool's threads are pinned now.
pub fn pinned() -> bool {
    get().pinned.load(Ordering::Relaxed)
}

/// Applies the pinning torc-tune measured best for this machine and model ("pin"), unless TORC_PIN chose. Called once
/// the model is loaded: the tune file is the model's, and the pool is made before the model. Linux keeps its default
/// (not pinned) whatever the file says: a thread started from a pinned one inherits its CPU there, so the threads the
/// engine starts later (the expert cache's readers, the GPU's) would all sit on the caller's core.
pub fn apply_tuned_pin() {
    if cfg!(target_os = "linux") || crate::switches::given("TORC_PIN") {
        return;
    }
    if let Some(v) = crate::tune::get("pin") {
        let want = v == 1;
        if want != pinned() && set_pin(want) {
            eprintln!("threads: {} (auto-tuned)", if want { "pinned" } else { "not pinned" });
        }
    }
}

/// The pool, made with the automatic thread count (init(0)) if nothing made it first.
pub fn get() -> &'static Pool {
    POOL.get().unwrap_or_else(|| init(0))
}

/// Runs f(i) for every i in 0..n, spread over the pool.
pub fn par_for(n: usize, f: &(dyn Fn(usize) + Sync)) {
    let p = get();
    if n == 0 {
        return;
    }
    if p.rayon {
        use rayon::prelude::*;
        (0..n).into_par_iter().for_each(f);
        return;
    }
    if n == 1 {
        f(0);
        return;
    }
    if let Some(o) = &p.own {
        o.run(&|t, nt| {
            let mut i = t;
            while i < n {
                f(i);
                i += nt;
            }
        });
        return;
    }
    unreachable!("no pool");
}

/// par_for with each thread taking one contiguous run of the items (thread t takes n * t / T .. n * (t + 1) / T)
/// instead of every T-th item, so consecutive row chunks of a matrix stream through one core, which its prefetcher can
/// follow. On by default on ARM64 only; TORC_BLOCKED=0/1 overrides. The items are the same calls either way.
pub fn par_for_runs(n: usize, f: &(dyn Fn(usize) + Sync)) {
    static ON: std::sync::LazyLock<bool> = std::sync::LazyLock::new(|| match crate::switches::get("TORC_BLOCKED") {
        Some(v) => v != "0",
        None => cfg!(target_arch = "aarch64"),
    });
    let nt = get().threads;
    if !*ON || n <= nt {
        return par_for(n, f);
    }
    par_for(nt, &|t| {
        for i in n * t / nt..n * (t + 1) / nt {
            f(i);
        }
    });
}

/// f(i) for a block's rows i in 0..n, a few microseconds each: over the pool on the CPUs of kernels::x86_512, and one
/// after the other on the others. The items are the same calls, so the bits are the same.
pub fn par_rows(n: usize, f: &(dyn Fn(usize) + Sync)) {
    #[cfg(all(target_arch = "x86_64", target_feature = "avx2", target_feature = "fma", target_feature = "f16c"))]
    if n > 1 && kernels::x86_512::on() {
        return par_for(n, f);
    }
    (0..n).for_each(f)
}

/// par_for with guided self-scheduling: there is a shared cursor, and each thread claims the next contiguous run of
/// max(1, remaining / (2 T)) items. Runs start long (prefetcher-friendly, as in par_for_runs) and shrink at the tail,
/// so no thread is left with a long last run while the others wait. The items are the same calls in any order or on any
/// thread, so the bits are the same. On by default on both targets; TORC_GUIDED=0 uses par_for_runs instead.
pub fn par_for_guided(n: usize, f: &(dyn Fn(usize) + Sync)) {
    use std::sync::atomic::{AtomicUsize, Ordering};
    static ON: std::sync::LazyLock<bool> = std::sync::LazyLock::new(|| !crate::switches::is("TORC_GUIDED", "0"));
    let nt = get().threads;
    if !*ON {
        return par_for_runs(n, f);
    }
    if n <= nt {
        return par_for(n, f);
    }
    let next = AtomicUsize::new(0);
    par_for(nt, &|_| loop {
        let cur = next.load(Ordering::Relaxed);
        if cur >= n {
            break;
        }
        let k = ((n - cur) / (2 * nt)).max(1);
        if next.compare_exchange_weak(cur, cur + k, Ordering::Relaxed, Ordering::Relaxed).is_ok() {
            for i in cur..cur + k {
                f(i);
            }
        }
    });
}

/// Whether a written token's row chunks are claimed as threads get free rather than split evenly beforehand: on ARM. A
/// token's sweep lasts a tenth of a millisecond, so one core taken away for a moment (or one that gets less of the
/// memory's bandwidth) holds up all the others by its fixed share. TORC_TOKEN_SHARE=1 keeps the even split.
fn token_claims() -> bool {
    static ON: std::sync::LazyLock<bool> =
        std::sync::LazyLock::new(|| cfg!(target_arch = "aarch64") && !crate::switches::is("TORC_TOKEN_SHARE", "1"));
    *ON
}

/// par_for over the row chunks of one token's products: par_for_guided where claiming is on (token_claims).
pub fn par_for_token(n: usize, f: &(dyn Fn(usize) + Sync)) {
    if token_claims() { par_for_guided(n, f) } else { par_for(n, f) }
}

/// par_for_token for items that wait for earlier ones (waits_ok), claimed one at a time.
pub fn par_for_token_flow(n: usize, f: &(dyn Fn(usize) + Sync)) {
    if token_claims() { par_for_dynamic(n, f) } else { par_for(n, f) }
}

/// par_for with dynamic scheduling: there is a shared cursor, and each thread claims the next item until none are left.
/// This is for machines whose cores run at different speeds (P- and E-cores): a fast core takes more items instead of
/// waiting for a slow one's fixed share. The items are the same calls in any order or on any thread, so the bits are
/// the same.
pub fn par_for_dynamic(n: usize, f: &(dyn Fn(usize) + Sync)) {
    use std::sync::atomic::{AtomicUsize, Ordering};
    let nt = get().threads;
    if n <= 1 || nt <= 1 {
        return par_for(n, f);
    }
    let next = AtomicUsize::new(0);
    par_for(nt, &|_| loop {
        let i = next.fetch_add(1, Ordering::Relaxed);
        if i >= n {
            break;
        }
        f(i);
    });
}

/// Whether this thread is inside one of the pool's jobs (where a par_for of its own would abort).
pub fn in_job() -> bool {
    IN_JOB.with(|c| c.get())
}

/// Whether an item of a par_for may wait (spin) for items with lower indices. On ToRc's own pool, every thread of a run
/// takes its items in increasing order and all of them run at once, so an item being waited on is held by a thread
/// still working through lower items, never by one that is waiting. Not under rayon, whose work stealing can queue the
/// item behind the waiter. TORC_FLOW=0 says never (a fork-join per stage instead).
pub fn waits_ok() -> bool {
    static ON: std::sync::LazyLock<bool> = std::sync::LazyLock::new(|| !crate::switches::is("TORC_FLOW", "0"));
    *ON && !get().rayon
}

/// The most tokens of a pass that counts as a few (a written token with its drafts).
pub const FEW: usize = 16;

/// Whether a pass of n tokens takes the steps made for a few: joined sweeps whose items are claimed as threads get free
/// and wait for earlier ones, as a written token's are, instead of a fork-join a step. The same bits either way. On
/// ARM, where it was measured. TORC_PASS_SWEEP=0 keeps the steps.
pub fn few(n: usize) -> bool {
    static ON: std::sync::LazyLock<bool> =
        std::sync::LazyLock::new(|| cfg!(target_arch = "aarch64") && !crate::switches::is("TORC_PASS_SWEEP", "0"));
    *ON && n <= FEW && waits_ok()
}

/// Spins until c reaches n (Acquire, so the writes of the items that counted are visible).
pub fn wait_for(c: &std::sync::atomic::AtomicUsize, n: usize) {
    while c.load(std::sync::atomic::Ordering::Acquire) < n {
        std::hint::spin_loop();
    }
}

/// Stages in one sweep of the pool: stage s + 1's items start once all of stage s's are done (a counter is spun on
/// instead of a fork-join, with no step on one thread in between). Every item is the same call as with a par_for per
/// stage, which is what runs where waiting is not safe ([`waits_ok`]).
pub fn par_stages(stages: &[(usize, &(dyn Fn(usize) + Sync))]) {
    use std::sync::atomic::{AtomicUsize, Ordering};
    if !waits_ok() || stages.len() == 1 {
        for &(n, f) in stages {
            par_for(n, f);
        }
        return;
    }
    let done: Vec<AtomicUsize> = stages.iter().map(|_| AtomicUsize::new(0)).collect();
    let total = stages.iter().map(|s| s.0).sum();
    par_for(total, &|mut i| {
        let mut s = 0;
        while i >= stages[s].0 {
            i -= stages[s].0;
            s += 1;
        }
        for p in 0..s {
            wait_for(&done[p], stages[p].0);
        }
        (stages[s].1)(i);
        done[s].fetch_add(1, Ordering::Release);
    });
}

/// wait_for that reads `ahead` while it waits: the weights the waiting thread's next item will go through. Those reads
/// happen anyway; made here they fill time in which memory would otherwise be idle, and land in the core's own second
/// level cache. ARM only; TORC_AHEAD=0 only waits.
pub fn wait_reading(c: &std::sync::atomic::AtomicUsize, n: usize, ahead: &[u8]) {
    use std::sync::atomic::Ordering::Acquire;
    static ON: std::sync::LazyLock<bool> =
        std::sync::LazyLock::new(|| cfg!(target_arch = "aarch64") && !crate::switches::is("TORC_AHEAD", "0"));
    // a line of each of 8 groups between two looks at the counter; no further than a core's share of its cache
    const LINE: usize = 64;
    const MOST: usize = 512 << 10;
    if *ON {
        for part in ahead[..ahead.len().min(MOST)].chunks(8 * LINE) {
            if c.load(Acquire) >= n {
                return;
            }
            for l in part.iter().step_by(LINE) {
                // SAFETY: a read of a live reference
                std::hint::black_box(unsafe { std::ptr::read_volatile(l) });
            }
        }
    }
    wait_for(c, n);
}

/// A stage of [`par_stages_dynamic`]: n items of f, and the weights an item reads (`reads`), where the thread that has
/// claimed it may read them ahead while it waits for the stage before.
pub struct Stage<'a> {
    pub n: usize,
    pub f: &'a (dyn Fn(usize) + Sync),
    pub reads: Option<&'a (dyn Fn(usize) -> &'a [u8] + Sync)>,
}

impl<'a> Stage<'a> {
    pub fn new(n: usize, f: &'a (dyn Fn(usize) + Sync)) -> Stage<'a> {
        Stage { n, f, reads: None }
    }
    pub fn reading(n: usize, f: &'a (dyn Fn(usize) + Sync), r: &'a (dyn Fn(usize) -> &'a [u8] + Sync)) -> Stage<'a> {
        Stage { n, f, reads: Some(r) }
    }
}

/// [`par_stages`] with the items claimed one at a time from a shared cursor instead of split statically: a thread that
/// loses its core for a moment takes fewer items, and the others do not wait for its fixed share. Waiting is as safe
/// as there: items are claimed in increasing order, so one being waited on is held by a thread that is working on it.
/// Items should be a few microseconds of work or more. The same calls whichever thread makes them. On ARM; elsewhere
/// it is par_stages.
pub fn par_stages_dynamic(stages: &[Stage]) {
    use std::sync::atomic::{AtomicUsize, Ordering};
    if !cfg!(target_arch = "aarch64") || !waits_ok() {
        let plain: Vec<_> = stages.iter().map(|s| (s.n, s.f)).collect();
        return par_stages(&plain);
    }
    // each counter on its own line: the cursor and the running stage's count are written by every thread
    let next = Padded(AtomicUsize::new(0));
    let done: Vec<Padded<AtomicUsize>> = stages.iter().map(|_| Padded(AtomicUsize::new(0))).collect();
    let total: usize = stages.iter().map(|s| s.n).sum();
    par_for(get().threads, &|_| {
        // stages before `ready` are known to be done
        let mut ready = 0;
        loop {
            let mut i = next.0.fetch_add(1, Ordering::Relaxed);
            if i >= total {
                break;
            }
            let mut s = 0;
            while i >= stages[s].n {
                i -= stages[s].n;
                s += 1;
            }
            let st = &stages[s];
            while ready < s {
                match st.reads {
                    Some(r) if done[ready].0.load(Ordering::Acquire) < stages[ready].n => {
                        wait_reading(&done[ready].0, stages[ready].n, r(i))
                    }
                    _ => wait_for(&done[ready].0, stages[ready].n),
                }
                ready += 1;
            }
            (st.f)(i);
            done[s].0.fetch_add(1, Ordering::Release);
        }
    });
}

/// ToRc's own pool (SPEC.md section 6): n - 1 pinned workers that spin on a generation counter between runs and then
/// park, with the caller as thread 0.
struct OwnPool {
    sh: &'static Shared,
    workers: Vec<std::thread::Thread>,
    n: usize,
}

#[repr(align(128))]
struct Padded<T>(T);

struct Shared {
    /// changed once per run: the run's number in the high bits and, in the low 16, how many threads take part
    /// (run_word). A worker that sees it change picks up the new job if its number is inside that width, and
    /// otherwise takes no part: it neither reads the job nor publishes the run
    epoch: Padded<AtomicU64>,
    /// per worker, the newest run word whose job it has completed. Each sits on its own 128-byte line, so workers
    /// publishing completion never contend for the same cache line
    finished: Vec<Padded<AtomicU64>>,
    job: AtomicPtr<JobRef<'static>>,
    /// per worker, true while it is (about to be) parked, so the caller knows to unpark it
    parked: Vec<Padded<AtomicBool>>,
    spin: Duration,
    /// set while a run is in progress: the pool takes one caller at a time, and a second thread entering it would
    /// overwrite the job the workers are reading
    busy: AtomicBool,
}

struct JobRef<'a> {
    f: &'a (dyn Fn(usize, usize) + Sync),
}

thread_local! {
    static IN_JOB: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// A run's word: its number and its width (the threads taking part, 1 to WIDTH_MAX).
const WIDTH_MAX: usize = 0xffff;
fn run_word(number: u64, width: usize) -> u64 {
    number << 16 | width as u64
}

impl OwnPool {
    fn new(cpus: Option<&[i32]>, n: usize) -> OwnPool {
        assert!((1..=WIDTH_MAX).contains(&n), "torc pool: {n} threads");
        // a worker spins for TORC_SPIN_US (default 200) before it parks
        let spin = crate::switches::num("TORC_SPIN_US").unwrap_or(200u64);
        let sh: &'static Shared = Box::leak(Box::new(Shared {
            epoch: Padded(AtomicU64::new(0)),
            finished: (0..n).map(|_| Padded(AtomicU64::new(0))).collect(),
            job: AtomicPtr::new(std::ptr::null_mut()),
            parked: (0..n).map(|_| Padded(AtomicBool::new(false))).collect(),
            spin: Duration::from_micros(spin),
            busy: AtomicBool::new(false),
        }));
        // the thread that makes the pool is its thread 0 and works with the others
        #[cfg(target_os = "macos")]
        user_initiated();
        let workers = (1..n)
            .map(|t| {
                let cpu = cpus.map(|c| c[t]);
                std::thread::Builder::new()
                    .name(format!("torc-{t}"))
                    .spawn(move || worker(sh, t, n, cpu))
                    .expect("pool worker")
                    .thread()
                    .clone()
            })
            .collect();
        OwnPool { sh, workers, n }
    }

    /// Runs f(t, n) on every thread t of the pool (this one is 0) and returns when all of them have returned.
    fn run(&self, f: &(dyn Fn(usize, usize) + Sync)) {
        if IN_JOB.with(|c| c.get()) {
            eprintln!("torc pool: a run started from inside a run (the pool is one level)");
            std::process::abort();
        }
        // tests: a run of the process's pool from a test that does not hold one_caller fails that test by name, every
        // time, instead of aborting the whole harness only when another test's run happens to overlap it (a pool a
        // test makes for itself has no other caller)
        #[cfg(test)]
        assert!(
            !POOL.get().and_then(|p| p.own.as_ref()).is_some_and(|o| std::ptr::eq(o, self))
                || HOLDS_ONE.with(|c| c.get()),
            "the pool was used by a test that does not hold pool::one_caller()"
        );
        let sh = self.sh;
        if sh.busy.compare_exchange(false, true, Ordering::Acquire, Ordering::Relaxed).is_err() {
            eprintln!(
                "torc pool: a run started while another thread's run was in progress (the pool takes one caller)"
            );
            std::process::abort();
        }
        // a width below the pool's (set_width): only threads 0..w take part, and the job sees w threads
        let w = match WIDTH.load(Ordering::Relaxed) {
            0 => self.n,
            w => w.min(self.n),
        };
        let narrow = move |t: usize, _n: usize| {
            if t < w {
                f(t, w)
            }
        };
        let f: &(dyn Fn(usize, usize) + Sync) = if w < self.n { &narrow } else { f };
        let job = JobRef { f };
        // SAFETY: `job` lives on this stack frame until the function returns. A worker dereferences it only after it
        // observes this run's word with its own number inside the width, and before it publishes that word in
        // `finished`; the loop at the end waits for every worker inside the width to publish it. A worker past the
        // width never reads the job
        let p = &job as *const JobRef as *mut JobRef<'static>;
        sh.job.store(p, Ordering::Relaxed);
        // one caller at a time (busy), so nothing else writes the word between this load and the store
        let g = run_word((sh.epoch.0.load(Ordering::Relaxed) >> 16) + 1, w);
        sh.epoch.0.store(g, Ordering::SeqCst);
        // workers 1..w take part: the ones past the width stay parked
        for (t, th) in self.workers.iter().enumerate().take(w - 1) {
            if sh.parked[t + 1].0.load(Ordering::SeqCst) {
                th.unpark();
            }
        }
        IN_JOB.with(|c| c.set(true));
        if std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| f(0, self.n))).is_err() {
            eprintln!("torc pool: a job panicked on thread 0");
            std::process::abort();
        }
        IN_JOB.with(|c| c.set(false));
        for d in &sh.finished[1..w] {
            while d.0.load(Ordering::Acquire) != g {
                std::hint::spin_loop();
            }
        }
        sh.busy.store(false, Ordering::Release);
    }
}

/// CPU c's bit in an affinity mask, which holds processor group 0's first 64 CPUs. None past those: a thread given an
/// explicit count above 64 is left to the OS rather than pinned to the wrong CPU.
#[cfg(windows)]
fn mask(c: i32) -> Option<usize> {
    (0..usize::BITS as i32).contains(&c).then(|| 1usize << c)
}

/// Pins the calling thread to CPU c (Linux; sched_setaffinity, from the C library, on the thread itself). CPUs past
/// the set's 1024 are left to the OS.
#[cfg(target_os = "linux")]
pub(crate) fn pin_linux(c: i32) {
    unsafe extern "C" {
        fn sched_setaffinity(pid: i32, size: usize, mask: *const u64) -> i32;
    }
    let mut set = [0u64; 16];
    if !(0..(set.len() * 64) as i32).contains(&c) {
        return;
    }
    set[c as usize / 64] |= 1u64 << (c % 64);
    // SAFETY: pid 0 is this thread, and the mask is a whole cpu_set_t (1024 bits) that outlives the call
    unsafe { sched_setaffinity(0, std::mem::size_of_val(&set), set.as_ptr()) };
}

/// macOS: this thread's quality of service set to user-initiated, the class macOS gives work someone is waiting
/// for, so the engine's threads are not scheduled as background work. TORC_QOS=0 leaves the class macOS gives.
#[cfg(target_os = "macos")]
pub fn user_initiated() {
    if crate::switches::get("TORC_QOS").as_deref() == Some("0") {
        return;
    }
    unsafe extern "C" {
        fn pthread_set_qos_class_self_np(qos: u32, relative_priority: i32) -> i32;
    }
    // QOS_CLASS_USER_INITIATED, from <sys/qos.h>
    const USER_INITIATED: u32 = 0x19;
    // SAFETY: it changes only the calling thread's own class, and takes no pointers
    unsafe { pthread_set_qos_class_self_np(USER_INITIATED, 0) };
}

fn worker(sh: &'static Shared, t: usize, n: usize, cpu: Option<i32>) {
    #[cfg(windows)]
    if let Some(m) = cpu.and_then(mask) {
        // SAFETY: a Win32 call on this thread's pseudo-handle
        unsafe { SetThreadAffinityMask(GetCurrentThread(), m) };
    }
    #[cfg(target_os = "linux")]
    if let Some(c) = cpu {
        pin_linux(c);
    }
    #[cfg(not(any(windows, target_os = "linux")))]
    let _ = cpu;
    #[cfg(target_os = "macos")]
    user_initiated();
    IN_JOB.with(|c| c.set(true));
    let mut last = 0u64;
    // whether the newest run left this thread out (a width below its number). It then parks at once instead of
    // spinning for the next run: a thread spinning on a core's second CPU takes from the one working on its first
    let mut out = false;
    loop {
        let mut since = Instant::now();
        let mut i = 0u32;
        let g = loop {
            let g = sh.epoch.0.load(Ordering::Acquire);
            if g != last {
                if t < (g & WIDTH_MAX as u64) as usize {
                    out = false;
                    break g;
                }
                // not this thread's run: it must not read the job, which the caller keeps only for the threads inside
                // the width
                last = g;
                out = true;
            }
            std::hint::spin_loop();
            i = i.wrapping_add(1);
            if out || (i.is_multiple_of(1024) && since.elapsed() >= sh.spin) {
                sh.parked[t].0.store(true, Ordering::SeqCst);
                if sh.epoch.0.load(Ordering::SeqCst) == last {
                    std::thread::park();
                }
                sh.parked[t].0.store(false, Ordering::SeqCst);
                since = Instant::now();
            }
        };
        last = g;
        // SAFETY: OwnPool::run keeps run g's job alive until this worker, which is inside g's width, stores g in
        // `finished`
        let job = unsafe { &*sh.job.load(Ordering::Acquire) };
        if std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| (job.f)(t, n))).is_err() {
            eprintln!("torc pool: a job panicked on thread {t}");
            std::process::abort();
        }
        sh.finished[t].0.store(g, Ordering::Release);
    }
}

/// For tests: the pool takes one caller at a time (run aborts otherwise), and the test harness runs tests on parallel
/// threads, so a test that uses the pool takes this first.
#[cfg(test)]
pub(crate) fn one_caller() -> OneCaller {
    static LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());
    let g = LOCK.lock().unwrap_or_else(|e| e.into_inner());
    HOLDS_ONE.with(|c| c.set(true));
    OneCaller(g)
}

/// one_caller's lock, which also marks this thread as holding it until it is dropped (OwnPool::run checks the mark).
#[cfg(test)]
pub(crate) struct OneCaller(#[allow(dead_code)] std::sync::MutexGuard<'static, ()>);

#[cfg(test)]
impl Drop for OneCaller {
    fn drop(&mut self) {
        HOLDS_ONE.with(|c| c.set(false));
    }
}

#[cfg(test)]
thread_local! {
    /// Whether this thread holds one_caller.
    static HOLDS_ONE: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// A pointer the pool's tasks write through, each task to its own disjoint range.
#[derive(Clone, Copy)]
pub struct SyncPtr<T>(pub *mut T);
unsafe impl<T: Send> Send for SyncPtr<T> {}
unsafe impl<T: Send> Sync for SyncPtr<T> {}

impl<T> SyncPtr<T> {
    pub fn new(s: &mut [T]) -> SyncPtr<T> {
        SyncPtr(s.as_mut_ptr())
    }
    /// The element pointer at off (a method, so that a closure captures the Sync wrapper rather than the raw field).
    ///
    /// # Safety
    /// off must be inside the slice this was made from.
    pub unsafe fn at(&self, off: usize) -> *mut T {
        // SAFETY: within this function's contract (its # Safety section above)
        unsafe { self.0.add(off) }
    }
    /// # Safety
    /// No other task may touch [off, off + len) while the returned slice lives.
    #[allow(clippy::mut_from_ref)]
    pub unsafe fn slice(&self, off: usize, len: usize) -> &mut [T] {
        // SAFETY: within this function's contract (its # Safety section above)
        unsafe { std::slice::from_raw_parts_mut(self.0.add(off), len) }
    }
}

/// SyncPtr for both arrays of a quantised vector (kernels::Q8m), offsets counted in blocks.
pub struct Q8Ptr {
    pub k: SyncPtr<kernels::BlockQ8K>,
    pub g: SyncPtr<kernels::Groups32>,
}

impl Q8Ptr {
    pub fn new(x: kernels::Q8m) -> Q8Ptr {
        Q8Ptr { k: SyncPtr::new(x.k), g: SyncPtr::new(x.g) }
    }
    /// # Safety
    /// As SyncPtr::slice, for blocks [off, off + len) of both arrays.
    pub unsafe fn slice(&self, off: usize, len: usize) -> kernels::Q8m<'_> {
        // SAFETY: within this function's contract (its # Safety section above)
        unsafe { kernels::Q8m { k: self.k.slice(off, len), g: self.g.slice(off, len) } }
    }
    /// Blocks [off, off + len) of both arrays, read-only.
    ///
    /// # Safety
    /// No task may write those blocks while the returned view lives.
    pub unsafe fn part(&self, off: usize, len: usize) -> kernels::Q8s<'_> {
        // SAFETY: within this function's contract (its # Safety section above)
        unsafe {
            kernels::Q8s {
                k: std::slice::from_raw_parts(self.k.at(off), len),
                g: std::slice::from_raw_parts(self.g.at(off), len),
            }
        }
    }
    /// A pointer to nothing, for a path that never uses it.
    pub fn null() -> Q8Ptr {
        Q8Ptr { k: SyncPtr(std::ptr::null_mut()), g: SyncPtr(std::ptr::null_mut()) }
    }
}

/// TORC_TIMER_1MS=1: sets the Windows system timer to 1 ms (timeBeginPeriod) for this process, so a
/// short sleep or timed wait is not rounded up to the default tick of about 15.6 ms.
pub fn timer_1ms_if_asked() {
    #[cfg(windows)]
    if crate::switches::on("TORC_TIMER_1MS") {
        #[link(name = "winmm")]
        unsafe extern "system" {
            fn timeBeginPeriod(period: u32) -> u32;
        }
        // SAFETY: a plain Win32 call; the period ends with the process
        let r = unsafe { timeBeginPeriod(1) };
        eprintln!("timer: 1 ms ({})", if r == 0 { "set" } else { "refused" });
    }
}

#[cfg(all(test, target_os = "linux"))]
mod tests {
    /// The CPUs this thread may run on, as the kernel reports them.
    fn allowed() -> String {
        let s = std::fs::read_to_string("/proc/thread-self/status").unwrap();
        s.lines().find_map(|l| l.strip_prefix("Cpus_allowed_list:")).unwrap().trim().to_string()
    }

    #[test]
    fn pinning_holds_a_thread_to_its_cpu() {
        // on a thread of its own, so the test harness's thread is left as it was
        let (before, after) = std::thread::spawn(|| {
            let before = allowed();
            super::pin_linux(0);
            (before, allowed())
        })
        .join()
        .unwrap();
        assert_eq!(after, "0", "was {before}");
        // a CPU past the set is left to the OS: nothing changes
        let same = std::thread::spawn(|| {
            let before = allowed();
            super::pin_linux(5000);
            before == allowed()
        })
        .join()
        .unwrap();
        assert!(same);
    }

    #[test]
    fn a_pinned_pool_puts_each_worker_on_its_cpu() {
        if std::thread::available_parallelism().map_or(1, |p| p.get()) < 3 {
            return;
        }
        let _g = super::one_caller();
        // CPUs 2 and 1 for threads 0 and 1: the worker (thread 1) must land on CPU 1; the caller is pinned by init,
        // not by the pool, so it is not checked here
        let seen = std::sync::Mutex::new(Vec::new());
        std::thread::scope(|s| {
            s.spawn(|| {
                let p = super::OwnPool::new(Some(&[2, 1]), 2);
                p.run(&|t, _| seen.lock().unwrap().push((t, allowed())));
            });
        });
        let v = seen.into_inner().unwrap();
        assert!(v.contains(&(1, "1".to_string())), "{v:?}");
    }

    #[test]
    fn set_pin_pins_and_frees_the_running_pool() {
        if std::thread::available_parallelism().map_or(1, |p| p.get()) < 2 {
            return;
        }
        let _g = super::one_caller();
        // on a thread of its own: the caller is the pool's thread 0, and set_pin changes its CPUs too
        let (start, pinned, freed, cpus) = std::thread::scope(|s| {
            s.spawn(|| {
                // this thread runs the pool for the test, which holds one_caller
                super::HOLDS_ONE.with(|c| c.set(true));
                let p = super::init(2);
                let o = p.own.as_ref().unwrap();
                let each = || {
                    let seen = std::sync::Mutex::new(vec![String::new(); p.threads]);
                    o.run(&|t, _| seen.lock().unwrap()[t] = allowed());
                    seen.into_inner().unwrap()
                };
                super::set_pin(false);
                let start = each();
                assert!(super::set_pin(true) && super::pinned());
                let pinned = each();
                assert!(super::set_pin(false) && !super::pinned());
                (start, pinned, each(), p.cpus.clone())
            })
            .join()
            .unwrap()
        });
        assert!(pinned.len() >= 2);
        for (t, c) in pinned.iter().enumerate() {
            assert_eq!(*c, cpus[t].to_string());
        }
        // freed, a worker has the CPUs the process started with again
        assert_eq!(freed[1], start[1]);
        assert_ne!(freed[1], cpus[1].to_string());
    }
}

#[cfg(test)]
mod width_tests {
    use std::sync::atomic::{AtomicUsize, Ordering};

    #[test]
    fn parses_linux_cpu_lists_and_selects_fast_cores_by_frequency() {
        assert_eq!(super::parse_cpu_list("0-3,6,8-9\n"), [0, 1, 2, 3, 6, 8, 9]);
        assert_eq!(super::parse_cpu_list("2,0-1,1"), [0, 1, 2]);
        assert!(super::parse_cpu_list("").is_empty());

        // Hybrid 4 fast + 4 slow cores (e.g. Zen 5 + Zen 5c): keeps only the fast class.
        let hybrid = vec![
            (vec![0, 1], 5100000),
            (vec![2, 3], 5100000),
            (vec![4, 5], 5100000),
            (vec![6, 7], 5100000),
            (vec![8, 9], 3300000),
            (vec![10, 11], 3300000),
            (vec![12, 13], 3300000),
            (vec![14, 15], 3300000),
        ];
        assert_eq!(super::select_fast_cores_by_freq(hybrid), vec![vec![0, 1], vec![2, 3], vec![4, 5], vec![6, 7]]);

        // Uniform 10-core ARM part (e.g. 4+3+3 clusters all at 3.42 GHz): keeps all 10 cores.
        let uniform: Vec<_> = (0..10).map(|c| (vec![c], 3417600)).collect();
        assert_eq!(super::select_fast_cores_by_freq(uniform).len(), 10);
    }

    #[test]
    fn linux_cores_keep_to_the_cpus_and_the_count_the_process_may_use() {
        let online: Vec<i32> = (0..8).collect();
        // taskset -c 0-3, and CPUs that are allowed but not online
        assert_eq!(super::only_allowed(online.clone(), &[0, 1, 2, 3]), [0, 1, 2, 3]);
        assert_eq!(super::only_allowed(online.clone(), &[2, 5, 64]), [2, 5]);
        // allowed CPUs not known, or none of them online: no restriction
        assert_eq!(super::only_allowed(online.clone(), &[]), online);
        assert_eq!(super::only_allowed(online.clone(), &[64, 65]), online);

        // 4 fast cores (0 to 3) and 4 slow ones: a process held to the slow ones gets those, not an empty list
        let of = |allowed: &[i32]| {
            let left = super::only_allowed(online.clone(), allowed);
            super::select_fast_cores_by_freq(
                left.into_iter().map(|c| (vec![c], if c < 4 { 5100000 } else { 3300000 })).collect(),
            )
        };
        assert_eq!(of(&[]), [[0], [1], [2], [3]]);
        assert_eq!(of(&[4, 5, 6, 7]), [[4], [5], [6], [7]]);

        // a quota below the core count drops cores from the end; one at or above it drops none
        let single: Vec<Vec<i32>> = (0..8).map(|c| vec![c]).collect();
        assert_eq!(super::cap_cores(single.clone(), 3), [[0], [1], [2]]);
        assert_eq!(super::cap_cores(single.clone(), 8), single);
        assert_eq!(super::cap_cores(single.clone(), usize::MAX), single);

        // SMT pairs go whole, so an odd quota leaves one CPU unused; only a first core that is over it alone is split
        let pairs = vec![vec![0, 8], vec![1, 9], vec![2, 10]];
        assert_eq!(super::cap_cores(pairs.clone(), 4), [[0, 8], [1, 9]]);
        assert_eq!(super::cap_cores(pairs.clone(), 5), [[0, 8], [1, 9]]);
        assert_eq!(super::cap_cores(pairs, 1), [[0]]);
        assert!(super::cap_cores(Vec::new(), 4).is_empty());
    }

    #[test]
    fn every_thread_count_gets_its_own_cpus_on_this_machine() {
        let Some(all) = super::fast_cpus() else { return };
        for n in 1..=all.len() {
            let mut c = super::spread_cpus(n).unwrap();
            println!("{n} threads: CPUs {c:?}");
            c.sort_unstable();
            c.dedup();
            assert!(c.len() == n && c.iter().all(|c| all.contains(c)));
        }
    }

    #[test]
    fn fewer_threads_than_cores_are_shared_out_over_the_clusters() {
        // Snapdragon X2 Elite: the fast cores 6 to 17 in two clusters, the slow ones 0 to 5 in a third
        let (fast, masks): (Vec<i32>, _) = ((6..18).collect(), [0x3f, 0x3f << 6, 0x3f << 12]);
        let of = |n| super::over_clusters(&fast, &masks, n);
        assert_eq!(of(8), [6, 7, 8, 9, 12, 13, 14, 15]);
        assert_eq!(of(7), [6, 7, 8, 9, 12, 13, 14]);
        assert_eq!(of(1), [6]);
        assert_eq!(of(12), fast);
        // clusters unknown, or not all of the cores in one
        assert_eq!(super::over_clusters(&fast, &[], 8), [6, 7, 8, 9, 10, 11, 12, 13]);
        assert_eq!(super::over_clusters(&fast, &masks[..2], 3), [6, 7, 8]);
    }

    #[test]
    fn the_top_class_is_taken_alone_only_where_it_is_faster() {
        // Snapdragon X2 Elite: 12 prime cores and 6 slower ones
        assert!(super::top_is_faster(&[4032; 12], &[3417; 6]));
        // Snapdragon X: two classes of the same core
        assert!(!super::top_is_faster(&[2956; 4], &[2956; 4]));
        // an X Elite part whose two best cores alone go higher, whichever class they are in
        assert!(!super::top_is_faster(&[3417, 3417, 4012, 4012, 3417, 3417, 3417, 3417], &[3417; 4]));
        assert!(!super::top_is_faster(&[4012; 2], &[3417; 10]));
        // clocks unknown, one class, no cores
        assert!(!super::top_is_faster(&[0; 12], &[0; 6]));
        assert!(!super::top_is_faster(&[4032; 12], &[]));
        assert!(!super::top_is_faster(&[], &[]));
    }

    /// A run at every width in turn, many times over: exactly the threads inside the width take part, each sees that
    /// width, and a thread left out of narrow runs comes back for a wide one.
    #[test]
    fn a_narrow_run_takes_the_threads_inside_its_width_only() {
        if std::thread::available_parallelism().map_or(1, |p| p.get()) < 4 {
            return;
        }
        let _g = super::one_caller();
        std::thread::scope(|s| {
            s.spawn(|| {
                // this thread runs the pool for the test, which holds one_caller
                super::HOLDS_ONE.with(|c| c.set(true));
                let p = super::init(4);
                let o = p.own.as_ref().unwrap();
                let n = p.threads;
                for round in 0..2000 {
                    // widths n, 1, n - 1, 2, ..: wide and narrow runs follow each other both ways
                    let k = if round % 2 == 0 { n - (round / 2) % n } else { 1 + (round / 2) % n };
                    let ran: Vec<AtomicUsize> = (0..n).map(|_| AtomicUsize::new(0)).collect();
                    let was = super::set_width(k);
                    o.run(&|t, w| {
                        assert_eq!(w, k);
                        ran[t].fetch_add(1, Ordering::Relaxed);
                    });
                    super::set_width(was);
                    for (t, r) in ran.iter().enumerate() {
                        assert_eq!(r.load(Ordering::Relaxed), (t < k) as usize, "round {round}, width {k}, thread {t}");
                    }
                }
            });
        });
    }
}
