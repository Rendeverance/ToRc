//! other.rs - platform layer for macOS and Linux. Reads CPU topology, caches, memory, power and NPU presence from
//! sysctl (macOS) or sysfs / procfs (Linux); anything not exposed answers None or empty rather than guessing.

use super::{LogicalCpu, RawCache, RawCore, RawDrive, RawModule, RawPnp, RawPowerStatus};
use std::fs::{File, OpenOptions};
use std::path::Path;

pub fn reg_dword_hklm(_subkey: &str, _value: &str) -> Option<u32> {
    None
}

pub fn reg_string_hklm(_subkey: &str, _value: &str) -> Option<String> {
    None
}

/// A value macOS keeps under a sysctl name, as its raw bytes.
#[cfg(target_os = "macos")]
fn sysctl(name: &str) -> Option<Vec<u8>> {
    use std::ffi::{CString, c_char, c_void};
    unsafe extern "C" {
        fn sysctlbyname(
            name: *const c_char,
            oldp: *mut c_void,
            oldlenp: *mut usize,
            newp: *mut c_void,
            newlen: usize,
        ) -> i32;
    }
    let name = CString::new(name).ok()?;
    let mut len = 0usize;
    // SAFETY: a null buffer asks only for the value's length, written to len
    if unsafe { sysctlbyname(name.as_ptr(), std::ptr::null_mut(), &mut len, std::ptr::null_mut(), 0) } != 0 {
        return None;
    }
    let mut buf = vec![0u8; len];
    // SAFETY: buf holds len bytes, and sysctlbyname writes no more than len and says how many it wrote
    if unsafe { sysctlbyname(name.as_ptr(), buf.as_mut_ptr().cast(), &mut len, std::ptr::null_mut(), 0) } != 0 {
        return None;
    }
    buf.truncate(len);
    Some(buf)
}

#[cfg(target_os = "macos")]
fn sysctl_u64(name: &str) -> Option<u64> {
    let raw = sysctl(name)?;
    match raw.len() {
        8 => Some(u64::from_ne_bytes(raw.try_into().ok()?)),
        4 => Some(u32::from_ne_bytes(raw.try_into().ok()?) as u64),
        _ => None,
    }
}

/// Parses a Linux kernel CPU list (e.g. "0-3,6,8-9") into sorted, unique logical CPU ids.
#[cfg(any(target_os = "linux", test))]
fn parse_cpu_list(s: &str) -> Vec<u32> {
    let mut out = Vec::new();
    for part in s.trim().split(',') {
        let part = part.trim();
        if part.is_empty() {
            continue;
        }
        if let Some((a, b)) = part.split_once('-') {
            if let (Ok(lo), Ok(hi)) = (a.trim().parse::<u32>(), b.trim().parse::<u32>())
                && hi >= lo
            {
                out.extend(lo..=hi);
            }
        } else if let Ok(v) = part.parse::<u32>() {
            out.push(v);
        }
    }
    out.sort_unstable();
    out.dedup();
    out
}

/// Parses a Linux sysfs cache size string ("64K", "12M", "4096") into bytes.
#[cfg(any(target_os = "linux", test))]
fn parse_size_bytes(s: &str) -> Option<u64> {
    let s = s.trim();
    if let Some(v) = s.strip_suffix('K').or_else(|| s.strip_suffix('k')) {
        v.trim().parse::<u64>().ok().map(|n| n * 1024)
    } else if let Some(v) = s.strip_suffix('M').or_else(|| s.strip_suffix('m')) {
        v.trim().parse::<u64>().ok().map(|n| n * 1024 * 1024)
    } else {
        s.parse::<u64>().ok()
    }
}

/// Parses "MemTotal: ... kB" from /proc/meminfo into bytes.
#[cfg(any(target_os = "linux", test))]
fn parse_meminfo_total(s: &str) -> Option<u64> {
    let line = s.lines().find(|l| l.starts_with("MemTotal:"))?;
    let kib = line.split_whitespace().nth(1)?.parse::<u64>().ok()?;
    Some(kib * 1024)
}

#[cfg(target_os = "macos")]
pub fn cpu_brand() -> Option<String> {
    let raw = sysctl("machdep.cpu.brand_string")?;
    let brand = String::from_utf8_lossy(&raw).trim_end_matches('\0').trim().to_string();
    (!brand.is_empty()).then_some(brand)
}

#[cfg(target_os = "linux")]
pub fn cpu_brand() -> Option<String> {
    if let Ok(info) = std::fs::read_to_string("/proc/cpuinfo") {
        for key in ["model name", "Model"] {
            if let Some(val) = info.lines().find_map(|l| {
                let (k, v) = l.split_once(':')?;
                (k.trim() == key).then(|| v.trim().to_string())
            }) && !val.is_empty()
            {
                return Some(val);
            }
        }
    }
    for path in ["/proc/device-tree/model", "/sys/devices/virtual/dmi/id/product_name"] {
        if let Ok(raw) = std::fs::read_to_string(path) {
            let s = raw.trim_end_matches('\0').trim().to_string();
            if !s.is_empty() {
                return Some(s);
            }
        }
    }
    None
}

#[cfg(not(any(target_os = "macos", target_os = "linux")))]
pub fn cpu_brand() -> Option<String> {
    None
}

#[cfg(target_os = "linux")]
pub fn cpu_nominal_mhz() -> Option<u32> {
    let online = std::fs::read_to_string("/sys/devices/system/cpu/online").ok().map(|s| parse_cpu_list(&s))?;
    let max_khz = online
        .iter()
        .filter_map(|&c| {
            std::fs::read_to_string(format!("/sys/devices/system/cpu/cpu{c}/cpufreq/cpuinfo_max_freq"))
                .ok()
                .and_then(|s| s.trim().parse::<u64>().ok())
        })
        .max()?;
    (max_khz >= 1000).then_some((max_khz / 1000) as u32)
}

#[cfg(not(target_os = "linux"))]
pub fn cpu_nominal_mhz() -> Option<u32> {
    None
}

fn logical_of(id: u32) -> LogicalCpu {
    LogicalCpu { group: (id / 64) as u16, bit: id % 64 }
}

#[cfg(target_os = "macos")]
pub fn cpu_cores() -> Vec<RawCore> {
    let p = sysctl_u64("hw.perflevel0.physicalcpu").unwrap_or(0) as u32;
    let e = sysctl_u64("hw.perflevel1.physicalcpu").unwrap_or(0) as u32;
    if p > 0 && e > 0 {
        let mut out = Vec::with_capacity((p + e) as usize);
        for id in 0..p {
            out.push(RawCore { efficiency_class: 1, logical: vec![logical_of(id)] });
        }
        for id in p..p + e {
            out.push(RawCore { efficiency_class: 0, logical: vec![logical_of(id)] });
        }
        return out;
    }
    let n = sysctl_u64("hw.physicalcpu")
        .filter(|&v| v > 0)
        .map_or_else(|| std::thread::available_parallelism().map_or(1, |n| n.get()) as u32, |v| v as u32);
    (0..n).map(|id| RawCore { efficiency_class: 0, logical: vec![logical_of(id)] }).collect()
}

#[cfg(target_os = "linux")]
pub fn cpu_cores() -> Vec<RawCore> {
    let online = std::fs::read_to_string("/sys/devices/system/cpu/online")
        .ok()
        .map(|s| parse_cpu_list(&s))
        .filter(|v| !v.is_empty())
        .unwrap_or_else(|| {
            let n = std::thread::available_parallelism().map_or(1, |n| n.get()) as u32;
            (0..n).collect()
        });
    let mut seen = std::collections::BTreeSet::new();
    let mut groups: Vec<Vec<u32>> = Vec::new();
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
        groups.push(sibs);
    }
    let p_cpus = std::fs::read_to_string("/sys/devices/cpu_core/cpus").ok().map(|s| parse_cpu_list(&s));
    let freqs: Vec<u64> = groups
        .iter()
        .map(|g| {
            g.first()
                .and_then(|&id| {
                    std::fs::read_to_string(format!("/sys/devices/system/cpu/cpu{id}/cpufreq/cpuinfo_max_freq")).ok()
                })
                .and_then(|s| s.trim().parse::<u64>().ok())
                .unwrap_or(0)
        })
        .collect();
    let max_f = freqs.iter().copied().max().unwrap_or(0);
    let min_f = freqs.iter().copied().filter(|&f| f > 0).min().unwrap_or(0);
    let freq_hybrid = max_f > 0 && min_f > 0 && max_f * 100 > min_f * 105;

    groups
        .into_iter()
        .zip(freqs)
        .map(|(g, f)| {
            let efficiency_class = if let Some(ref p) = p_cpus {
                u8::from(g.first().is_some_and(|id| p.contains(id)))
            } else if freq_hybrid {
                u8::from(f * 100 >= max_f * 95)
            } else {
                0
            };
            RawCore { efficiency_class, logical: g.into_iter().map(logical_of).collect() }
        })
        .collect()
}

#[cfg(not(any(target_os = "macos", target_os = "linux")))]
pub fn cpu_cores() -> Vec<RawCore> {
    let n = std::thread::available_parallelism().map_or(1, |n| n.get()) as u32;
    (0..n).map(|id| RawCore { efficiency_class: 0, logical: vec![logical_of(id)] }).collect()
}

#[cfg(target_os = "macos")]
pub fn cpu_caches() -> Vec<RawCache> {
    let line = sysctl_u64("hw.cachelinesize").unwrap_or(64) as u32;
    let mut out = Vec::new();
    for (level, kind, keys) in [
        (1u8, "data", &["hw.perflevel0.l1dcachesize", "hw.l1dcachesize"][..]),
        (1u8, "instruction", &["hw.perflevel0.l1icachesize", "hw.l1icachesize"][..]),
        (2u8, "unified", &["hw.perflevel0.l2cachesize", "hw.l2cachesize"][..]),
        (3u8, "unified", &["hw.l3cachesize"][..]),
    ] {
        if let Some(sz) = keys.iter().find_map(|k| sysctl_u64(k)).filter(|&v| v > 0) {
            out.push(RawCache { level, kind, size_bytes: sz, line_bytes: line });
        }
    }
    out
}

#[cfg(target_os = "linux")]
pub fn cpu_caches() -> Vec<RawCache> {
    let Ok(entries) = std::fs::read_dir("/sys/devices/system/cpu/cpu0/cache") else {
        return Vec::new();
    };
    let mut out = Vec::new();
    for e in entries.flatten() {
        let p = e.path();
        let Some(level) = std::fs::read_to_string(p.join("level")).ok().and_then(|s| s.trim().parse::<u8>().ok())
        else {
            continue;
        };
        let Some(size_bytes) = std::fs::read_to_string(p.join("size")).ok().and_then(|s| parse_size_bytes(&s)) else {
            continue;
        };
        let kind = match std::fs::read_to_string(p.join("type")).ok().as_deref().map(str::trim) {
            Some("Data") => "data",
            Some("Instruction") => "instruction",
            Some("Unified") => "unified",
            _ => continue,
        };
        let line_bytes = std::fs::read_to_string(p.join("coherency_line_size"))
            .ok()
            .and_then(|s| s.trim().parse::<u32>().ok())
            .unwrap_or(64);
        out.push(RawCache { level, kind, size_bytes, line_bytes });
    }
    out
}

#[cfg(not(any(target_os = "macos", target_os = "linux")))]
pub fn cpu_caches() -> Vec<RawCache> {
    Vec::new()
}

#[cfg(target_os = "linux")]
pub fn pin_current_thread(cpu: LogicalCpu) -> bool {
    let id = cpu.flat_id() as usize;
    if id >= 1024 {
        return false;
    }
    let mut set = [0u64; 16];
    set[id / 64] = 1u64 << (id % 64);
    unsafe extern "C" {
        fn sched_setaffinity(pid: i32, size: usize, mask: *const u64) -> i32;
    }
    // SAFETY: pid 0 is this thread, and set is a full 1024-bit cpu_set_t
    unsafe { sched_setaffinity(0, std::mem::size_of_val(&set), set.as_ptr()) == 0 }
}

#[cfg(not(target_os = "linux"))]
pub fn pin_current_thread(_cpu: LogicalCpu) -> bool {
    false
}

#[cfg(target_os = "macos")]
pub fn mem_total_visible() -> Option<u64> {
    sysctl_u64("hw.memsize")
}

#[cfg(target_os = "linux")]
pub fn mem_total_visible() -> Option<u64> {
    let s = std::fs::read_to_string("/proc/meminfo").ok()?;
    parse_meminfo_total(&s)
}

#[cfg(not(any(target_os = "macos", target_os = "linux")))]
pub fn mem_total_visible() -> Option<u64> {
    None
}

pub fn memory_modules() -> Result<Vec<RawModule>, String> {
    Err("not implemented on this OS".into())
}

#[cfg(target_os = "linux")]
pub fn pnp_devices() -> Result<Vec<RawPnp>, String> {
    let mut devs = Vec::new();
    // Qualcomm Hexagon CDSP via Linux remoteproc
    if let Ok(entries) = std::fs::read_dir("/sys/class/remoteproc") {
        for e in entries.flatten() {
            let p = e.path();
            let name = std::fs::read_to_string(p.join("name")).ok().map(|s| s.trim().to_string());
            if name.as_deref() == Some("cdsp") {
                let state = std::fs::read_to_string(p.join("state")).ok().map(|s| s.trim().to_string());
                devs.push(RawPnp {
                    name: "Qualcomm Hexagon CDSP NPU".into(),
                    class: Some("ComputeAccelerator".into()),
                    device_id: Some(e.file_name().to_string_lossy().into_owned()),
                    status: state,
                });
            }
        }
    }
    // PCI-attached NPUs (AMD XDNA / Intel AI Boost)
    if let Ok(entries) = std::fs::read_dir("/sys/bus/pci/devices") {
        for e in entries.flatten() {
            let p = e.path();
            let ven = std::fs::read_to_string(p.join("vendor"))
                .ok()
                .map(|s| s.trim().trim_start_matches("0x").to_ascii_uppercase());
            let dev = std::fs::read_to_string(p.join("device"))
                .ok()
                .map(|s| s.trim().trim_start_matches("0x").to_ascii_uppercase());
            if let (Some(v), Some(d)) = (ven, dev) {
                let id = format!("PCI\\VEN_{v}&DEV_{d}");
                devs.push(RawPnp {
                    name: format!("PCI device {v}:{d}"),
                    class: None,
                    device_id: Some(id),
                    status: Some("OK".into()),
                });
            }
        }
    }
    Ok(devs)
}

#[cfg(not(target_os = "linux"))]
pub fn pnp_devices() -> Result<Vec<RawPnp>, String> {
    Err("not implemented on this OS".into())
}

pub fn drives() -> Vec<RawDrive> {
    Vec::new()
}

/// No cache bypass on this platform yet: results will include OS caching.
pub fn open_unbuffered(path: &Path, write: bool) -> std::io::Result<File> {
    if write { OpenOptions::new().write(true).create_new(true).open(path) } else { File::open(path) }
}

pub fn read_at(f: &File, buf: &mut [u8], off: u64) -> std::io::Result<usize> {
    #[cfg(unix)]
    {
        use std::os::unix::fs::FileExt;
        f.read_at(buf, off)
    }
    #[cfg(not(unix))]
    {
        let _ = (f, buf, off);
        Err(std::io::Error::other("positional read not supported on this OS"))
    }
}

#[cfg(target_os = "linux")]
pub fn power_status() -> Option<RawPowerStatus> {
    let entries = std::fs::read_dir("/sys/class/power_supply").ok()?;
    let (mut ac_line, mut battery_pct, mut found) = (255u8, 255u8, false);
    for e in entries.flatten() {
        let p = e.path();
        let kind = std::fs::read_to_string(p.join("type")).ok().map(|s| s.trim().to_string());
        match kind.as_deref() {
            Some("Mains") => {
                if let Some(on) =
                    std::fs::read_to_string(p.join("online")).ok().and_then(|s| s.trim().parse::<u8>().ok())
                {
                    ac_line = u8::from(on != 0);
                    found = true;
                }
            }
            Some("Battery") => {
                if let Some(cap) =
                    std::fs::read_to_string(p.join("capacity")).ok().and_then(|s| s.trim().parse::<u8>().ok())
                {
                    battery_pct = cap.min(100);
                    found = true;
                }
            }
            _ => {}
        }
    }
    found.then_some(RawPowerStatus { ac_line, battery_flag: 0, battery_percent: battery_pct, system_status_flag: 0 })
}

#[cfg(not(target_os = "linux"))]
pub fn power_status() -> Option<RawPowerStatus> {
    None
}

#[cfg(test)]
mod tests {
    use super::{parse_cpu_list, parse_meminfo_total, parse_size_bytes};

    #[test]
    fn parses_linux_sysfs_values() {
        assert_eq!(parse_cpu_list("0-3,6,8-9\n"), [0, 1, 2, 3, 6, 8, 9]);
        assert_eq!(parse_size_bytes("64K\n"), Some(65536));
        assert_eq!(parse_size_bytes("12M"), Some(12 * 1024 * 1024));
        assert_eq!(parse_size_bytes("4096"), Some(4096));
        let mem = "MemTotal:       32768000 kB\nMemFree:        123456 kB\n";
        assert_eq!(parse_meminfo_total(mem), Some(32768000 * 1024));
    }
}
