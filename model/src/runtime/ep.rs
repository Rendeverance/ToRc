//! ep.rs - two machines for a prompt, expert parallel.
//!
//! The main machine sends a block's odd-numbered routed experts to a worker (`torc-run <model> serve-ep=<port>` on the
//! other machine, with the same file), computes the even ones and the shared one in the meantime, and receives each of
//! the worker's pairs' output rows. The rows land in their own places, and every token sums its experts in increasing
//! id as on one machine, so the bits are the same. Each machine's expert cache then holds only its half of the experts.
//! This is for prompt blocks only (TORC_EP_MIN_N tokens, 32 by default): a single token's pass pays the round trip at
//! every layer.
//!
//! Set TORC_EP=host:port on the main machine. A request is "TEP3", layer, group, hc, n, nb and dm, then every token's
//! input as Q8 (n x nb blocks of the K-quants' array, then n x nb of the 32-groups), then the jobs: a count, and for
//! each job its expert, token count and tokens. The reply is the pair count, then each pair's row (dm f32), with the
//! jobs in order and the tokens in order. Each request and reply ends with the two-machine pipeline's numbered check
//! (pipe::Conn), so rows the link changed or misplaced are refused rather than summed.

use crate::moe::{EJob, mats_of, run_ejobs};
use crate::pipe::Conn;
use crate::weights::Weights;
use format::{Result, err};
use kernels::{Q8, Q8s, QK};
use std::io::{Read, Write};
use std::net::{TcpListener, TcpStream};
use std::sync::{Mutex, OnceLock};

/// "TEP3": the request's magic, moved on from "TEP2" when the check was added, so a mismatched pair refuses
const MAGIC: u32 = 0x3350_4554;

/// On the main machine, the seconds summed for sending requests and for waiting for replies after the local work (the
/// TORC_PROF tables print them via stats()).
static SEND_NS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static WAIT_NS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

fn add(a: &std::sync::atomic::AtomicU64, t: std::time::Instant) {
    a.fetch_add(t.elapsed().as_nanos() as u64, std::sync::atomic::Ordering::Relaxed);
}

/// (seconds sending, seconds waiting for the worker) so far.
pub fn stats() -> (f64, f64) {
    let r = |a: &std::sync::atomic::AtomicU64| a.load(std::sync::atomic::Ordering::Relaxed) as f64 / 1e9;
    (r(&SEND_NS), r(&WAIT_NS))
}

/// The connection to the worker (TORC_EP), made on first use.
pub fn client() -> Option<&'static Mutex<Conn>> {
    static C: OnceLock<Option<Mutex<Conn>>> = OnceLock::new();
    C.get_or_init(|| {
        let a = crate::switches::get("TORC_EP")?;
        match TcpStream::connect(&a) {
            Ok(s) => {
                let _ = s.set_nodelay(true);
                eprintln!("two boxes: worker at {a}");
                Some(Mutex::new(Conn::new(s)))
            }
            Err(e) => {
                eprintln!("two boxes: cannot reach {a}: {e}; one box");
                None
            }
        }
    })
    .as_ref()
}

/// The fewest tokens a block must have to send experts away (TORC_EP_MIN_N).
pub fn min_tokens() -> usize {
    static N: std::sync::LazyLock<usize> =
        std::sync::LazyLock::new(|| crate::switches::num("TORC_EP_MIN_N").unwrap_or(32));
    *N
}

fn u32s(b: &mut Vec<u8>, v: &[u32]) {
    for x in v {
        b.extend(x.to_le_bytes());
    }
}

/// Sends a block's jobs (expert, tokens) for a layer, with every token's Q8 input going along.
#[allow(clippy::too_many_arguments)]
pub fn send(
    s: &mut Conn,
    layer: u32,
    group: u32,
    hc: bool,
    gelu: bool,
    n: usize,
    nb: usize,
    dm: usize,
    xq: Q8s,
    jobs: &[(usize, &[usize])],
) -> std::io::Result<()> {
    let t = std::time::Instant::now();
    let r = send_inner(s, layer, group, hc, gelu, n, nb, dm, xq, jobs);
    add(&SEND_NS, t);
    r
}

#[allow(clippy::too_many_arguments)]
fn send_inner(
    s: &mut Conn,
    layer: u32,
    group: u32,
    hc: bool,
    gelu: bool,
    n: usize,
    nb: usize,
    dm: usize,
    xq: Q8s,
    jobs: &[(usize, &[usize])],
) -> std::io::Result<()> {
    let mut hb = Vec::with_capacity(28);
    // the flags word: bit 0 is hc (qwen4exp's ggml quantisation) and bit 1 GELU experts (gemma4)
    u32s(&mut hb, &[MAGIC, layer, group, hc as u32 | (gelu as u32) << 1, n as u32, nb as u32, dm as u32]);
    s.write_all(&hb)?;
    let (kb, gb) = xq.sub(..n * nb).bytes();
    s.write_all(kb)?;
    s.write_all(gb)?;
    let mut jb = Vec::with_capacity(4 + jobs.len() * 16);
    u32s(&mut jb, &[jobs.len() as u32]);
    for (e, toks) in jobs {
        u32s(&mut jb, &[*e as u32, toks.len() as u32]);
        for &t in toks.iter() {
            jb.extend((t as u32).to_le_bytes());
        }
    }
    s.write_all(&jb)?;
    let c = s.check_next(&[&hb, kb, gb, &jb]);
    s.write_all(&c.to_le_bytes())?;
    s.flush()
}

fn read_u32(s: &mut TcpStream) -> std::io::Result<u32> {
    let mut b = [0u8; 4];
    s.read_exact(&mut b)?;
    Ok(u32::from_le_bytes(b))
}

/// A connection with a reply still to come (after send). Dropped before the reply was read, by an error in between, it
/// is shut: the next block would otherwise read this one's rows as its own.
pub struct Owed<'a>(Option<std::sync::MutexGuard<'a, Conn>>);

impl<'a> Owed<'a> {
    pub fn new(s: std::sync::MutexGuard<'a, Conn>) -> Self {
        Owed(Some(s))
    }

    /// Reads the reply (recv). An error shuts the connection too.
    pub fn recv(mut self, pairs: usize, dm: usize, out: &mut [f32]) -> Result<()> {
        let mut s = self.0.take().expect("taken here only");
        let r = recv(&mut s, pairs, dm, out);
        if r.is_err() {
            let _ = s.shutdown(std::net::Shutdown::Both);
        }
        r
    }
}

impl Drop for Owed<'_> {
    fn drop(&mut self) {
        if let Some(s) = &self.0 {
            let _ = s.shutdown(std::net::Shutdown::Both);
        }
    }
}

/// Reads the reply's rows (pairs x dm f32, with the jobs in order).
pub fn recv(s: &mut Conn, pairs: usize, dm: usize, out: &mut [f32]) -> Result<()> {
    let t = std::time::Instant::now();
    let r = recv_inner(s, pairs, dm, out);
    add(&WAIT_NS, t);
    r
}

fn recv_inner(s: &mut Conn, pairs: usize, dm: usize, out: &mut [f32]) -> Result<()> {
    let got = read_u32(s).map_err(|e| format::Error(format!("two boxes: {e}")))? as usize;
    if got != pairs || out.len() < pairs * dm {
        return err(format!("two boxes: {got} rows back, {pairs} asked"));
    }
    let bytes = crate::pipe::f32_bytes_mut(&mut out[..pairs * dm]);
    s.read_exact(bytes).map_err(|e| format::Error(format!("two boxes: {e}")))?;
    s.read_check("the experts' rows", &[&(got as u32).to_le_bytes(), bytes])
}

/// The worker: serves requests in turn until the main machine hangs up, then takes the next connection.
pub fn serve(w: &Weights, port: u16) -> Result<()> {
    let host = crate::pipe::bind_host();
    let l = TcpListener::bind((host.as_str(), port)).map_err(|e| format::Error(format!("serve-ep: {e}")))?;
    eprintln!("two boxes: serving experts on {host}:{port} (no authentication: a trusted link only)");
    for conn in l.incoming() {
        let Ok(s) = conn else { continue };
        let _ = s.set_nodelay(true);
        let mut s = Conn::new(s);
        eprintln!("two boxes: main box connected");
        loop {
            match serve_one(w, &mut s) {
                Ok(true) => {}
                Ok(false) => break,
                Err(e) => {
                    eprintln!("two boxes: {e}");
                    break;
                }
            }
        }
    }
    Ok(())
}

/// The most tokens a request's block may hold.
const MAX_N: usize = 1 << 14;

/// What a request's first 28 bytes ask for.
#[derive(Debug, PartialEq)]
struct Ask {
    layer: u32,
    group: u32,
    hc: bool,
    gelu: bool,
    n: usize,
    nb: usize,
    dm: usize,
}

/// Reads those bytes against the experts this machine holds, before anything is allocated or indexed with a number off
/// the wire. The blocks a token and the output's width are the pack's own, and the layer is the one the group belongs
/// to: the expert cache's slots are sized by layer, and the pack read out of one is the group's.
fn ask(h: &[u8; 28], experts: &[format::Experts]) -> Result<Ask> {
    let g = |i: usize| u32::from_le_bytes(h[4 * i..4 * i + 4].try_into().unwrap());
    let a = Ask {
        layer: g(1),
        group: g(2),
        hc: g(3) & 1 != 0,
        gelu: g(3) & 2 != 0,
        n: g(4) as usize,
        nb: g(5) as usize,
        dm: g(6) as usize,
    };
    let ours = |x: &format::Experts| {
        x.layer == a.layer
            && a.nb * QK == x.pack.gate.cols as usize
            && x.pack.up.cols == x.pack.gate.cols
            && a.dm == x.pack.down.rows as usize
    };
    if g(0) != MAGIC || a.n == 0 || a.n > MAX_N || !experts.get(a.group as usize).is_some_and(ours) {
        return err("two boxes: bad request");
    }
    Ok(a)
}

/// One request; returns false when the connection closed cleanly.
fn serve_one(w: &Weights, s: &mut Conn) -> Result<bool> {
    let io = |e: std::io::Error| format::Error(format!("two boxes: {e}"));
    let mut h = [0u8; 28];
    match s.read_exact(&mut h) {
        Ok(()) => {}
        Err(e) if e.kind() == std::io::ErrorKind::UnexpectedEof => return Ok(false),
        Err(e) => return Err(io(e)),
    }
    let Ask { layer, group, hc, gelu, n, nb, dm } = ask(&h, &w.file.experts)?;
    let n_expert = w.layer_experts(group).n_expert;
    let mut xq = Q8::new(n * nb);
    let mut xm = xq.view_mut();
    let (kb, gb) = xm.bytes_mut();
    s.read_exact(kb).map_err(io)?;
    s.read_exact(gb).map_err(io)?;
    // the jobs' words, kept as they came for the check
    let mut jb = Vec::new();
    let mut word = |s: &mut Conn| -> Result<u32> {
        let v = read_u32(s).map_err(io)?;
        jb.extend(v.to_le_bytes());
        Ok(v)
    };
    let nj = word(s)? as usize;
    if nj > n_expert as usize {
        return err("two boxes: bad request");
    }
    let mut jobs: Vec<(u32, Vec<usize>)> = Vec::with_capacity(nj);
    for _ in 0..nj {
        let e = word(s)?;
        let k = word(s)? as usize;
        if e >= n_expert || k > n {
            return err("two boxes: bad request");
        }
        let mut toks = Vec::with_capacity(k);
        for _ in 0..k {
            let t = word(s)? as usize;
            if t >= n {
                return err("two boxes: bad request");
            }
            toks.push(t);
        }
        jobs.push((e, toks));
    }
    s.read_check("an expert request", &[&h, kb, gb, &jb])?;
    let pairs: usize = jobs.iter().map(|j| j.1.len()).sum();
    let t_comp = std::time::Instant::now();
    let mut out = vec![0.0f32; pairs * dm];
    let per = w.cache.as_ref().map_or(128, |c| c.layer_slots(layer).clamp(1, 128));
    let mut g0 = 0;
    for chunk in jobs.chunks(per) {
        let ids: Vec<u32> = chunk.iter().map(|j| j.0).collect();
        let slots = w.experts_of(layer, group, &ids)?;
        let mut ej: Vec<EJob> = Vec::with_capacity(chunk.len());
        for (j, (slot, lay)) in chunk.iter().zip(slots) {
            ej.push(EJob { mats: mats_of(slot, lay), toks: j.1.clone(), g0 });
            g0 += j.1.len();
        }
        run_ejobs(hc, gelu, &ej, xq.view(), nb, dm, &mut out);
    }
    let comp = t_comp.elapsed().as_secs_f64();
    let t_w = std::time::Instant::now();
    let cnt = (pairs as u32).to_le_bytes();
    let ob = crate::pipe::f32_bytes(&out);
    let c = s.check_next(&[&cnt, ob]);
    s.write_all(&cnt).map_err(io)?;
    s.write_all(ob).map_err(io)?;
    s.write_all(&c.to_le_bytes()).map_err(io)?;
    s.flush().map_err(io)?;
    // every 48 requests (a block of the 48-layer models): the compute and reply-writing seconds, and the pairs
    static W: std::sync::Mutex<(u32, f64, f64, usize)> = std::sync::Mutex::new((0, 0.0, 0.0, 0));
    let mut g = W.lock().unwrap();
    *g = (g.0 + 1, g.1 + comp, g.2 + t_w.elapsed().as_secs_f64(), g.3 + pairs);
    if g.0.is_multiple_of(48) {
        eprintln!("two boxes worker: {} requests, compute {:.2} s, reply {:.2} s, {} pairs", g.0, g.1, g.2, g.3);
    }
    Ok(true)
}

#[cfg(test)]
mod tests {
    use super::*;
    use format::{Experts, Pack, Piece};

    /// A layer's experts, `d` wide in and out and `w` in the middle.
    fn experts(layer: u32, d: u32, w: u32) -> Experts {
        let piece = |rows, cols| Piece { rows, cols, ..Default::default() };
        let pack = Pack { gate: piece(w, d), up: piece(w, d), down: piece(d, w), ..Default::default() };
        Experts { layer, n_expert: 8, n_used: 2, d_in: d, width: w, pack, ..Default::default() }
    }

    /// A request names a layer and that layer's own group, with the sizes of the group's pack. Anything else is refused
    /// before a buffer is made or the cache is asked: a layer that is not the group's (its slots may be smaller than
    /// the group's packs), more blocks a token than the experts read, another output width.
    #[test]
    fn a_request_has_to_fit_the_experts_it_names() {
        let ours = [experts(3, 2048, 512), experts(4, 2048, 1024)];
        let head = |v: [u32; 6]| {
            let mut b = Vec::new();
            u32s(&mut b, &[MAGIC]);
            u32s(&mut b, &v);
            <[u8; 28]>::try_from(b).unwrap()
        };
        let good = ask(&head([4, 1, 3, 512, 8, 2048]), &ours).unwrap();
        assert_eq!(good, Ask { layer: 4, group: 1, hc: true, gelu: true, n: 512, nb: 8, dm: 2048 });
        for (v, why) in [
            ([3, 1, 0, 512, 8, 2048], "a layer that is not the group's"),
            ([4, 2, 0, 512, 8, 2048], "a group past the last"),
            ([4, 1, 0, 0, 8, 2048], "no tokens"),
            ([4, 1, 0, 1 << 15, 8, 2048], "too many tokens"),
            ([4, 1, 0, 512, 4096, 2048], "more blocks a token than the gate reads"),
            ([4, 1, 0, 512, 0, 2048], "no blocks"),
            ([4, 1, 0, 512, 8, 2047], "another output width"),
            ([4, 1, 0, 512, u32::MAX, u32::MAX], "sizes of nothing here"),
        ] {
            assert!(ask(&head(v), &ours).is_err(), "{why}");
        }
        let mut other = head([4, 1, 0, 512, 8, 2048]);
        other[0] ^= 1;
        assert!(ask(&other, &ours).is_err(), "another protocol");
    }
}
